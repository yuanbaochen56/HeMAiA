"""Hardware code generation for the replay/remap manager."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bingo_dfg import BingoDFG
from bingo_node import BingoNode


def compile_graph(graph, output_dir):
    with contextlib.redirect_stdout(io.StringIO()), patch.object(graph, "bingo_visualize_dfg"), \
            patch.object(graph, "bingo_export_dfg_to_csv"):
        graph.bingo_compile_dfg("core", str(output_dir), "offload.h", [])
    return (Path(output_dir) / "offload.h").read_text()


class CoreCodegenTests(unittest.TestCase):
    def setUp(self):
        self.graph = BingoDFG(1, 2, 2, True, [0])
        self.first = BingoNode(0, 0, 1, node_name="first")
        self.second = BingoNode(0, 1, 1, node_name="second")
        for node in (self.first, self.second):
            self.graph.bingo_add_node(node)

    def test_conditional_requests_are_rejected(self):
        for method, args, kwargs in (
            (self.graph.bingo_add_edge, (self.first, self.second), {"cond": True}),
            (self.graph.bingo_add_edge, (self.first, self.second), {"cond_dic": {"mode": "static"}}),
            (self.graph.bingo_add_cerf_fallback, (self.first, self.second), {}),
            (self.graph.bingo_add_host_fallback, (self.first,), {}),
            (self.graph.bingo_add_dmr, (self.first,), {}),
        ):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "[Cc]onditional"):
                method(*args, **kwargs)

    def test_legacy_descriptors_fail_before_overwriting_the_output(self):
        for conditional in (True, False):
            self.first.cond_exec_en = conditional
            self.first.node_type = "normal" if conditional else "gating"
            with self.subTest(conditional=conditional), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "offload.h"
                path.write_text("previous workload")
                with self.assertRaisesRegex(ValueError, "conditional"):
                    compile_graph(self.graph, directory)
                self.assertEqual(path.read_text(), "previous workload")
                with self.assertRaisesRegex(ValueError, "conditional"):
                    self.graph.bingo_pack_node(self.first)

    def test_raw_graph_edges_are_checked_at_emission(self):
        self.graph.add_edge(self.first, self.second, cond=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offload.h"
            with self.assertRaisesRegex(ValueError, "Conditional edges"):
                self.graph.bingo_emit_offload_c_code([], path, "legacy")
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(ValueError, "Conditional edges"):
                self.graph.bingo_emit_task_desc_list()

    def test_output_keeps_reserved_bits_clear(self):
        self.first.wd_class = 7
        self.graph.bingo_add_edge(self.first, self.second)
        with tempfile.TemporaryDirectory() as directory:
            output = compile_graph(self.graph, directory)
        for node in (self.first, self.second):
            data = self.graph.bingo_pack_node(node, wd_adapt=True)
            self.assertEqual(self.graph.bingo_unpack_node(data)["wd_class"], 0)
        for old in ("BINGO_WD_CLASS_BITS", "bingo_wd_est_set", "bingo_cerf_update"):
            self.assertNotIn(old, output)
        self.assertIn("bingo_hw_scheduler_init(", output)
