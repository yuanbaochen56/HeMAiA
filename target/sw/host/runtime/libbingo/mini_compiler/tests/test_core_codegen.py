"""Hardware code generation for the replay/remap manager."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bingo_dfg import BingoDFG
from bingo_kernel_args import SnaxBingoKernelGemmFullArgs, SnaxBingoKernelIdma1dCopyArgs, SnaxBingoKernelInt32AddArgs
from bingo_mem_handle import BingoMemAlloc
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

    def test_fault_fallback_registration_is_unsupported(self):
        for method, args in (
            (self.graph.bingo_add_cerf_fallback, (self.first, self.second)),
            (self.graph.bingo_add_host_fallback, (self.first,)),
            (self.graph.bingo_add_dmr, (self.first,)),
        ):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "fault fallback"):
                method(*args)

    def test_conditional_edge_emits_gating_kernel_and_guarded_target(self):
        # A host gating kernel writes the group before the dependent device runs.
        self.first.assigned_core_id = 2
        self.graph.bingo_add_edge(self.first, self.second, cond_dic={"mode": "static"})
        with tempfile.TemporaryDirectory() as directory:
            output = compile_graph(self.graph, directory)
        gate, = [node for node in self.graph if node.node_type == "gating"]
        encoded = self.graph.bingo_unpack_node(self.graph.bingo_pack_node(gate))
        guarded = self.graph.bingo_unpack_node(self.graph.bingo_pack_node(self.second))
        self.assertEqual(encoded["task_type"], 2)
        self.assertEqual(gate.cerf_write_groups, [guarded["cond_exec_group_id"]])
        self.assertEqual((guarded["cond_exec_en"], guarded["cond_exec_invert"]), (1, 0))
        self.assertIn("__host_bingo_kernel_cerf_gating_args_t", output)
        self.assertIn("->cerf_controlled_mask = 0x0001;", output)

    def test_inverted_predicate_preserves_no_replay(self):
        self.first.cond_exec_en = True
        self.first.cond_exec_invert = True
        self.first.cond_exec_group_id = 31
        self.first.non_idempotent = True
        fields = self.graph.bingo_unpack_node(self.graph.bingo_pack_node(self.first))
        self.assertEqual((fields["task_type"], fields["cond_exec_en"],
                          fields["cond_exec_group_id"], fields["cond_exec_invert"]), (3, 1, 31, 1))

    def test_conditional_edge_promotes_its_source(self):
        self.graph.bingo_add_edge(self.first, self.second, cond=True)
        groups = self.graph.bingo_compile_conditional_regions()
        self.assertEqual(self.first.node_type, "gating")
        self.assertEqual(self.first.cerf_write_groups, [groups[self.second]])
        self.assertTrue(self.second.cond_exec_en)

    def test_raw_conditional_edges_require_compilation_at_emission(self):
        self.graph.add_edge(self.first, self.second, cond=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offload.h"
            path.write_text("previous workload")
            with self.assertRaisesRegex(ValueError, "Conditional edges"):
                self.graph.bingo_emit_offload_c_code([], path, "uncompiled")
            self.assertEqual(path.read_text(), "previous workload")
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


class WatchdogCodegenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.platform = self.directory / "occamy.h"
        self.platform.write_text(
            "#define N_CLUSTERS_PER_CHIPLET 2\n#define N_CORES_PER_CLUSTER 2\n"
            "#define BINGO_WD_TICK_PS 28000\n"
            "#define BINGO_CORE_TYPE_ID(cluster, core) (((cluster) == 0 && (core) == 0) ? 1 : "
            "((cluster) == 0 && (core) == 1) ? 2 : ((cluster) == 1 && (core) == 0) ? 1 : "
            "((cluster) == 1 && (core) == 1) ? 2 : 0)\n")

    def test_limits_follow_task_size_and_are_installed_on_each_chiplet(self):
        with patch.dict(os.environ, BINGO_PLATFORM_CFG=str(self.platform), BINGO_TASK_TIME=""):
            graph = BingoDFG(2, 2, 2, True, [0, 1])
        for chip, size in ((0, 32), (1, 512)):
            graph.bingo_add_node(BingoNode(chip, 0, 0, kernel_args=SnaxBingoKernelInt32AddArgs(
                4, 8, 12, size)))
        output = compile_graph(graph, self.directory)
        for block in output.split("bingo_hw_scheduler_init(")[:-1]:
            # Type 1 includes a 64925-tick add on chip 1. Type 2 has only 8473-tick exits.
            self.assertIn("bingo_wd_type_set(1, 259700u, 519400u);", block)
            self.assertIn("bingo_wd_type_set(2, 33892u, 67784u);", block)
        self.assertEqual(output.count("bingo_hw_scheduler_init("), 2)

    def test_shared_dma_wait_and_unestimated_task(self):
        graph = BingoDFG(1, 2, 2, True, [0], platform_cfg=self.platform)
        nodes = []
        for cl in (0, 1):
            args = SnaxBingoKernelIdma1dCopyArgs(4, BingoMemAlloc(f"dst{cl}", 1024, "L1", 0, cl), 1024)
            node = BingoNode(0, cl, 1, kernel_name="__snax_bingo_kernel_idma_1d_copy", kernel_args=args)
            graph.bingo_add_node(node)
            nodes.append(node)
        # Two cold 479-tick copies, both using L3, can block one another.
        self.assertEqual(graph._watchdog_limits()[2], (3832, 7664))
        graph.bingo_add_edge(*nodes)
        self.assertEqual(graph._watchdog_limits()[2], (1916, 3832))
        graph.bingo_add_node(BingoNode(0, 0, 0, kernel_name="__snax_bingo_kernel_custom"))
        self.assertEqual(graph._watchdog_limits(), {1: (0, 0), 2: (1916, 3832)})

    def test_recovery_children_contribute_to_the_spare_dma_limit(self):
        graph = BingoDFG(1, 2, 2, True, [0], platform_cfg=self.platform)
        a, b1, d1, b2, d2 = [BingoMemAlloc(name, size, "L1") for name, size in
                              (("a", 1024), ("b1", 1024), ("d1", 4096), ("b2", 1024), ("d2", 4096))]
        parents = []
        for a_in, b_in, d_out in ((a, b1, d1), (d1, b2, d2)):
            args = SnaxBingoKernelGemmFullArgs(a_in, b_in, 0, d_out, 1, 1, 1, 0, 0, 0, 0)
            node = BingoNode(0, 0, 0, kernel_name="__snax_bingo_kernel_gemm_full", kernel_args=args)
            parents.append(node)
            graph.bingo_add_node(node)
        graph.bingo_add_edge(*parents)
        self.assertEqual(graph._watchdog_limits()[2], (0, 0))
        graph.register_gemm_recovery_pair(*parents, spare_cluster=1, spare_core=0,
                                          dma_core=1, tile_shape=(32, 32, 32))
        graph._gemm_recovery.prepare(graph)
        self.assertEqual(graph._watchdog_limits()[2], (2164, 4328))

    def test_uncalibrated_clock_clears_previous_graph_before_launch(self):
        self.platform.write_text(self.platform.read_text().replace("28000", "14000"))
        graph = BingoDFG(1, 2, 2, True, [0], platform_cfg=self.platform)
        graph.bingo_add_node(BingoNode(0, 0, 0))
        output = compile_graph(graph, self.directory)
        reset = "for (unsigned t = 1; t < BINGO_WD_NUM_TYPES; ++t) bingo_wd_type_set(t, 0, 0);"
        self.assertIn(reset, output.split("bingo_hw_scheduler_init(")[0])
        self.assertNotIn("bingo_wd_type_set(1,", output)

    def test_unrepresentable_deadline_is_reported_before_overwriting_output(self):
        graph = BingoDFG(1, 2, 2, True, [0], platform_cfg=self.platform)
        args = SnaxBingoKernelGemmFullArgs(4, 8, 0, 12, 1 << 25, 512, 2, 0, 0, 0, 0)
        graph.bingo_add_node(BingoNode(0, 0, 0, kernel_name="__snax_bingo_kernel_gemm_full", kernel_args=args))
        path = self.directory / "offload.h"
        path.write_text("previous workload")
        with self.assertRaisesRegex(ValueError, "32-bit CSR"):
            graph.bingo_emit_offload_c_code([], path, "oversized")
        self.assertEqual(path.read_text(), "previous workload")
