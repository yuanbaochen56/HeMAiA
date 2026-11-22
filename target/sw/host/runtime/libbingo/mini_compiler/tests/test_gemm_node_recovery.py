"""Device GIDs, private intermediary and memory footprint for hardware GEMM recovery."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bingo_dfg import BingoDFG
from bingo_kernel_args import SnaxBingoKernelGemmFullArgs, SnaxBingoKernelIdma1dCopyArgs
from bingo_mem_handle import BingoMemAlloc
from bingo_node import BingoNode


class GemmRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.graph = BingoDFG(1, 2, 2, True, [0])
        a, b, d1, b2, d2 = [BingoMemAlloc(name, size, "L1") for name, size in
                            (("a", 4), ("b", 4), ("d1", 16), ("b2", 4), ("d2", 16))]
        self.d1 = d1

        def gemm(a, b, d):
            args = SnaxBingoKernelGemmFullArgs(a, b, 0, d, 1, 1, 1, 0, 0, 0, 0)
            node = BingoNode(0, 0, 0, kernel_name="__snax_bingo_kernel_gemm_full", kernel_args=args)
            self.graph.bingo_add_node(node)
            return node

        self.first = gemm(a, b, d1)
        self.second = gemm(d1, b2, d2)
        self.graph.bingo_add_edge(self.first, self.second)
        self.graph.register_gemm_recovery_pair(self.first, self.second, spare_cluster=1,
                                               spare_core=0, dma_core=1, tile_shape=(2, 2, 2),
                                               forward=True)
        self.plan = self.graph._gemm_recovery

    def test_children_live_only_in_device_tables(self):
        self.plan.prepare(self.graph)
        self.plan.assign_ids(2)
        self.assertEqual(self.graph.node_list, [self.first, self.second])
        self.assertEqual([n.node_id for n in self.graph._device_table_nodes()], list(range(10)))
        self.assertEqual([c.assigned_core_id for c in self.plan.children], [1, 1, 0, 1] * 2)
        self.assertTrue(all(c.assigned_cluster_id == 1 for c in self.plan.children))
        output = self.plan.children[2].kernel_args.output_D_addr
        self.assertIs(output, self.plan.children[6].kernel_args.input_A_addr)
        self.assertIs(self.d1, self.plan.children[4].kernel_args.src_addr)
        self.assertIs(output, self.plan.children[4].kernel_args.dst_addr)
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.plan.assign_ids(4090)

    def test_view_is_an_extra_reader(self):
        args = SnaxBingoKernelIdma1dCopyArgs(self.d1.view(4), BingoMemAlloc("out", 8), 8)
        node = BingoNode(0, 0, 1, kernel_name="__snax_bingo_kernel_idma_1d_copy", kernel_args=args)
        self.graph.bingo_add_node(node)
        self.graph.bingo_add_edge(self.first, node)
        with self.assertRaisesRegex(ValueError, "also uses"):
            self.plan.prepare(self.graph)
        self.plan.forward = False
        self.plan.prepare(self.graph)

    def test_rejects_accumulation_and_partially_written_output(self):
        self.first.kernel_args.accumPrevC = 1
        with self.assertRaisesRegex(ValueError, "overwrite-only"):
            self.plan.prepare(self.graph)
        self.first.kernel_args.accumPrevC = 0
        self.d1.size += 4
        with self.assertRaisesRegex(ValueError, "fully overwritten"):
            self.plan.prepare(self.graph)
