"""Zero synthetic GIDs, O(1) L1 scratch pool, descriptor hints, and multi-GEMM chains."""
from pathlib import Path
import sys
import tempfile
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

    def test_zero_synthetic_gids_and_o1_scratch_pool(self):
        self.plan.prepare(self.graph)
        self.plan.assign_ids(2)
        # Zero synthetic child nodes or extra GIDs
        self.assertEqual(self.graph.node_list, [self.first, self.second])
        self.assertEqual([n.node_id for n in self.graph._device_table_nodes()], [0, 1])
        self.assertEqual(self.plan.children, [])
        # Fixed O(1) pool: exactly 3 buffers on spare cluster 1 (act0=16, act1=16, b=4)
        self.assertEqual(list(self.plan.pools.keys()), [1])
        act0, act1, b_buf, act_sz, b_sz = self.plan.pools[1]
        self.assertEqual((act_sz, b_sz), (16, 4))
        self.assertEqual((act0.size, act1.size, b_buf.size), (16, 16, 4))
        self.assertEqual({act0.cluster_id, act1.cluster_id, b_buf.cluster_id}, {1})
        # Descriptor hint bits pack and unpack cleanly without expanding 64-bit layout
        f1 = self.graph.bingo_unpack_node(self.graph.bingo_pack_node(self.first))
        f2 = self.graph.bingo_unpack_node(self.graph.bingo_pack_node(self.second))
        self.assertTrue(f1["gemm_recoverable"] and f1["gemm_fwd_out"] and not f1["gemm_fwd_in"])
        self.assertTrue(f2["gemm_recoverable"] and not f2["gemm_fwd_out"] and f2["gemm_fwd_in"])

    def test_arbitrary_length_chain_and_multi_cluster_o1_footprint(self):
        graph = BingoDFG(1, 2, 2, True, [0])
        # Build a 5-GEMM stacked chain on cluster 0 AND a 3-GEMM chain on cluster 1
        chains = {}
        for cl, count in ((0, 5), (1, 3)):
            prev = BingoMemAlloc(f"a0_c{cl}", 4, "L1", 0, cl)
            nodes = []
            for idx in range(count):
                b = BingoMemAlloc(f"b{idx}_c{cl}", 8 if idx == 2 else 4, "L1", 0, cl)
                d = BingoMemAlloc(f"d{idx}_c{cl}", 16, "L1", 0, cl)
                args = SnaxBingoKernelGemmFullArgs(
                    prev, b, 0, d, 1, 2 if idx == 2 else 1, 1, 0, 0, 0, 0
                )
                n = BingoNode(0, cl, 0, node_name=f"g{idx}_c{cl}",
                              kernel_name="__snax_bingo_kernel_gemm_full", kernel_args=args)
                graph.bingo_add_node(n)
                if nodes:
                    graph.bingo_add_edge(nodes[-1], n)
                nodes.append(n)
                prev = d
            chains[cl] = nodes

        graph.register_gemm_recovery(tile_shapes=(2, 2, 2), forward=True)
        plan = graph._gemm_recovery
        plan.prepare(graph)
        # All 8 GEMMs registered, 0 extra device table nodes
        self.assertEqual(len(plan.registered_nodes), 8)
        self.assertEqual(len(graph._device_table_nodes()), 8)
        # Both clusters get a fixed 3-buffer O(1) pool sized to the OTHER cluster's max operands
        self.assertEqual(sorted(plan.pools.keys()), [0, 1])
        self.assertEqual(len(plan.extra_memory_handles()), 6)
        self.assertEqual(plan.pools[1][3:], (16, 8))
        self.assertEqual(plan.pools[0][3:], (16, 8))
        # Forwarding flags across the 5-GEMM chain: G0(out), G1..G3(in+out), G4(in)
        c0 = chains[0]
        self.assertEqual([(n.gemm_fwd_in, n.gemm_fwd_out) for n in c0], [
            (False, True),
            (True, True),
            (True, True),
            (True, True),
            (True, False),
        ])
        # Emitted C code installs dynamic slots + pool table
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "offload.h"
            graph.bingo_emit_offload_c_code([], str(out), "chain5")
            text = out.read_text()
            self.assertIn("bingo_gemm_rec_pool_t *__gemm_rec_pools", text)
            self.assertIn("bingo_gemm_recovery_set(0xc0000000u, (uint32_t)(uintptr_t)__gemm_rec_pools, 2u);", text)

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


if __name__ == "__main__":
    unittest.main()
