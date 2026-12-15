# Copyright 2026 KU Leuven
# SPDX-License-Identifier: Apache-2.0
"""Compile the physical children of a registered pair of logical GEMMs.

The device GIDs are allocated after all ordinary and compiler-generated nodes.
Only the logical parents are part of the fetched graph.
"""

from copy import copy
from dataclasses import dataclass, field

from bingo_kernel_args import SnaxBingoKernelGemmFullArgs, SnaxBingoKernelIdma1dCopyArgs
from bingo_mem_handle import BingoMemAlloc, BingoMemAllocView
from bingo_node import BingoNode


@dataclass
class GemmRecoveryPair:
    first: BingoNode
    second: BingoNode
    spare_cluster: int
    spare_core: int
    dma_core: int
    tile_shape: tuple
    forward: bool
    children: list = field(default_factory=list, init=False)

    def prepare(self, graph):
        parents = (self.first, self.second)
        home = self.first.assigned_cluster_id
        chip = self.first.assigned_chiplet_id
        core = self.first.assigned_core_id
        ncores = graph.num_cores_per_cluster
        devices = ncores - int(graph.is_host_as_acc)
        if (graph.num_chiplets != 1 or self.first is self.second or not graph.has_edge(*parents)
                or graph.get_edge_data(*parents).get("cond")
                or not 0 <= self.spare_cluster < graph.num_clusters_per_chiplet
                or self.spare_cluster == home or self.spare_core == self.dma_core
                or not all(0 <= c < devices for c in (core, self.spare_core, self.dma_core))
                or ncores * graph.num_clusters_per_chiplet > 256):
            raise ValueError("GEMM recovery requires dependent parents and distinct physical device slots")
        if len(self.tile_shape) != 3 or any(type(v) is not int or v <= 0 for v in self.tile_shape):
            raise ValueError("Expected the selected VersaCore (mesh rows, tile size, mesh columns)")
        rows, tile, cols = self.tile_shape
        scratch = {}
        self.children.clear()
        for parent in parents:
            args = parent.kernel_args
            if (parent.assigned_cluster_id != home or parent.assigned_core_id != core
                    or parent.assigned_chiplet_id != chip or parent.cond_exec_en
                    or parent.non_idempotent or parent.kernel_name != "__snax_bingo_kernel_gemm_full"
                    or not isinstance(args, SnaxBingoKernelGemmFullArgs)
                    or args.accumPrevC or args.input_C_addr != 0
                    or args.quantization_enable or args.int32tofp16_enable or args.int4_a_enable or args.int4_b_enable
                    or args.array_shape_idx != self.first.kernel_args.array_shape_idx
                    or core != 0 or self.spare_core != 0):
                raise ValueError("GEMM recovery requires unconditional overwrite-only int8 GEMMs on one home slot")
            operands = (args.input_A_addr, args.input_B_addr, args.output_D_addr)
            if any(
                not isinstance(h, BingoMemAlloc) or h.mem_level != "L1" or h.offset
                or h.chip_id != chip or h.cluster_id != home or h.size <= 0 for h in operands
            ) or len(set(operands)) != 3:
                raise ValueError("GEMM recovery requires distinct whole home L1 buffers for A, B and D")
            a, b, d = operands
            if (min(args.M, args.K, args.N) <= 0 or a.size < args.M * args.K * rows * tile
                    or b.size < args.K * args.N * tile * cols or d.size != args.M * args.N * rows * cols * 4):
                raise ValueError("GEMM recovery requires complete int8 inputs and a fully overwritten int32 D")
            for h in operands:
                if h not in scratch:
                    scratch[h] = BingoMemAlloc(f"recovery_{parent.node_id}_{h.name}", h.size,
                                               "L1", chip, self.spare_cluster)
                                               
            # what we need to create a task node: name, slot, kernel, source address, target address,data size
            def child(phase, slot, kernel, arguments):
                self.children.append(BingoNode(assigned_chiplet_id=chip, assigned_cluster_id=self.spare_cluster,
                                               assigned_core_id=slot, node_name=f"{parent.node_name}_{phase}",
                                               kernel_name=kernel, kernel_args=arguments))

            def transfer(phase, source, target):
                child(phase, self.dma_core, "__snax_bingo_kernel_idma_1d_copy",
                      SnaxBingoKernelIdma1dCopyArgs(source, target, source.size))

            transfer("copy_A", a, scratch[a])
            transfer("copy_B", b, scratch[b])
            gemm_args = copy(args)
            gemm_args.input_A_addr, gemm_args.input_B_addr, gemm_args.output_D_addr = (
                scratch[h] for h in operands)
            child("compute", self.spare_core, parent.kernel_name, gemm_args)
            transfer("copy_D", scratch[d], d)

        intermediate = self.first.kernel_args.output_D_addr
        if self.second.kernel_args.input_A_addr is not intermediate:
            raise ValueError("The second GEMM must use the first GEMM's D as its A")
        if self.forward:
            # The caller declares this intermediate private to the offload. Check every
            # graph argument, including views; an additional reader needs the home copy.
            for node in graph.node_list:
                for name, value in vars(node.kernel_args).items() if node.kernel_args else ():
                    handle = value.base if isinstance(value, BingoMemAllocView) else value
                    if handle is intermediate and (node, name) not in (
                        (self.first, "output_D_addr"), (self.second, "input_A_addr")
                    ):
                        raise ValueError(f"Cannot forward D1: {node.node_name}.{name} also uses it")

    def assign_ids(self, first_id):
        if first_id + len(self.children) > 1 << 12:
            raise ValueError("GEMM recovery child GIDs overflow the 12-bit device task ID")
        for gid, child in enumerate(self.children, first_id):
            child.node_id = gid
        if any(p.cond_exec_en or p.non_idempotent for p in (self.first, self.second)):
            raise ValueError("Conditional or protected parents cannot install GEMM recovery")

    def emit_configuration(self, stream, ncores):
        home = self.first.assigned_core_id + self.first.assigned_cluster_id * ncores
        spare = self.spare_core + self.spare_cluster * ncores
        dma = self.dma_core + self.spare_cluster * ncores
        slots = (1 << 31) | (int(self.forward) << 30) | (dma << 16) | (spare << 8) | home
        first = self.children[0].node_id << 16 | self.first.node_id
        second = self.children[4].node_id << 16 | self.second.node_id
        stream.write('#if !BINGO_GEMM_NODE_RECOVERY\n#error "Enable bingo_gemm_node_recovery in the RTL configuration"\n#endif\n')
        for cluster, core, kind in ((self.first.assigned_cluster_id, self.first.assigned_core_id, 1),
                                    (self.spare_cluster, self.spare_core, 1), (self.spare_cluster, self.dma_core, 2)):
            stream.write(f'        _Static_assert(BINGO_CORE_TYPE_ID({cluster}, {core}) == {kind}, "GEMM recovery slot type");\n')
        stream.write(f"        bingo_gemm_recovery_set(0x{slots:08x}u, 0x{first:08x}u, 0x{second:08x}u);\n")
