# Copyright 2026 KU Leuven
# SPDX-License-Identifier: Apache-2.0
"""Scalable hardware GEMM node recovery planner (Scheme 1).

Key properties:
  - 0 synthetic child BingoNodes and 0 extra device GIDs / arg table entries.
  - Arbitrary number of recoverable overwrite-only GEMMs across any clusters.
  - Per-descriptor recovery/forwarding hints packed into cond_exec_group_id[2:0]
    for unconditional TaskNormal descriptors (zero 64-bit descriptor growth).
  - Fixed O(1) L1 scratch pool per spare cluster: two ping-pong activation/output
    buffers (sized to max(A, D)) plus one weight buffer (sized to max(B)).
  - Automatic private-intermediate chain analysis supporting arbitrary-length
    stacked GEMM chains (G1 -> G2 -> ... -> GN).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import networkx as nx

from bingo_kernel_args import SnaxBingoKernelGemmFullArgs, SnaxBingoKernelIdma1dCopyArgs
from bingo_mem_handle import BingoMemAlloc, BingoMemAllocView
from bingo_node import BingoNode


# Default VersaCore spatial unrollings matching gemm_shapes.h
DEFAULT_VERSACORE_TILE_SHAPES = {
    0: (32, 2, 32),
    1: (1, 16, 32),
    2: (16, 8, 16),
}


def _resolve_tile_shapes(tile_shapes):
    if tile_shapes is None:
        return dict(DEFAULT_VERSACORE_TILE_SHAPES)
    if isinstance(tile_shapes, dict):
        resolved = {}
        for idx, shape in tile_shapes.items():
            if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
                raise ValueError("Expected VersaCore (mesh rows, tile size, mesh columns)")
            resolved[idx] = tuple(shape)
        return resolved
    shape = tuple(tile_shapes)
    if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError("Expected the selected VersaCore (mesh rows, tile size, mesh columns)")
    return {"*": shape}


def _operand_bytes(args: SnaxBingoKernelGemmFullArgs, shape: tuple) -> tuple:
    rows, tile, cols = shape
    a_elems = args.M * args.K * rows * tile
    b_elems = args.K * args.N * tile * cols
    d_elems = args.M * args.N * rows * cols
    if args.int4_a_enable and (a_elems % 2 != 0):
        raise ValueError("int4 A operand element count must be even")
    if args.int4_b_enable and (b_elems % 2 != 0):
        raise ValueError("int4 B operand element count must be even")
    if args.quantization_enable and args.int32tofp16_enable:
        raise ValueError("quantization_enable and int32tofp16_enable are mutually exclusive")
    a_bytes = a_elems // 2 if args.int4_a_enable else a_elems
    b_bytes = b_elems // 2 if args.int4_b_enable else b_elems
    d_elem_bytes = 1 if args.quantization_enable else (2 if args.int32tofp16_enable else 4)
    d_bytes = d_elems * d_elem_bytes
    return a_bytes, b_bytes, d_bytes


@dataclass
class GemmRecoveryPlan:
    nodes: list | None = None
    tile_shapes: dict | tuple | None = None
    forward: bool = False
    spare_clusters: tuple | list | None = None
    dma_core: int = 1
    gemm_core: int = 0
    strict_forward_pairs: list = field(default_factory=list)
    pin_slots: tuple | None = None  # optional (home_slot, spare_slot, dma_slot)
    # Populated by prepare(graph)
    registered_nodes: list = field(default_factory=list, init=False)
    pools: dict = field(default_factory=dict, init=False)  # cluster_id -> (act0, act1, b, act_sz, b_sz)
    children: list = field(default_factory=list, init=False)  # always empty (0 synthetic GIDs)
    _watchdog_nodes: list = field(default_factory=list, init=False)
    _chip_id: int = field(default=0, init=False)

    def _clear_node_flags(self, nodes):
        for n in nodes:
            n.gemm_recoverable = False
            n.gemm_fwd_out = False
            n.gemm_fwd_in = False

    def prepare(self, graph):
        ncores = graph.num_cores_per_cluster
        nclusters = graph.num_clusters_per_chiplet
        devices = ncores - int(graph.is_host_as_acc)
        if (graph.num_chiplets != 1 or nclusters < 2 or self.gemm_core == self.dma_core
                or not all(0 <= c < devices for c in (self.gemm_core, self.dma_core))
                or ncores * nclusters > 256):
            raise ValueError("GEMM recovery requires single-chip >=2 clusters and distinct device GEMM/DMA cores")

        shapes = _resolve_tile_shapes(self.tile_shapes)
        self._clear_node_flags(graph.node_list)
        self.registered_nodes.clear()
        self.pools.clear()
        self.children.clear()
        self._watchdog_nodes.clear()

        if self.nodes is None:
            # Auto-discover all eligible overwrite-only unconditional GEMMs
            candidates = [
                n for n in graph.node_list
                if n.kernel_name == "__snax_bingo_kernel_gemm_full"
                and isinstance(n.kernel_args, SnaxBingoKernelGemmFullArgs)
                and not n.cond_exec_en
                and not n.non_idempotent
                and n.assigned_core_id == self.gemm_core
                and not n.kernel_args.accumPrevC
                and n.kernel_args.input_C_addr == 0
            ]
            if not candidates:
                raise ValueError("No eligible overwrite-only GEMM nodes found for recovery")
        else:
            candidates = list(self.nodes)
            if not candidates:
                raise ValueError("GEMM recovery requires at least one GEMM node")
            if len(set(candidates)) != len(candidates):
                raise ValueError("GEMM recovery nodes must be distinct")

        chip = candidates[0].assigned_chiplet_id
        self._chip_id = chip
        operand_sizes = {}

        for parent in candidates:
            args = parent.kernel_args
            if (parent.assigned_chiplet_id != chip
                    or parent.assigned_core_id != self.gemm_core
                    or parent.cond_exec_en or parent.non_idempotent
                    or parent.node_type != "normal"
                    or parent.kernel_name != "__snax_bingo_kernel_gemm_full"
                    or not isinstance(args, SnaxBingoKernelGemmFullArgs)
                    or args.accumPrevC or args.input_C_addr != 0
                    or self.gemm_core != 0):
                raise ValueError("GEMM recovery requires unconditional overwrite-only GEMMs on core 0")
            if "*" in shapes:
                shape = shapes["*"]
            elif args.array_shape_idx in shapes:
                shape = shapes[args.array_shape_idx]
            else:
                raise ValueError(f"Unknown VersaCore array_shape_idx {args.array_shape_idx}")

            operands = (args.input_A_addr, args.input_B_addr, args.output_D_addr)
            home_cl = parent.assigned_cluster_id
            if (any(not isinstance(h, BingoMemAlloc) or h.mem_level != "L1" or h.offset
                    or h.chip_id != chip or h.cluster_id != home_cl or h.size <= 0
                    for h in operands)
                    or len(set(operands)) != 3):
                raise ValueError("GEMM recovery requires distinct whole home L1 buffers for A, B and D")
            if min(args.M, args.K, args.N) <= 0:
                raise ValueError("GEMM recovery requires positive M, K, N")
            a, b, d = operands
            a_bytes, b_bytes, d_bytes = _operand_bytes(args, shape)
            if a.size < a_bytes or b.size < b_bytes or d.size != d_bytes:
                raise ValueError("GEMM recovery requires complete inputs and a fully overwritten D")
            operand_sizes[parent] = (a_bytes, b_bytes, d_bytes)
            parent.gemm_recoverable = True
            self.registered_nodes.append(parent)

        # Validate any strict pairs (used by register_gemm_recovery_pair)
        for first, second in self.strict_forward_pairs:
            if not graph.has_edge(first, second) or graph.get_edge_data(first, second).get("cond"):
                raise ValueError("GEMM recovery pair requires an unconditional dependency edge")
            if first.assigned_cluster_id != second.assigned_cluster_id:
                raise ValueError("GEMM recovery pair requires both parents on one home cluster")
            if second.kernel_args.input_A_addr is not first.kernel_args.output_D_addr:
                raise ValueError("The second GEMM must use the first GEMM's D as its A")

        # Build complete handle reference index across the graph (including views)
        handle_refs = {}
        for node in graph.node_list:
            if not node.kernel_args:
                continue
            for field_name, value in vars(node.kernel_args).items():
                handle = value.base if isinstance(value, BingoMemAllocView) else value
                if isinstance(handle, BingoMemAlloc):
                    handle_refs.setdefault(handle, []).append((node, field_name))

        # Private-intermediate chain forwarding analysis (supports arbitrary-length chains)
        if self.forward:
            reg_set = set(self.registered_nodes)
            strict_firsts = {first for first, _ in self.strict_forward_pairs}
            for producer in self.registered_nodes:
                d_handle = producer.kernel_args.output_D_addr
                others = [
                    (node, fname) for node, fname in handle_refs.get(d_handle, ())
                    if (node, fname) != (producer, "output_D_addr")
                ]
                if not others:
                    continue
                if len(others) != 1:
                    if producer in strict_firsts:
                        extra = next(
                            (n, fn) for n, fn in others
                            if not (n in reg_set and fn == "input_A_addr")
                        )
                        raise ValueError(
                            f"Cannot forward {d_handle.name}: {extra[0].node_name}.{extra[1]} also uses it"
                        )
                    continue
                consumer, field_name = others[0]
                same_slot = (
                    consumer in reg_set
                    and consumer is not producer
                    and field_name == "input_A_addr"
                    and consumer.assigned_chiplet_id == producer.assigned_chiplet_id
                    and consumer.assigned_cluster_id == producer.assigned_cluster_id
                    and consumer.assigned_core_id == producer.assigned_core_id
                )
                if not same_slot:
                    if producer in strict_firsts:
                        raise ValueError(
                            f"Cannot forward {d_handle.name}: {consumer.node_name}.{field_name} also uses it"
                        )
                    continue
                if nx.has_path(graph, producer, consumer):
                    if graph.has_edge(producer, consumer) and graph.get_edge_data(producer, consumer).get("cond"):
                        continue
                    producer.gemm_fwd_out = True
                    consumer.gemm_fwd_in = True

        # Allocate fixed O(1) 3-buffer L1 scratch pool per spare cluster
        if self.spare_clusters is None:
            spare_cls = list(range(nclusters))
        else:
            spare_cls = sorted(set(self.spare_clusters))
            if any(not 0 <= sc < nclusters for sc in spare_cls):
                raise ValueError("GEMM recovery spare cluster out of range")

        for sc in spare_cls:
            recoverable_here = [n for n in self.registered_nodes if n.assigned_cluster_id != sc]
            if not recoverable_here:
                continue
            act_size = max(max(operand_sizes[n][0], operand_sizes[n][2]) for n in recoverable_here)
            b_size = max(operand_sizes[n][1] for n in recoverable_here)
            act0 = BingoMemAlloc(f"gemm_rec_act0_cl{sc}", act_size, "L1", chip, sc)
            act1 = BingoMemAlloc(f"gemm_rec_act1_cl{sc}", act_size, "L1", chip, sc)
            b_buf = BingoMemAlloc(f"gemm_rec_b_cl{sc}", b_size, "L1", chip, sc)
            self.pools[sc] = (act0, act1, b_buf, act_size, b_size)

            # Virtual nodes used ONLY by _watchdog_limits() to cover spare DMA/GEMM timings
            for parent in recoverable_here:
                a_bytes, b_bytes, d_bytes = operand_sizes[parent]
                a_h = parent.kernel_args.input_A_addr
                b_h = parent.kernel_args.input_B_addr
                d_h = parent.kernel_args.output_D_addr
                self._watchdog_nodes.append(BingoNode(
                    assigned_chiplet_id=chip, assigned_cluster_id=sc, assigned_core_id=self.dma_core,
                    node_name=f"{parent.node_name}_rec_copy_A_cl{sc}",
                    kernel_name="__snax_bingo_kernel_idma_1d_copy",
                    kernel_args=SnaxBingoKernelIdma1dCopyArgs(a_h, act0, a_h.size),
                ))
                self._watchdog_nodes.append(BingoNode(
                    assigned_chiplet_id=chip, assigned_cluster_id=sc, assigned_core_id=self.dma_core,
                    node_name=f"{parent.node_name}_rec_copy_B_cl{sc}",
                    kernel_name="__snax_bingo_kernel_idma_1d_copy",
                    kernel_args=SnaxBingoKernelIdma1dCopyArgs(b_h, b_buf, b_h.size),
                ))
                self._watchdog_nodes.append(BingoNode(
                    assigned_chiplet_id=chip, assigned_cluster_id=sc, assigned_core_id=self.dma_core,
                    node_name=f"{parent.node_name}_rec_copy_D_cl{sc}",
                    kernel_name="__snax_bingo_kernel_idma_1d_copy",
                    kernel_args=SnaxBingoKernelIdma1dCopyArgs(act1, d_h, d_h.size),
                ))

        if not self.pools:
            raise ValueError("GEMM recovery requires at least one spare cluster distinct from home")

    def extra_memory_handles(self) -> list:
        handles = []
        for sc in sorted(self.pools):
            act0, act1, b_buf, _, _ = self.pools[sc]
            handles.extend((act0, act1, b_buf))
        return handles

    def watchdog_virtual_nodes(self) -> list:
        return list(self._watchdog_nodes)

    def assign_ids(self, first_id):
        # Scheme 1 allocates 0 synthetic child GIDs.
        if any(p.cond_exec_en or p.non_idempotent for p in self.registered_nodes):
            raise ValueError("Conditional or protected parents cannot install GEMM recovery")

    def emit_configuration(self, stream, ncores, num_clusters, chiplet_id, handle_name_map):
        stream.write('#if !BINGO_GEMM_NODE_RECOVERY\n'
                     '#error "Enable bingo_gemm_node_recovery in the RTL configuration"\n'
                     '#endif\n')
        home_clusters = sorted({n.assigned_cluster_id for n in self.registered_nodes})
        for cl in home_clusters:
            stream.write(f'        _Static_assert(BINGO_CORE_TYPE_ID({cl}, {self.gemm_core}) == 1, '
                         '"GEMM recovery home slot type");\n')
        for sc in sorted(self.pools):
            stream.write(f'        _Static_assert(BINGO_CORE_TYPE_ID({sc}, {self.gemm_core}) == 1, '
                         '"GEMM recovery spare GEMM slot type");\n')
            stream.write(f'        _Static_assert(BINGO_CORE_TYPE_ID({sc}, {self.dma_core}) == 2, '
                         '"GEMM recovery spare DMA slot type");\n')

        stream.write(
            f"        bingo_gemm_rec_pool_t *__gemm_rec_pools = "
            f"(bingo_gemm_rec_pool_t *)bingo_l3_alloc(0x{chiplet_id:02x}, "
            f"{num_clusters}u * sizeof(bingo_gemm_rec_pool_t));\n"
        )
        for cl in range(num_clusters):
            if cl in self.pools:
                act0, act1, b_buf, act_sz, b_sz = self.pools[cl]
                stream.write(f"        __gemm_rec_pools[{cl}].act_buf[0] = (uint32_t)(uintptr_t){handle_name_map[act0]};\n")
                stream.write(f"        __gemm_rec_pools[{cl}].act_buf[1] = (uint32_t)(uintptr_t){handle_name_map[act1]};\n")
                stream.write(f"        __gemm_rec_pools[{cl}].b_buf      = (uint32_t)(uintptr_t){handle_name_map[b_buf]};\n")
                stream.write(f"        __gemm_rec_pools[{cl}].act_size   = {act_sz}u;\n")
                stream.write(f"        __gemm_rec_pools[{cl}].b_size     = {b_sz}u;\n")
            else:
                stream.write(f"        __gemm_rec_pools[{cl}].act_buf[0] = 0u;\n")
                stream.write(f"        __gemm_rec_pools[{cl}].act_buf[1] = 0u;\n")
                stream.write(f"        __gemm_rec_pools[{cl}].b_buf      = 0u;\n")
                stream.write(f"        __gemm_rec_pools[{cl}].act_size   = 0u;\n")
                stream.write(f"        __gemm_rec_pools[{cl}].b_size     = 0u;\n")

        slots = (1 << 31) | (int(self.forward) << 30)
        if self.pin_slots is not None:
            home_slot, spare_slot, dma_slot = self.pin_slots
            slots |= (1 << 29) | (dma_slot << 16) | (spare_slot << 8) | home_slot
        stream.write(
            f"        bingo_gemm_recovery_set(0x{slots:08x}u, "
            f"(uint32_t)(uintptr_t)__gemm_rec_pools, {num_clusters}u);\n"
        )


def GemmRecoveryPair(first, second, spare_cluster, spare_core, dma_core, tile_shape, forward=False):
    """Backward-compatible helper building a GemmRecoveryPlan for a dependent pair."""
    return GemmRecoveryPlan(
        nodes=[first, second],
        tile_shapes=tuple(tile_shape),
        forward=forward,
        spare_clusters=(spare_cluster,),
        dma_core=dma_core,
        gemm_core=spare_core,
        strict_forward_pairs=[(first, second)],
    )
