# Fanchen Kong <fanchen.kong@kuleuven.be>

import os
import json
import subprocess
import sys
import warnings

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    import site
    from importlib import reload
    reload(site)

try:
    import networkx as nx
except ImportError:
    print("networkx not found. Installing...")
    install_package("networkx")
    try:
        import networkx as nx
    except ImportError:
        # Manually add user site-packages if reload(site) didn't help
        import site
        user_site = site.getusersitepackages()
        if user_site not in sys.path:
            sys.path.append(user_site)
        import networkx as nx

from bingo_utils import DiGraphWrapper
from bingo_node import BingoNode
from bingo_sdc import DmrSupport
from bingo_fence_fb import fence_fb_types
from bingo_gemm_recovery import GemmRecoveryPair
import bingo_cost
from bingo_mem_handle import BingoMemAlloc, BingoMemAllocView, BingoMemSymbol, BingoMemFixedAddr
from bingo_kernel_args import (
    BingoKernelArgs,
    HostBingoKernelCerfGatingArgs,
    BINGO_GATING_MODE_TOP_K,
    BINGO_GATING_MODE_THRESHOLD,
    BINGO_GATING_MODE_STATIC,
    SnaxBingoKernelIdma1dCopyArgs,
    HostBingoKernelIdmaArgs,
    HostBingoKernelAraAddI32Args,
    SnaxBingoKernelInt32AddArgs,
    SnaxBingoKernelGemmFullArgs,
    SnaxBingoKernelGemmMinimalArgs,
    _SnaxBingoKernelGemmPlainArgs,
    _SnaxBingoKernelGemmQuantArgs,
)

def _deterministic_bipartite_matching(graph, count):
    """Kuhn matching with ascending left nodes and right neighbors."""
    right_to_left = {}

    def augment(left, seen):
        for _, right in sorted(graph[("L", left)]):
            if right in seen:
                continue
            seen.add(right)
            if right not in right_to_left or augment(right_to_left[right], seen):
                right_to_left[right] = left
                return True
        return False

    for left in range(count):
        augment(left, set())
    match = {}
    for right, left in sorted(right_to_left.items()):
        match[("L", left)] = ("R", right)
        match[("R", right)] = ("L", left)
    return match


def region(handle):
    # Match _process_addr: a view offset is relative to the raw allocation.
    if isinstance(handle, BingoMemAlloc):
        return handle, handle.offset
    if isinstance(handle, BingoMemAllocView):
        return handle.base, handle.offset
    if isinstance(handle, BingoMemSymbol):
        return ("symbol", handle.symbol_name), handle.offset
    if isinstance(handle, BingoMemFixedAddr):
        return ("fixed",), handle.address
    raise ValueError("Replay-safety and host-fallback checks need memory handles, not bare integer addresses")


def _validate_host_copy(args):
    if not isinstance(args.size, int) or args.size <= 0:
        raise ValueError("Host fallback copy size must be a positive integer")
    src, src_offset = region(args.src_addr)
    dst, dst_offset = region(args.dst_addr)
    if src == dst and max(src_offset, dst_offset) < min(
            src_offset + args.size, dst_offset + args.size):
        raise ValueError("Host fallback copy source and destination overlap in the same allocation")


def _validate_host_add(args):
    if type(args.num_elements) is not int or args.num_elements <= 0:
        raise ValueError("Host fallback int32 add num_elements must be a positive integer")
    output, offset = region(args.c_addr)
    size = 4 * args.num_elements
    for source in (args.a_addr, args.b_addr):
        base, source_offset = region(source)
        if output == base and max(offset, source_offset) < min(offset + size, source_offset + size):
            raise ValueError("Host fallback int32 add output overlaps an input in the same allocation")


# Explicit equivalents, field mappings and per-kernel checks only.
_HOST_FALLBACK_KERNELS = {
    ("__snax_bingo_kernel_idma_1d_copy", SnaxBingoKernelIdma1dCopyArgs):
        ("__host_bingo_kernel_idma", HostBingoKernelIdmaArgs,
         {"src_addr": "src_addr", "dst_addr": "dst_addr", "size": "size"}, _validate_host_copy),
    ("__snax_bingo_kernel_int32_add", SnaxBingoKernelInt32AddArgs):
        ("__host_bingo_kernel_add_i32", HostBingoKernelAraAddI32Args,
         {"input_a_addr": "a_addr", "input_b_addr": "b_addr", "output_addr": "c_addr",
          "num_elements": "num_elements"}, _validate_host_add),
}


def _regions_overlap(left, right, size):
    if not isinstance(size, int) or size <= 0:
        return False
    try:
        left_base, left_offset = region(left)
        right_base, right_offset = region(right)
    except ValueError:
        return False
    return left_base == right_base and max(left_offset, right_offset) < min(
        left_offset + size, right_offset + size)


def _add_replay_hazard(args):
    size = args.num_elements * 4 if isinstance(args.num_elements, int) else None
    return any(_regions_overlap(args.c_addr, source, size)
               for source in (args.a_addr, args.b_addr))


def _copy_replay_hazard(args):
    return _regions_overlap(args.src_addr, args.dst_addr, args.size)


def _gemm_replay_hazard(args):
    return getattr(args, "accumPrevC", 0) != 0


_EXIT_KERNELS = ("__snax_bingo_kernel_exit", "__host_bingo_kernel_exit")

# Descriptor field widths the hardware fixes; keep them in sync with
# bingo_hw_manager_top's ChipIdWidth and TaskIdWidth (and HeMAiA occamy_quad_ctrl's
# BingoTaskIdWidth = 12, and the remote_link layout check in bingo_hw_manager_top)
DESC_CHIP_ID_WIDTH = 8
DESC_TASK_ID_WIDTH = 12


def _idx_width(n: int) -> int:
    """Bits of an index 0 .. n-1 (at least one), as cf_math_pkg::idx_width."""
    return max(1, (n - 1).bit_length())

# Explicit known kernels only. Unknown kernels and bare addresses remain opt-in.
_REPLAY_SAFETY_KERNELS = {
    ("__snax_bingo_kernel_int32_add", SnaxBingoKernelInt32AddArgs): _add_replay_hazard,
    ("__snax_bingo_kernel_idma_1d_copy", SnaxBingoKernelIdma1dCopyArgs): _copy_replay_hazard,
    ("__snax_bingo_kernel_gemm_full", SnaxBingoKernelGemmFullArgs): _gemm_replay_hazard,
    ("__snax_bingo_kernel_gemm_minimal", SnaxBingoKernelGemmMinimalArgs): _gemm_replay_hazard,
    **{(name, _SnaxBingoKernelGemmPlainArgs): _gemm_replay_hazard for name in (
        "__snax_bingo_kernel_gemm_i8i8_i32", "__snax_bingo_kernel_gemm_i8i4_i32",
        "__snax_bingo_kernel_gemm_i4i4_i32", "__snax_bingo_kernel_gemm_i8i4_f16",
        "__snax_bingo_kernel_gemm_i8i8_f16")},
    ("__snax_bingo_kernel_gemm_i8i8_i8", _SnaxBingoKernelGemmQuantArgs): _gemm_replay_hazard,
}


class BingoDFG(DmrSupport, DiGraphWrapper[BingoNode]):
    """Data Flow Graph (DFG) for Bingo."""

    def __init__(self,
                 num_chiplets: int,
                 num_clusters_per_chiplet: int,
                 num_cores_per_cluster: int,
                 is_host_as_acc: bool,
                 chiplet_ids: list[int] = None,
                 dep_tag_width: int = 4,
                 core_type_ids: dict[tuple[int, int], int] | None = None,
                 allow_unsafe_replay: bool = False) -> None:
        super().__init__()
        # HW architecture parameters
        self.num_chiplets = num_chiplets
        self.num_clusters_per_chiplet = num_clusters_per_chiplet
        self.num_cores_per_cluster = num_cores_per_cluster + 1 if is_host_as_acc else num_cores_per_cluster
        self.is_host_as_acc = is_host_as_acc
        assert num_chiplets == len(chiplet_ids) or chiplet_ids is None, "Length of chiplet_ids must match num_chiplets"
        self.chiplet_ids = chiplet_ids if chiplet_ids else list(range(num_chiplets))
        # Identity-aware dependencies. Must match the hw_manager's EnableTaggedDeps
        # / DepTagWidth parameters. When enabled, bingo_compile_dfg runs the spill +
        # per-edge tag-allocation passes; the tag bits are always present in the
        # packed descriptor (= 0 when disabled), matching the RTL struct layout.
        self.enable_tagged_deps = True
        # Keep in sync with the RTL: cfg s1_quadrant.dep_tag_width -> DepTagWidth, exported
        # to SW as BINGO_DEP_TAG_WIDTH (occamy.h) / DEP_TAG_WIDTH (bingo_utils.h). The
        # default matches the schema default; pass dep_tag_width= when the cfg overrides it.
        self.dep_tag_width = dep_tag_width
        # Node ID counter
        # Make sure the node id is starts from 0
        self.id = -1
        self._next_cerf_group = 0
        self._gating_cerf_mappings: dict = {}  # gating_node → {expert_idx: cerf_group_id}
        # Same slot/type table as BINGO_CORE_TYPE_ID in generated occamy.h.
        # Only required by CERF fallback; existing graphs do not consult it.
        self.core_type_ids = dict(core_type_ids or {})
        # Platform discovery is only for A7 classification, not replay/fallback.
        self._wd_type_ids = dict(core_type_ids or {})
        if core_type_ids is None and os.environ.get("BINGO_PLATFORM_CFG"):
            from bingo_platform import parse_bingo_core_type_ids
            self._wd_type_ids = parse_bingo_core_type_ids(os.environ["BINGO_PLATFORM_CFG"])
        # Compile-time task-time estimates (bingo_cost.py), only with the environment
        # variable BINGO_TASK_TIME=1 (common.mk sets it for images built with
        # -DBINGO_TASK_TIME): without it the generated code does not change.
        self.task_time = os.environ.get("BINGO_TASK_TIME") == "1"
        self._task_time_platform = None
        if self.task_time and os.environ.get("BINGO_PLATFORM_CFG"):
            from bingo_platform import parse_task_time_platform
            found = parse_task_time_platform(os.environ["BINGO_PLATFORM_CFG"])
            self._task_time_platform = bingo_cost.platform_name(
                found["num_clusters"], found["num_cores"], found["tick_ps"])
        self._cerf_fallbacks: list[tuple[BingoNode, BingoNode]] = []
        self._cerf_group_fallbacks: list[tuple[BingoNode, BingoNode]] = []
        self._cerf_fallback_table: dict = {}
        self._cerf_fallback_nodes: set[BingoNode] = set()
        self._host_fallbacks: dict[BingoNode, BingoNode] = {}
        self._host_fallback_masks: dict[int, tuple[int, int]] = {}
        self._auto_host_fallback_types: set[tuple[int, int]] = set()
        self._auto_host_fallback_report: list[dict] = []
        self._init_dmr()
        self._gemm_recovery = None
        self.allow_unsafe_replay = allow_unsafe_replay
        self._unsafe_replay_warned: set[BingoNode] = set()

    def register_gemm_recovery_pair(self, first, second, *, spare_cluster, spare_core, dma_core, tile_shape, forward=False):
        """Register two stacked GEMMs. Forwarding declares their intermediate private to this offload."""
        if self._gemm_recovery is not None:
            raise ValueError("Hardware has one GEMM recovery pair per chip")
        self._gemm_recovery = GemmRecoveryPair(first, second, spare_cluster, spare_core, dma_core,
                                               tuple(tile_shape), forward)

    def _device_table_nodes(self):
        children = self._gemm_recovery.children if self._gemm_recovery else []
        return sorted([*self.node_list, *children], key=lambda node: node.node_id)

    def _node_no_replay(self, node: BingoNode) -> bool:
        """Resolve opt-in/automatic protection without changing the node's override."""
        host = (self.core_type_ids.get(
            (node.assigned_cluster_id, node.assigned_core_id)) == 0
            or (self.is_host_as_acc
                and node.assigned_core_id == self.num_cores_per_cluster - 1))
        excluded = (host or node.node_type != "normal"
                    or node.kernel_name in (
                        "__host_bingo_kernel_entry", "__snax_bingo_kernel_entry",
                        "__host_bingo_kernel_exit", "__snax_bingo_kernel_exit"))
        if excluded:
            if node.non_idempotent is True:
                raise ValueError("Host, dummy, gating, entry and exit tasks cannot be non_idempotent")
            return False
        hazardous = any(
            node.kernel_name == name and isinstance(node.kernel_args, args_type)
            and check(node.kernel_args)
            for (name, args_type), check in _REPLAY_SAFETY_KERNELS.items())
        if node.non_idempotent is False and hazardous:
            message = f"Task '{node.node_name}' is non-idempotent but explicitly permits unsafe replay"
            if not self.allow_unsafe_replay:
                raise ValueError(message)
            if node not in self._unsafe_replay_warned:
                warnings.warn(message, UserWarning, stacklevel=2)
                self._unsafe_replay_warned.add(node)
        return hazardous if node.non_idempotent is None else node.non_idempotent

    def bingo_add_node(self, node_obj: BingoNode, *, wd_class: int | None = None) -> None:
        """Add a node to the DFG."""
        if wd_class is not None:
            if type(wd_class) is not int or not 0 <= wd_class <= 7:
                raise ValueError("wd_class must be in 0..7")
            node_obj.wd_class = wd_class

        # Assign a unique ID to the node
        self.id += 1
        node_obj.node_id = self.id
        # Add the node to the graph and the lookup dictionaries
        self.add_node(node_obj)
    def bingo_add_edge(self, from_node_obj: BingoNode, to_node_obj: BingoNode, cond: bool = False, cond_dic: dict = None) -> None:
        """Add an edge to the DFG.

        Args:
            cond: If True, marks this as a conditional execution edge.
            cond_dic: Dict with gating policy. Implies cond=True. Keys:
                mode: 'top_k' | 'threshold' | 'static' | 'custom'
                k: int (for top_k), threshold: float (for threshold), etc.
        """
        if cond_dic is not None:
            cond = True
        self.add_edge(from_node_obj, to_node_obj, cond=cond, cond_dic=cond_dic or {})

    def bingo_add_cerf_fallback(self, primary: BingoNode, backup: BingoNode) -> None:
        """Register representative nodes, resolving their groups after CERF compilation.

        Pass core_type_ids=parse_bingo_core_type_ids(platformcfg) to BingoDFG
        so conflicts and same-type backups can be checked against the hardware.
        """
        if primary not in self or backup not in self:
            raise ValueError("CERF fallback representatives must belong to this DFG")
        if primary is backup:
            raise ValueError("CERF fallback needs distinct primary and backup nodes")
        if primary.assigned_chiplet_id != backup.assigned_chiplet_id:
            raise ValueError("CERF fallback groups must be on the same chiplet")
        pair = (primary, backup)
        if pair not in self._cerf_fallbacks:
            self._cerf_fallbacks.append(pair)

    def _validate_host_fallback(self, node: BingoNode) -> int:
        if node not in self:
            raise ValueError("Host fallback node must belong to this DFG")
        if self.num_chiplets != 1 or not self.is_host_as_acc:
            raise ValueError("Host fallback requires a single chiplet and is_host_as_acc=True")
        if (node.assigned_chiplet_id not in self.chiplet_ids
                or not 0 <= node.assigned_cluster_id < self.num_clusters_per_chiplet
                or not 0 <= node.assigned_core_id < self.num_cores_per_cluster - 1):
            raise ValueError("Host fallback requires an assigned device slot")
        if (node.node_type != "normal" or node.cond_exec_en
                or node._gating_node is not None or node.cerf_write_groups
                or any(data.get("cond", False) for _, _, data in
                       list(self.in_edges(node, data=True)) + list(self.out_edges(node, data=True)))):
            raise ValueError("Host fallback requires an ordinary unconditional device task")
        key = (node.kernel_name, type(node.kernel_args))
        if key == ("__snax_bingo_kernel_int32_add", SnaxBingoKernelInt32AddArgs):
            _validate_host_add(node.kernel_args)
        if self._node_no_replay(node):
            raise ValueError("Host fallback cannot replay a non-idempotent task (overlap or explicit marking)")
        if key not in _HOST_FALLBACK_KERNELS:
            raise ValueError(f"Host fallback kernel/args not whitelisted: {node.kernel_name}")
        type_id = self.core_type_ids.get((node.assigned_cluster_id, node.assigned_core_id))
        if not isinstance(type_id, int) or not 0 < type_id < 32:
            raise ValueError("Host fallback needs a nonzero core_type_ids entry for its device slot")
        host_slot = (0, self.num_cores_per_cluster - 1)
        if self.core_type_ids.get(host_slot) != 0:
            raise ValueError("Host fallback host slot must have core type 0")
        for other in self._host_fallbacks:
            if other is not node and self.core_type_ids.get(
                    (other.assigned_cluster_id, other.assigned_core_id)) == type_id \
                    and (node.assigned_chiplet_id, type_id) not in self._auto_host_fallback_types:
                raise ValueError("Only one host fallback per (chip, type) is supported")
        self._validate_host_fallback_type(node.assigned_chiplet_id, type_id)

        _HOST_FALLBACK_KERNELS[key][3](node.kernel_args)
        return type_id

    def _validate_host_fallback_type(self, chip: int, type_id: int) -> None:
        """Type conflicts are errors, not per-node eligibility failures."""
        if (chip, type_id) in self._sdc_types:
            raise ValueError("Host fallback conflicts with DMR for this type")
        for primary, backup in self._cerf_fallbacks:
            if self._host_fallbacks.get(primary) is backup:
                continue
            if (primary.assigned_chiplet_id == chip
                    and self.core_type_ids.get(
                        (primary.assigned_cluster_id, primary.assigned_core_id)) == type_id):
                raise ValueError("Host fallback conflicts with a handwritten CERF fallback for this type")
        for primary, _ in self._cerf_group_fallbacks:
            members = [primary]
            if primary.cond_exec_en:
                members += [n for n in self.node_list if n.cond_exec_en
                            and n.assigned_chiplet_id == primary.assigned_chiplet_id
                            and n.cond_exec_group_id == primary.cond_exec_group_id]
            if any(n.assigned_chiplet_id == chip
                   and self.core_type_ids.get(
                       (n.assigned_cluster_id, n.assigned_core_id)) == type_id
                   for n in members):
                raise ValueError("Host fallback conflicts with a handwritten CERF group fallback")

    def bingo_add_cerf_group_fallback(self, primary_group: BingoNode,
                                     backup_group: BingoNode) -> None:
        """Register group representatives; protect every nonzero device type.

        Groups resolve after router compilation, as with bingo_add_cerf_fallback.
        Every ordinary device member protects its slot using the P7c ordering,
        exit and substitute rules. Dummy descriptors and type 0 are excluded.
        """
        if primary_group not in self or backup_group not in self:
            raise ValueError("CERF fallback representatives must belong to this DFG")
        if primary_group is backup_group:
            raise ValueError("CERF fallback needs distinct primary and backup nodes")
        if primary_group.assigned_chiplet_id != backup_group.assigned_chiplet_id:
            raise ValueError("CERF fallback groups must be on the same chiplet")
        pair = (primary_group, backup_group)
        if pair not in self._cerf_group_fallbacks:
            self._cerf_group_fallbacks.append(pair)

    def bingo_auto_host_fallback(self, chip: int, core_type: int) -> list[BingoNode]:
        """Opt in to shared gp/gh B1 pairs for all eligible tasks of one type.

        Return selected backups in user-node order. Noneligible tasks are
        skipped with reasons in host_fallback_report.json. Manual registrations
        before or after this opt-in share gp/gh and the same ordering rules.
        Handwritten CERF and group fallback conflicts for this type raise
        ValueError, even when no individual task is eligible.
        For the selected primaries P of this (chip, type), each primary precedes
        its backup. User edges within P are mirrored between backups, never
        from a backup to a selected primary. External predecessors also precede
        the backup; external consumers wait for both primary and backup. No
        group-level sink-to-source edges are added in automatic mode.
        The logical contract is at least once, allowing idempotent rewrites:
        a completed primary may run its delayed backup after shared gh flips,
        but only after primary DONE, with whitelisted kernels, no input/output
        overlap and no A4 marking. This is not strict primary/backup exclusion.
        Partial DMA writes and post-fence late writes remain outside B1's model.
        Descriptor order prioritizes selected primaries and all their ancestors.
        The same stable topological rule drives sequencing, dummy passes, tags
        and emission; legacy modes retain their original order.
        Without this opt-in, the legacy explicit single-task API is unchanged.
        """
        if chip not in self.chiplet_ids or type(core_type) is not int or not 0 < core_type < 32:
            raise ValueError("Automatic host fallback needs an existing chip and a nonzero core type")
        self._validate_host_fallback_type(chip, core_type)
        self._auto_host_fallback_types.add((chip, core_type))
        candidates, skipped = [], {}
        original_nodes = [n for n in self.node_list if n not in self._host_fallbacks.values()]
        for node in original_nodes:
            if (node.assigned_chiplet_id != chip or self.core_type_ids.get(
                    (node.assigned_cluster_id, node.assigned_core_id)) != core_type):
                continue
            try:
                self._validate_host_fallback(node)
                candidates.append(node)
            except ValueError as error:
                skipped[node] = str(error)
        # Apply the protected-slot suffix check to the entire candidate set.
        # Removing a late ineligible task may invalidate earlier candidates.
        topo = list(nx.topological_sort(self))
        changed = True
        while changed:
            changed = False
            selected = set(candidates)
            for primary in list(candidates):
                late = [n for n in topo[topo.index(primary) + 1:]
                        if (n.assigned_chiplet_id, n.assigned_cluster_id, n.assigned_core_id)
                        == (primary.assigned_chiplet_id, primary.assigned_cluster_id,
                            primary.assigned_core_id)
                        and n.kernel_name and n not in selected
                        and n.kernel_name not in _EXIT_KERNELS]
                if late:
                    skipped[primary] = "Protected slot has mandatory suffix outside selected primaries: " + \
                        ", ".join(n.node_name for n in late)
                    candidates.remove(primary)
                    changed = True
        backups = [self.bingo_add_host_fallback(n) for n in candidates]
        self._auto_host_fallback_report = [
            row for row in self._auto_host_fallback_report
            if (row["chip"], row["core_type"]) != (chip, core_type)]
        for node in original_nodes:
            if node in candidates or node in skipped:
                self._auto_host_fallback_report.append(dict(
                    chip=chip, core_type=core_type, node_id=node.node_id,
                    node_name=node.node_name, selected=node in candidates,
                    reason=skipped.get(node, ""),
                    backup_id=self._host_fallbacks[node].node_id if node in candidates else None))
        return backups

    def bingo_add_host_fallback(self, node: BingoNode) -> BingoNode:
        """Protect one whitelisted task with an equivalent type-0 host task.

        The compiler shares the source and output handles, orders the backup
        before all consumers, and registers the CERF fallback. Repeated calls
        for the same node return the same backup. Only single-offload,
        pre-kernel fault injection is covered: not a DMA stuck after partial
        writes or late writes after fencing. Live substitutes replay first;
        host fallback requires this type to become stuck/rejected.
        """
        if node in self._host_fallbacks:
            return self._host_fallbacks[node]
        self._validate_host_fallback(node)
        kernel, args_type, fields, _ = _HOST_FALLBACK_KERNELS[(node.kernel_name, type(node.kernel_args))]
        args = node.kernel_args
        backup = BingoNode(
            node.assigned_chiplet_id, 0, self.num_cores_per_cluster - 1,
            node_name=f"__host_fallback_{node.node_name}", kernel_name=kernel,
            kernel_args=args_type(**{target: getattr(args, source) for target, source in fields.items()}))
        self.bingo_add_node(backup)
        self._host_fallbacks[node] = backup
        return backup

    def _expand_host_fallbacks(self) -> None:
        """Read the final user edges before entry/exit insertion."""
        for chip, type_id in self._auto_host_fallback_types:
            self._validate_host_fallback_type(chip, type_id)
        edges = {primary: (list(self.predecessors(primary)), list(self.successors(primary)))
                 for primary in self._host_fallbacks}
        selected = {}
        for primary in self._host_fallbacks:
            key = (primary.assigned_chiplet_id, self.core_type_ids.get(
                (primary.assigned_cluster_id, primary.assigned_core_id)))
            selected.setdefault(key, set()).add(primary)
        for primary, backup in self._host_fallbacks.items():
            self._validate_host_fallback(primary)
            if backup not in self:
                raise ValueError("Generated host fallback was removed from the DFG")
            key = (primary.assigned_chiplet_id, self.core_type_ids.get(
                (primary.assigned_cluster_id, primary.assigned_core_id)))
            automatic = key in self._auto_host_fallback_types
            for pred in edges[primary][0]:
                if automatic and pred in selected[key]:
                    self.bingo_add_edge(self._host_fallbacks[pred], backup)
                else:
                    self.bingo_add_edge(pred, backup)
            for succ in edges[primary][1]:
                if not automatic or succ not in selected[key]:
                    self.bingo_add_edge(backup, succ)
            if automatic:
                self.bingo_add_edge(primary, backup)
        if self._host_fallbacks and not nx.is_directed_acyclic_graph(self):
            raise ValueError("Host fallback expansion would create a cycle")

    def _bingo_topological_order(self) -> list[BingoNode]:
        """Stable D-union-P-first order, only for opt-in automatic pairs.

        Recompute the ancestor closure after graph transforms, including dummy
        nodes. Moving an ancestor-closed set to the front preserves every edge
        and the original relative order within both partitions.
        """
        topo = list(nx.topological_sort(self))
        primaries = {
            n for n in self._host_fallbacks
            if (n.assigned_chiplet_id, self.core_type_ids.get(
                (n.assigned_cluster_id, n.assigned_core_id)))
            in self._auto_host_fallback_types}
        priority = set(primaries)
        primaries.update(self._sdc_pairs)
        priority.update(primaries)
        for primary in primaries:
            priority.update(nx.ancestors(self, primary))
        return [n for n in topo if n in priority] + [n for n in topo if n not in priority]

    def _compile_host_fallbacks(self) -> None:
        """Reserve private groups after manual groups and routers, then use P7c."""
        for chip, type_id in self._auto_host_fallback_types:
            self._validate_host_fallback_type(chip, type_id)
        shared_groups = {}
        for primary, backup in self._host_fallbacks.items():
            self._validate_host_fallback(primary)
            key = (primary.assigned_chiplet_id, self.core_type_ids[
                (primary.assigned_cluster_id, primary.assigned_core_id)])
            if key not in shared_groups:
                shared_groups[key] = (self._alloc_cerf_group(), self._alloc_cerf_group())
            gp, gh = shared_groups[key]
            controlled = (1 << gp) | (1 << gh)
            for node in self.node_list:
                mask = getattr(node.kernel_args, "cerf_controlled_mask", 0)
                written = sum(1 << g for g in set(node.cerf_write_groups))
                if (mask | written) & controlled:
                    raise ValueError("A gating node controls private host fallback groups")
            for node, group in ((primary, gp), (backup, gh)):
                node.cond_exec_en = True
                node.cond_exec_group_id = group
                node.cond_exec_invert = False
            chip = primary.assigned_chiplet_id
            old_mask, old_value = self._host_fallback_masks.get(chip, (0, 0))
            self._host_fallback_masks[chip] = (old_mask | controlled, old_value | (1 << gp))
            self.bingo_add_cerf_fallback(primary, backup)

    @staticmethod
    def _cerf_slot(node):
        return (node.assigned_chiplet_id, node.assigned_cluster_id, node.assigned_core_id)

    def _cerf_core_type(self, node) -> int:
        key = (node.assigned_cluster_id, node.assigned_core_id)
        if key not in self.core_type_ids:
            raise ValueError(f"Missing core_type_ids for CERF fallback slot {self._cerf_slot(node)}")
        value = self.core_type_ids[key]
        if not isinstance(value, int) or not 0 <= value < 32:
            raise ValueError(f"CERF fallback core type {value} does not fit its 32-bit mask")
        return value

    def _cerf_fallback_pairs(self) -> list:
        """(primary, backup) per explicit fallback, then one per member of each group fallback."""
        pairs = list(self._cerf_fallbacks)
        for primary, backup in self._cerf_group_fallbacks:
            if not primary.cond_exec_en or not backup.cond_exec_en:
                raise ValueError("CERF group fallback representatives need CERF groups")
            members = [n for n in self.node_list
                       if n.assigned_chiplet_id == primary.assigned_chiplet_id
                       and n.cond_exec_en and n.cond_exec_group_id == primary.cond_exec_group_id
                       and n.node_type != "dummy"
                       and n.kernel_name not in _EXIT_KERNELS
                       and self._cerf_core_type(n) != 0]
            pairs.extend((n, backup) for n in members if (n, backup) not in pairs)
        return pairs

    def _plan_cerf_fallbacks(self, pairs: list) -> dict:
        """Validate every pair and collect what the fallbacks need, without changing the DFG:
        the table entry per (chip, type), the protected slot of each primary, the ordering
        edges from each primary branch to its backup, and the possible substitute slots."""
        slot = self._cerf_slot
        plan = dict(table={}, protected={}, fallback_nodes=set(), backup_nodes=set(),
                    ordering_edges=[], same_type_backups=[],
                    substitutes={})  # slot -> (primary group, primary nodes)
        table, protected, substitutes = plan["table"], plan["protected"], plan["substitutes"]
        for primary, backup in pairs:
            if primary not in self or backup not in self:
                raise ValueError("CERF fallback representatives must belong to this DFG")
            if primary.assigned_chiplet_id != backup.assigned_chiplet_id:
                raise ValueError("CERF fallback groups must be on the same chiplet")
            for node in (primary, backup):
                if (not node.cond_exec_en or node.cond_exec_invert
                        or not 0 <= node.cond_exec_group_id < 32):
                    raise ValueError(f"CERF fallback node '{node.node_name}' needs a non-inverted CERF group")
            clear, set_group = primary.cond_exec_group_id, backup.cond_exec_group_id
            if clear == set_group:
                raise ValueError("CERF fallback primary and backup need distinct groups")
            chip = primary.assigned_chiplet_id
            type_id = self._cerf_core_type(primary)
            key = (chip, type_id)
            if key in table and table[key][2:] != (clear, set_group):
                raise ValueError(f"Conflicting CERF fallback entries for chip {chip} core type {type_id}")
            table.setdefault(key, (primary.assigned_cluster_id, primary.assigned_core_id,
                                   clear, set_group))
            if slot(primary) in protected and protected[slot(primary)] != clear:
                raise ValueError(f"Conflicting CERF fallback groups for protected slot {slot(primary)}")
            protected[slot(primary)] = clear

            groups = [
                [n for n in self.node_list if n.assigned_chiplet_id == chip
                 and n.cond_exec_en and n.cond_exec_group_id == group]
                for group in (clear, set_group)
            ]
            for nodes in groups:
                if any(n.cond_exec_invert for n in nodes):
                    raise ValueError("CERF fallback groups cannot contain inverted tasks")
                # Disabling the backup's SW guard is only sound for a dedicated
                # expert group, not multiple experts sharing a hardware group.
                owners = {(n._gating_node, n._cond_node_index) for n in nodes
                          if n._gating_node is not None}
                if len(owners) > 1:
                    raise ValueError("CERF fallback requires dedicated groups, not shared expert groups")
            primary_nodes, backups = groups
            if any(self._node_no_replay(n) for n in primary_nodes):
                warnings.warn(
                    f"CERF primary group {clear} contains non-idempotent tasks; "
                    "the backup must not read the primary output",
                    UserWarning, stacklevel=3)
            primary_set, backup_set = set(primary_nodes), set(backups)
            sinks = [n for n in primary_nodes if not any(s in primary_set for s in self.successors(n))]
            sources = [n for n in backups if not any(p in backup_set for p in self.predecessors(n))]
            if (self._host_fallbacks.get(primary) is backup
                    and (chip, type_id) in self._auto_host_fallback_types):
                plan["ordering_edges"].append((primary, backup))
            else:
                plan["ordering_edges"].extend((sink, source) for sink in sinks for source in sources)
            plan["fallback_nodes"].update(primary_set | backup_set)
            plan["backup_nodes"].update(backup_set)
            if any(self._cerf_core_type(n) == type_id for n in backups):
                plan["same_type_backups"].append(primary.node_name)
            # Possible substitutes: the other slots of this type on the chip
            # that hold no backup task. When one of them dies too, holding the
            # primary's tasks, the type is stuck and the CERF must also skip
            # its own exit, or that exit blocks the exit chain. Type 0 slots
            # never substitute each other.
            if type_id != 0:
                backup_slots = {slot(n) for n in backups}
                for (cluster, core), other_type in self.core_type_ids.items():
                    other = (chip, cluster, core)
                    if other_type != type_id or other == slot(primary) or other in backup_slots:
                        continue
                    if other in substitutes and substitutes[other][0] != clear:
                        raise ValueError(f"Conflicting CERF fallback groups for substitute slot {other}")
                    substitutes.setdefault(other, (clear, primary_nodes))

        for sub_slot, (group, _) in substitutes.items():
            if sub_slot in protected and protected[sub_slot] != group:
                raise ValueError(f"Conflicting CERF fallback groups for protected slot {sub_slot}")
        return plan

    def _check_cerf_fallback_order(self, plan: dict) -> list:
        """With the ordering edges added: still a DAG, and nothing outside the primary's group
        follows the primary branch on its protected slot (except the exit). Returns the
        substitutes with tasks that do not precede the primary branch (only warned about:
        without the fallback the second death stalls as well)."""
        slot = self._cerf_slot
        preview = nx.DiGraph(self)
        preview.add_edges_from(plan["ordering_edges"])
        if not nx.is_directed_acyclic_graph(preview):
            raise ValueError("CERF fallback branch ordering would create a cycle")
        topo = list(nx.topological_sort(preview))
        for protected_slot, group in plan["protected"].items():
            first = next(i for i, n in enumerate(topo)
                         if slot(n) == protected_slot and n.cond_exec_en
                         and n.cond_exec_group_id == group)
            for node in topo[first + 1:]:
                if slot(node) != protected_slot or not node.kernel_name:
                    continue
                if node.kernel_name in _EXIT_KERNELS:
                    continue
                if not node.cond_exec_en or node.cond_exec_group_id != group or node.cond_exec_invert:
                    raise ValueError(
                        f"Task '{node.node_name}' on protected slot {protected_slot} "
                        f"follows the primary branch outside CERF group {group}")
        late_substitutes = []
        for sub_slot, (group, primary_nodes) in plan["substitutes"].items():
            before = set().union(*(nx.ancestors(preview, n) for n in primary_nodes))
            late = [n.node_name for n in self.node_list
                    if slot(n) == sub_slot and n.kernel_name and n.kernel_name not in _EXIT_KERNELS
                    and n not in before
                    and not (n.cond_exec_en and n.cond_exec_group_id == group
                             and not n.cond_exec_invert)]
            if late:
                late_substitutes.append((sub_slot, late))
        return late_substitutes

    def _apply_cerf_fallbacks(self, plan: dict) -> None:
        """Add the ordering edges, gate the exits of protected and substitute slots with
        the primary's group, and leave the backup branch to CERF alone."""
        for source, target in plan["ordering_edges"]:
            if not self.has_edge(source, target):
                self.bingo_add_edge(source, target)
        exit_groups = {**{s: g for s, (g, _) in plan["substitutes"].items()}, **plan["protected"]}
        for node in self.node_list:
            if self._cerf_slot(node) in exit_groups and node.kernel_name in _EXIT_KERNELS:
                node.cond_exec_en = True
                node.cond_exec_group_id = exit_groups[self._cerf_slot(node)]
                node.cond_exec_invert = False
        # The router selected the primary, so its activation array still says
        # "skip backup" after a hardware fallback. CERF alone gates that branch.
        for node in plan["backup_nodes"]:
            node._gating_node = None
            node._cond_node_index = None
            if node.kernel_args:
                node.kernel_args._gating_sp_c_expr = None
                node.kernel_args._cond_node_index = None
        self._cerf_fallback_table = plan["table"]
        self._cerf_fallback_nodes = plan["fallback_nodes"]

    def _compile_cerf_fallbacks(self) -> None:
        """Add branch ordering, guard protected exits and build one table per chip."""
        if not self._cerf_fallbacks and not self._cerf_group_fallbacks:
            return
        plan = self._plan_cerf_fallbacks(self._cerf_fallback_pairs())
        late_substitutes = self._check_cerf_fallback_order(plan)
        self._apply_cerf_fallbacks(plan)
        for name in plan["same_type_backups"]:
            warnings.warn(
                f"CERF fallback for '{name}' has a same-type backup; reachable "
                "substitution levels can select it as a substitute and prevent degradation",
                UserWarning, stacklevel=2)
        for sub_slot, late in late_substitutes:
            warnings.warn(
                f"CERF fallback: tasks {late} on possible substitute slot {sub_slot} do not "
                "precede the primary branch; if both cores of its type die, the fallback stalls",
                UserWarning, stacklevel=2)


    def bingo_insert_node_between(self, from_node_obj: BingoNode, to_node_obj: BingoNode, new_node_obj: BingoNode) -> None:
        """Insert a new node between two existing nodes in the DFG."""
        if not self.has_edge(from_node_obj, to_node_obj):
            raise ValueError(f"No edge exists between {from_node_obj.node_name} and {to_node_obj.node_name}")

        # Preserve edge attributes (e.g. cond) before removal
        edge_data = dict(self[from_node_obj][to_node_obj])

        self.bingo_add_node(new_node_obj)
        self.remove_edge(from_node_obj, to_node_obj)

        # src → new_node: unconditional (dummy nodes must always execute)
        self.add_edge(from_node_obj, new_node_obj)
        # new_node → dst: inherit original edge attributes
        self.add_edge(new_node_obj, to_node_obj, **edge_data)
    
    def bingo_insert_node_after(self, existing_node_obj: BingoNode, new_node_obj: BingoNode, successors_to_move: list[BingoNode] = None) -> None:
        """Insert a new node after an existing node in the DFG."""
        if successors_to_move is None:
            successors_to_move = list(self.successors(existing_node_obj))

        # Preserve edge attributes before removal
        succ_edge_data = {}
        for succ in successors_to_move:
            succ_edge_data[succ] = dict(self[existing_node_obj][succ])

        self.bingo_add_node(new_node_obj)

        for succ in successors_to_move:
            self.remove_edge(existing_node_obj, succ)

        # existing → new_node: unconditional
        self.add_edge(existing_node_obj, new_node_obj)

        # new_node → successors: inherit original edge attributes
        for succ in successors_to_move:
            self.add_edge(new_node_obj, succ, **succ_edge_data[succ])
    
    def bingo_transform_dfg_add_entry_node(self) -> None:
        """Transform the DFG to add one entry node."""
        # Find all the start nodes (nodes with no predecessors)
        # We do this BEFORE adding the entry node, otherwise the entry node (which has 0 predecessors initially)
        # will be included, leading to a self-loop when we connect entry_node -> start_nodes.
        start_nodes = [node for node in self.node_list if self.in_degree(node) == 0]

        # We will add one entry node at the beginning of the DFG
        if self.is_host_as_acc:
            entry_node = BingoNode(
                assigned_chiplet_id=0,
                assigned_cluster_id=0,
                assigned_core_id=self.num_cores_per_cluster -1,
                kernel_name="__host_bingo_kernel_entry"
            )
        else:
            entry_node = BingoNode(
                assigned_chiplet_id=0,
                assigned_cluster_id=0,
                assigned_core_id=0,
                kernel_name="__snax_bingo_kernel_entry"
            )
        self.bingo_add_node(entry_node)
        # Connect the entry node to all start nodes
        for start_node in start_nodes:
            self.bingo_add_edge(entry_node, start_node)
        
        
    def bingo_transform_dfg_add_exit_nodes(self) -> None:
        """Transform the DFG to add external nodes."""
        # Notice here the exit nodes are correlated with the hw architecture
        # Since we use the host core to do the simd ops,
        # We configure each cluster to have 2(gemm, dma) + 1(simd) accs 
        # But the host core only fetches the cluster0's simd ready queue
        # The other clusters' simd ready queue are not used
        # We need to add num_cluseter*(num_cores_per_cluster-1) [all the normal cores] + 1 [host core] exit nodes for each of the chiplets
        # We put those nodes at the end of user-specified nodes and put them in serials
        # first is all the normal cores and then finally the host core
        
        # We generate exit nodes for each chiplet in parallel
        print("Adding exit nodes for each chiplet...")
        for chiplet_id in self.chiplet_ids:
            # A chiplet is locally done when no successor remains on that same
            # chiplet; remote successors are completion signals for other chips.
            local_end_nodes = [
                node for node in self.node_list
                if node.assigned_chiplet_id == chiplet_id
                and not any(
                    succ.assigned_chiplet_id == chiplet_id
                    for succ in self.successors(node)
                )
            ]
            current_chiplet_exit_nodes = []
            
            # 1. Normal cores
            for cluster_id in range(self.num_clusters_per_chiplet):
                for core_id in range(self.num_cores_per_cluster):
                    # Skip the simd core for now
                    if self.is_host_as_acc and core_id == (self.num_cores_per_cluster -1):
                        continue
                    exit_node = BingoNode(
                        assigned_chiplet_id=chiplet_id,
                        assigned_cluster_id=cluster_id,
                        assigned_core_id=core_id,
                        kernel_name="__snax_bingo_kernel_exit"
                    )
                    self.bingo_add_node(exit_node)
                    current_chiplet_exit_nodes.append(exit_node)

            # 2. Host core
            exit_node_host = BingoNode(
                assigned_chiplet_id=chiplet_id,
                assigned_cluster_id=0,
                assigned_core_id=self.num_cores_per_cluster - 1,
                kernel_name="__host_bingo_kernel_exit"
            )
            self.bingo_add_node(exit_node_host)
            current_chiplet_exit_nodes.append(exit_node_host)

            # 3. Connect end nodes to the first exit node
            for end_node in local_end_nodes:
                self.bingo_add_edge(end_node, current_chiplet_exit_nodes[0])
            # 4. Chain the exit nodes within this chiplet
            for i in range(1, len(current_chiplet_exit_nodes)):
                self.bingo_add_edge(current_chiplet_exit_nodes[i-1], current_chiplet_exit_nodes[i])
    def bingo_transform_dfg_add_dummy_set_nodes(self) -> None:
        """Transform the DFG to add dummy nodes."""
        # The idea of the dummy set nodes is to solve the problem of this kind
        #            simd(Cl0)
        #           /         \
        #          |           |
        #          v           v
        #         dma(Cl0)    gemm(Cl1)
        # We need the dummy set task
        #            simd(Cl0)
        #           /         \\
        #          |           || <--  notice the double line here, it is a fake edge 
        #          |           ||      since we explicitly create the dummy task with the same type of the simd task
        #          v           vv      all we need to do is to push the dummy task after the simd task to describe this dependency
        #         dma(Cl0)    dummy dep set simd task(Cl1)
        #                      |
        #                      v
        #                    gemm(Cl1)
        for cur_node in (self._bingo_topological_order()
                         if self._auto_host_fallback_types else self.node_list):
            # First find all the successors
            succs_list = [
                succ for succ in self.successors(cur_node)
            ]
            # For all the remote successors, we insert a dummy set node
            remote_succ_list = [
                succ for succ in succs_list
                if succ.assigned_chiplet_id != cur_node.assigned_chiplet_id
            ]
            local_succ_list = [
                succ for succ in succs_list
                if succ.assigned_chiplet_id == cur_node.assigned_chiplet_id
            ]
            if remote_succ_list:
                # Group remote successors by target cluster and core. A broadcast
                # dep-set has one (cluster, target_core, source_core) position
                # replicated across chiplets, so mixing clusters in one group
                # cannot be represented by a single dependency tag.
                remote_succs_by_cluster_core: dict[tuple[int, int], list[BingoNode]] = {}
                for remote_succ in remote_succ_list:
                    key = (remote_succ.assigned_cluster_id, remote_succ.assigned_core_id)
                    remote_succs_by_cluster_core.setdefault(key, []).append(remote_succ)

                for (_cluster_id, core_id), group in remote_succs_by_cluster_core.items():
                    chiplets_in_group = set(s.assigned_chiplet_id for s in group)
                    # A genuine broadcast covers ALL other chiplets AND there are at
                    # least two of them. The `num_chiplets > 2` guard is essential:
                    # at num_chiplets==2 a single point-to-point remote edge trivially
                    # "covers all (one) other chiplets" and would be mis-flagged as a
                    # broadcast -> the RTL multicasts (AW=0xFF) to EVERY chiplet,
                    # including the producer's own, leaving a stray (tagged) set with
                    # no consumer to drain it. Such a single edge must use a targeted
                    # dummy_set instead.
                    if self.num_chiplets > 2 and len(chiplets_in_group) == (self.num_chiplets - 1):
                        # Broadcast: one dummy_set blocks cur_node's core and sets the bit on all chiplets
                        print(f"Node {cur_node.node_name} is a broadcast node to set all chiplets for core {core_id}.")
                        dummy_set_node = BingoNode(
                            assigned_chiplet_id=cur_node.assigned_chiplet_id,
                            assigned_cluster_id=cur_node.assigned_cluster_id,      # must be the same type of the cur_node to block the execution
                            assigned_core_id=cur_node.assigned_core_id,            # must be the same type of the cur_node to block the execution
                            kernel_name= None
                        )
                        dummy_set_node.node_type = "dummy"
                        dummy_set_node.dep_set_enable = True
                        dummy_set_node.dep_set_list = [group[0].assigned_core_id]
                        dummy_set_node.dep_set_cluster_id = group[0].assigned_cluster_id
                        dummy_set_node.dep_set_chiplet_id = group[0].assigned_chiplet_id # should be fine since it is a broadcast type
                        dummy_set_node.dep_check_enable = False
                        dummy_set_node.dep_check_list = []
                        dummy_set_node.remote_dep_set_all = True
                        # Add the dummy set node after cur_node for remote successors in this core group
                        self.bingo_insert_node_after(cur_node, dummy_set_node, group)
                    else:
                        # Normal case: one dummy_set per remote successor
                        for remote_succ in group:
                            print(f"Adding dummy set node for {cur_node.node_name} to remote successor {remote_succ.node_name}")
                            dummy_set_node = BingoNode(
                                assigned_chiplet_id=cur_node.assigned_chiplet_id,
                                assigned_cluster_id=cur_node.assigned_cluster_id,      # must be the same type of the cur_node to block the execution
                                assigned_core_id=cur_node.assigned_core_id,            # must be the same type of the cur_node to block the execution
                                kernel_name= None
                            )
                            dummy_set_node.node_type = "dummy"
                            dummy_set_node.dep_set_enable = True
                            dummy_set_node.dep_set_list = [remote_succ.assigned_core_id]
                            dummy_set_node.dep_set_cluster_id = remote_succ.assigned_cluster_id
                            dummy_set_node.dep_set_chiplet_id = remote_succ.assigned_chiplet_id
                            dummy_set_node.dep_check_enable = False
                            dummy_set_node.dep_check_list = []
                            dummy_set_node.remote_dep_set_all = False
                            # Add the dummy set node to the graph
                            self.bingo_insert_node_between(cur_node, remote_succ, dummy_set_node)
            if len(local_succ_list) > 1:
                # Now the local multiple successor case
                # We need local_successors-1 dummy set nodes
                print(f"Adding dummy set nodes for {cur_node.node_name} with local successors {[succ.node_name for succ in local_succ_list]}")

                # Prioritize edges where the successor node has the same assigned core as cur_node
                prioritized_indices = [i for i, succ in enumerate(local_succ_list)
                                      if succ.assigned_core_id == cur_node.assigned_core_id]
                other_indices = [i for i in range(len(local_succ_list)) if i not in prioritized_indices]
                # Combine prioritized first, then others
                ordered_indices = prioritized_indices + other_indices

                # Only need local_successors-1 dummy set nodes
                for idx in ordered_indices[:len(local_succ_list)-1]:
                    succ = local_succ_list[idx]
                    dummy_set_node = BingoNode(
                        assigned_chiplet_id=cur_node.assigned_chiplet_id,
                        assigned_cluster_id=cur_node.assigned_cluster_id,      # must be the same type of the cur_node to block the execution
                        assigned_core_id=cur_node.assigned_core_id,            # must be the same type of the cur_node to block the execution
                        kernel_name=None
                    )
                    dummy_set_node.node_type = "dummy"
                    dummy_set_node.dep_set_enable = True
                    dummy_set_node.dep_set_list = [succ.assigned_core_id]
                    dummy_set_node.dep_set_cluster_id = succ.assigned_cluster_id
                    dummy_set_node.dep_set_chiplet_id = succ.assigned_chiplet_id
                    dummy_set_node.dep_check_enable = False
                    dummy_set_node.dep_check_list = []
                    dummy_set_node.remote_dep_set_all = False
                    # Add the dummy set node to the graph
                    self.bingo_insert_node_between(cur_node, succ, dummy_set_node)
                    
    def bingo_transform_dfg_add_dummy_check_nodes(self) -> None:
        '''Transform the DFG to add dummy check nodes.

        Two cases require dummy_check insertion:

        Case 1 (same-core): A node has 2+ predecessors on the SAME core
        (different clusters). Both write to the same dep_matrix column.
        Insert dummy_checks to serialize consumption of that column.

        Case 2 (multi-core): A node has predecessors from 2+ DIFFERENT cores.
        Without dummy_checks, the node's dep_check_code would be a multi-bit
        mask (e.g., 0b110 for core 1 + core 2). This holds one column set
        while waiting for the other, creating a deadlock window when combined
        with the dep_matrix overlap detection and done queue HOL blocking.

        Solution: each dep_check (whether dummy or final normal task) must
        check exactly ONE core column. For N distinct predecessor cores,
        insert N-1 dummy_check nodes, each consuming one core's signal.
        The final normal task checks only the last remaining core.
        '''
        for cur_node in (self._bingo_topological_order()
                         if self._auto_host_fallback_types else self.node_list):
            preds_list = [
                pred for pred in self.predecessors(cur_node)
            ]
            # Group predecessors by core_id
            predecessor_core_dict = {}
            for pred in preds_list:
                if pred.assigned_core_id not in predecessor_core_dict:
                    predecessor_core_dict[pred.assigned_core_id] = []
                predecessor_core_dict[pred.assigned_core_id].append(pred)

            # ---- Case 1: same-core groups with 2+ predecessors ----
            for core_id, preds in predecessor_core_dict.items():
                if len(preds) >= 2:
                    print(f"Adding dummy check nodes for {cur_node.node_name} "
                          f"with same-core predecessors {[p.node_name for p in preds]} (core {core_id})")
                    for i in range(len(preds) - 1):
                        dummy_check_node = BingoNode(
                            assigned_chiplet_id=cur_node.assigned_chiplet_id,
                            assigned_cluster_id=cur_node.assigned_cluster_id,
                            assigned_core_id=cur_node.assigned_core_id,
                            kernel_name=None
                        )
                        dummy_check_node.node_type = "dummy"
                        dummy_check_node.dep_check_enable = True
                        dummy_check_node.dep_check_list = [preds[i].assigned_core_id]
                        dummy_check_node.dep_set_enable = False
                        dummy_check_node.dep_set_list = []
                        dummy_check_node.dep_set_cluster_id = 0
                        dummy_check_node.dep_set_chiplet_id = 0
                        dummy_check_node.remote_dep_set_all = False
                        self.bingo_insert_node_between(preds[i], cur_node, dummy_check_node)

            # ---- Case 2: multi-core predecessors ----
            remaining_preds = [
                pred for pred in self.predecessors(cur_node)
                if not (pred.node_type == "dummy" and pred.dep_check_enable)
            ]
            remaining_core_ids = sorted(set(pred.assigned_core_id for pred in remaining_preds))

            if len(remaining_core_ids) >= 2:
                cores_to_split = remaining_core_ids[:-1]
                for split_core in cores_to_split:
                    core_preds = [p for p in self.predecessors(cur_node)
                                  if p.assigned_core_id == split_core
                                  and not (p.node_type == "dummy" and p.dep_check_enable)]
                    if not core_preds:
                        continue
                    pred = core_preds[0]
                    print(f"Adding multi-core dummy check for {cur_node.node_name}: "
                          f"splitting {pred.node_name} (core {split_core})")
                    dummy_check_node = BingoNode(
                        assigned_chiplet_id=cur_node.assigned_chiplet_id,
                        assigned_cluster_id=cur_node.assigned_cluster_id,
                        assigned_core_id=cur_node.assigned_core_id,
                        kernel_name=None
                    )
                    dummy_check_node.node_type = "dummy"
                    dummy_check_node.dep_check_enable = True
                    dummy_check_node.dep_check_list = [split_core]
                    dummy_check_node.dep_set_enable = False
                    dummy_check_node.dep_set_list = []
                    dummy_check_node.dep_set_cluster_id = 0
                    dummy_check_node.dep_set_chiplet_id = 0
                    dummy_check_node.remote_dep_set_all = False
                    self.bingo_insert_node_between(pred, cur_node, dummy_check_node)

    def bingo_transform_add_core_sequencing_edges(self) -> int:
        """Add edges between consecutive tasks on the same core.

        Ensures deterministic execution order for tasks sharing a core,
        even when no explicit data dependency exists between them.
        Without these edges, the HW scheduler could dispatch same-core
        tasks in any topological order, leading to non-deterministic
        behavior and harder-to-debug timing.

        Algorithm:
          1. Topologically sort all nodes (respects existing dependencies).
          2. Group by (chiplet_id, cluster_id, core_id).
          3. Within each group, add an edge from node[i] to node[i+1]
             if no path already connects them (avoids redundant edges).

        Must be called AFTER entry/exit/conditional/dummy transforms
        (which insert infrastructure nodes on specific cores) and
        BEFORE dep info assignment.

        Returns:
            Number of sequencing edges added.
        """
        from collections import defaultdict

        topo_order = self._bingo_topological_order()

        # Group nodes by their (chiplet, cluster, core) assignment
        core_groups: dict[tuple, list[BingoNode]] = defaultdict(list)
        for node in topo_order:
            key = (node.assigned_chiplet_id, node.assigned_cluster_id, node.assigned_core_id)
            core_groups[key].append(node)

        edges_added = 0
        for (chip, cl, core), nodes in core_groups.items():
            # nodes are already in topological order
            for i in range(len(nodes) - 1):
                prev_node = nodes[i]
                next_node = nodes[i + 1]
                # Skip if an edge (direct or transitive path) already exists
                if not self.has_edge(prev_node, next_node) and not nx.has_path(self, prev_node, next_node):
                    self.add_edge(prev_node, next_node)
                    edges_added += 1

        if edges_added > 0:
            print(f"Core sequencing: added {edges_added} edges across "
                  f"{len(core_groups)} core groups")
        return edges_added

    def bingo_assign_normal_node_dep_check_info(self) -> None:
        """Assign the dep check info for normal and gating nodes."""
        # Iterate over all nodes in the graph
        for cur_node in self.node_list:
            if cur_node.node_type in ("normal", "gating"):
                # Find predecessors
                # And not dummy check
                preds = [
                    pred for pred in self.predecessors(cur_node)
                    if not (pred.node_type == "dummy" and pred.dep_check_enable)
                ]
                # If there are local predecessors, assign dep_check info
                if preds:
                    cur_node.dep_check_enable = True
                    cur_node.dep_check_list = [pred.assigned_core_id for pred in preds]
                    # Sanity check if there are multiple same core_id
                    if len(cur_node.dep_check_list) != len(set(cur_node.dep_check_list)):
                        print(f"Warning: Multiple local predecessors with the same core_id for node {cur_node.node_id}. This is not expected, go back to DFG transformation stage!")
                    print(f"Assigned dep_check_info for node {cur_node.node_id}: "
                          f"dep_check_enable=True, dep_check_list={cur_node.dep_check_list}")
                else:
                    # If no local predecessors, disable dep_check
                    cur_node.dep_check_enable = False
                    cur_node.dep_check_list = []
                    print(f"No local predecessors for node {cur_node.node_id}. "
                          f"dep_check_enable=False")

    def bingo_assign_normal_node_dep_set_info(self) -> None:
        """Assign the dep set info for normal and gating nodes."""
        # Iterate over all nodes in the graph
        for cur_node in self.node_list:
           if cur_node.node_type in ("normal", "gating"):
                # Find succs
                # And not dummy set
                succs = [
                    succ for succ in self.successors(cur_node)
                    if not (succ.node_type == "dummy" and succ.dep_set_enable)
                ]
                if len(succs)>1:
                    print(f"Warning: More than one local successor for node {cur_node.node_id}. This is not expected, go back to DFG transformation stage!")
                elif len(succs)==1:
                    cur_node.dep_set_enable = True
                    cur_node.dep_set_list = [succ.assigned_core_id for succ in succs]
                    cur_node.remote_dep_set_all = False
                    cur_node.dep_set_chiplet_id = succs[0].assigned_chiplet_id
                    cur_node.dep_set_cluster_id = succs[0].assigned_cluster_id
                else:
                    cur_node.dep_set_enable = False
                    cur_node.dep_set_list = []
                    cur_node.remote_dep_set_all = False
                    cur_node.dep_set_cluster_id = 0
                    cur_node.dep_set_chiplet_id = 0

    # ----------------------------------------------------------------
    # Identity-aware dependencies (EnableTaggedDeps): per-edge tags
    # ----------------------------------------------------------------
    def bingo_transform_dfg_allocate_dep_tags(self, tag_width: int = 3) -> None:
        """Assign per-edge identity tags so a consumer drains only ITS producer's
        increment, never a stray that happens to share the same dep-matrix cell.

        Must run LAST -- after the dummy-set / dummy-check passes and the dep-info
        assignment -- when every set/check operation is final.

        Physical cell = ``(consumer_chiplet, consumer_cluster, R, C)`` with
        ``R = consumer core`` and ``C = producer core`` (the bare-core column, so
        cross-cluster / cross-chiplet producers fold onto the same cell -- the tag
        is what keeps them apart). A task descriptor carries exactly ONE
        ``dep_set_tag`` and ONE ``dep_check_tag``, so the tag is a property of the
        NODE, not of the edge: every set->check edge ``(u, v)`` requires
        ``u.dep_set_tag == v.dep_check_tag``.

        Two kinds of set op exist after the dummy passes:

        * **Single-edge** ``set -> check``. The common case (the dummy passes split
          local forks / multi-core consumers into single-edge ops). Per cell, the
          MINIMUM number of tags is a minimum chain-cover of these edges under the
          happens-before partial order (edge a may share b's tag iff a's consumer
          drains before b's producer sets): by Dilworth the minimum #chains == the
          largest antichain == the max number of simultaneously-live edges. Solved
          optimally via bipartite matching.

        * **Broadcast** ``set -> {check_chip_i}`` (``remote_dep_set_all``). One set
          op writes a single tag to one ``(cluster, R, C)`` position replicated on
          every target chiplet, so ALL of its edges -- which land in one cell per
          chiplet -- and all of their consumer checks MUST share ONE reserved tag.
          That tag is reserved (excluded from the local chain-cover) in every cell
          the broadcast touches. Broadcast groups that land in a common cell get
          distinct tags (greedy graph-colouring on the share-a-cell conflict).

        If a cell needs more than ``2**tag_width`` tags, raise (reduce the cell's
        concurrency in placement, or widen DepTagWidth).

        In steps: _dep_tag_cells (the set->check edges per cell), _dep_tag_broadcasts
        (their shape), _dep_tag_reserve_broadcasts, _dep_tag_happens_before (the
        order the chain cover uses) and _dep_tag_cover_cells (the local tags).
        """
        max_tags = 1 << tag_width
        topo = self._bingo_topological_order()
        pos = {n: i for i, n in enumerate(topo)}
        cells, set_edges = self._dep_tag_cells()
        bcast, bcast_landing = self._dep_tag_broadcasts(set_edges)
        reserved = self._dep_tag_reserve_broadcasts(bcast, bcast_landing, max_tags, tag_width)
        hb = self._dep_tag_happens_before(topo)
        self._dep_tag_cover_cells(cells, bcast, reserved, hb, pos, max_tags, tag_width)

    @staticmethod
    def _dep_tag_cell(u, v) -> tuple:
        """The dep-matrix cell of the set->check edge (u, v): (consumer chiplet,
        consumer cluster, R = consumer core, C = producer core)."""
        return (v.assigned_chiplet_id, v.assigned_cluster_id,
                v.assigned_core_id, u.assigned_core_id)

    def _dep_tag_cells(self) -> tuple:
        """The set->check edges per cell and per set node, in edge order."""
        cells: dict = {}                      # (chip, cl, R, C) -> [(set_node, check_node), ...]
        set_edges: dict = {}                  # set_node -> [(set_node, check_node), ...]
        check_edge_count: dict = {}
        for u, v in self.edges():
            if not (u.dep_set_enable and v.dep_check_enable):
                continue
            C, R = u.assigned_core_id, v.assigned_core_id
            if C not in v.dep_check_list or R not in u.dep_set_list:
                continue                      # u sets / v checks, but not THIS pair
            cells.setdefault((v.assigned_chiplet_id, v.assigned_cluster_id, R, C),
                             []).append((u, v))
            set_edges.setdefault(u, []).append((u, v))
            check_edge_count[v] = check_edge_count.get(v, 0) + 1

        # A dep_check op draining >1 producer edge has no HW representation: it owns
        # one dep_check_tag, but the multi-core / same-core dummy_check passes are
        # supposed to split every consumer down to a single producer column. If one
        # survives, the graph is malformed for tagging -- fail loudly.
        multi_check = sorted(v.node_id for v, c in check_edge_count.items() if c > 1)
        if multi_check:
            raise NotImplementedError(
                "dep-tag allocation: a dep_check op drains multiple producer edges "
                f"(needs HW broadcast-check); not supported: {multi_check}")
        return cells, set_edges

    def _dep_tag_broadcasts(self, set_edges: dict) -> tuple:
        """Broadcast groups: a set node driving >1 set->check edge, and the cells
        each lands in. Its single dep_set_tag must cover one (cluster, R, C)
        position replicated across the distinct target chiplets, so verify the
        edges form exactly that shape."""
        cell_of = self._dep_tag_cell
        bcast = {u: el for u, el in set_edges.items() if len(el) > 1}
        for u, el in bcast.items():
            positions = {(v.assigned_cluster_id, v.assigned_core_id, u.assigned_core_id)
                         for (_u, v) in el}
            landing = {cell_of(_u, v) for (_u, v) in el}
            if len(positions) != 1 or len(landing) != len(el):
                raise NotImplementedError(
                    f"dep-tag allocation: multi-target dep_set op {u.node_id} is not "
                    "a uniform per-chiplet broadcast (its edges must share one "
                    "(cluster, R, C) and land on distinct chiplets); a single shared "
                    "tag cannot represent it.")
        bcast_landing = {u: {cell_of(_u, v) for (_u, v) in el} for u, el in bcast.items()}
        return bcast, bcast_landing

    def _dep_tag_reserve_broadcasts(self, bcast: dict, bcast_landing: dict, max_tags: int,
                                    tag_width: int) -> dict:
        """Reserve one tag per broadcast group, in node id order, and write it into
        the set node and its checks. Two groups that land in a common cell must
        differ -> greedy-colour them on the share-a-cell conflict graph."""
        reserved: dict = {}                   # broadcast set_node -> reserved tag
        for u in sorted(bcast, key=lambda n: n.node_id):
            taken = {reserved[w] for w in reserved
                     if bcast_landing[w] & bcast_landing[u]}
            tag = next((t for t in range(max_tags) if t not in taken), None)
            if tag is None:
                raise ValueError(
                    "dep-tag allocation: too many broadcast groups share a cell for "
                    f"tag_width={tag_width}; widen DepTagWidth.")
            reserved[u] = tag
            u.dep_set_tag = tag
            for (_u, v) in bcast[u]:
                v.dep_check_tag = tag
        return reserved

    def _dep_tag_happens_before(self, topo: list):
        """The happens-before graph of the tag reuse: the DFG edges plus same-core
        HOL reachability. At runtime each core dispatches its tasks in topological
        (= push) order, so a same-core node that comes later is effectively
        reachable from an earlier one. Those consecutive same-core edges go into
        this SCRATCH graph only (no real edges, dep info unchanged). This collapses
        same-core (diagonal R==C) cells -- which are serialized by the core queue --
        to a chain, so they need few tags instead of one per edge."""
        hb = nx.DiGraph()
        hb.add_nodes_from(self.nodes())
        hb.add_edges_from(self.edges())
        by_core_hb: dict = {}
        for nd in topo:
            by_core_hb.setdefault((nd.assigned_chiplet_id, nd.assigned_cluster_id,
                                   nd.assigned_core_id), []).append(nd)
        for seq in by_core_hb.values():
            for i in range(len(seq) - 1):
                hb.add_edge(seq[i], seq[i + 1])
        return hb

    @staticmethod
    def _dep_tag_min_chain_cover(hb, edges: list) -> dict:
        """Map each edge index -> chain id (0-based) via min chain-cover."""
        n = len(edges)
        # reach[a] = nodes reachable from edge a's consumer (its drain point)
        reach = [nx.descendants(hb, cv) for (_su, cv) in edges]
        B = nx.Graph()
        for a in range(n):
            B.add_node(("L", a)); B.add_node(("R", a))
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                # a precedes b (may share a tag) iff edge a's drain happens
                # before edge b's set: they meet at one node (a's consumer IS
                # b's producer), or b's producer is reachable from a's consumer
                # in the happens-before (incl. same-core HOL) order.
                if edges[b][0] is edges[a][1] or edges[b][0] in reach[a]:
                    B.add_edge(("L", a), ("R", b))
        match = _deterministic_bipartite_matching(B, n)
        succ, has_pred = {}, set()
        for node, m in match.items():
            if node[0] == "L":
                succ[node[1]] = m[1]; has_pred.add(m[1])
        chain_of, n_chains = {}, 0
        for a in range(n):
            if a in has_pred:
                continue                   # not a chain head
            cur = a
            while True:
                chain_of[cur] = n_chains
                cur = succ.get(cur)
                if cur is None:
                    break
            n_chains += 1
        return chain_of

    def _dep_tag_cover_cells(self, cells: dict, bcast: dict, reserved: dict, hb, pos: dict,
                             max_tags: int, tag_width: int) -> None:
        """The local (single-edge) tags of every cell, in cell order."""
        for key, all_edges in cells.items():
            # Broadcast edges already carry their reserved tag; chain-cover only the
            # local (single-edge) producers, drawing tags from the pool MINUS the
            # reserved tags of any broadcast that also lands in this cell.
            edges = [(u, v) for (u, v) in all_edges if u not in bcast]
            skip = {reserved[u] for (u, _v) in all_edges if u in bcast}
            avail = [t for t in range(max_tags) if t not in skip]
            edges.sort(key=lambda e: (pos[e[0]], pos[e[1]]))
            chain_of = self._dep_tag_min_chain_cover(hb, edges)
            n_chains = len(set(chain_of.values())) if chain_of else 0
            if n_chains > len(avail):
                raise ValueError(
                    f"dep-tag allocation: cell {key} needs {n_chains} local + "
                    f"{len(skip)} reserved > {max_tags} tags (tag_width={tag_width}); "
                    f"reduce this cell's concurrency in placement or widen DepTagWidth.")
            for i, (su, cv) in enumerate(edges):
                su.dep_set_tag = avail[chain_of[i]]
                cv.dep_check_tag = avail[chain_of[i]]

    # ----------------------------------------------------------------
    # DARTS Tier 1: Conditional Execution Compilation
    # ----------------------------------------------------------------
    def _alloc_cerf_group(self, hint: str = "") -> int:
        """Allocate the next CERF group ID. Raises on overflow (>31)."""
        gid = self._next_cerf_group
        self._next_cerf_group += 1
        if gid >= 32:
            raise ValueError(
                f"CERF group overflow: need group {gid} but max is 31 "
                f"(WF4 violated). {hint}")
        return gid

    def bingo_compile_conditional_regions(self) -> dict:
        """Compile conditional edges into CERF group assignments.

        Also validates that all nodes have valid core assignments
        (catches missing ``bingo_auto_assign()`` calls).

        Scans every edge for the ``cond`` attribute set by
        ``bingo_add_edge(..., cond=True)``.  For each gating node (a node
        with at least one outgoing conditional edge):

        1. Collect the set of conditional targets.
        2. Build an undirected subgraph of *unconditional* edges among those
           targets and find connected components — targets connected by
           unconditional edges share one CERF group.
        3. Assign one CERF group per component and annotate the target nodes.
        4. Promote the gating node to ``node_type="gating"`` and record its
           ``cerf_write_groups``.

        Must be called **before** the dummy-node transforms.

        Returns:
            dict mapping each conditionally-gated BingoNode to its CERF
            group id.  Also stored in ``self._node_to_cerf_group``.
        """
        self._check_core_assignments()
        gating_to_targets = self._conditional_targets()
        if not gating_to_targets:
            self._node_to_cerf_group = {}
            return {}
        self._check_no_gated_gating(gating_to_targets)
        inserted_gating_nodes = self._insert_gating_nodes(gating_to_targets)
        self._check_conditional_well_formed(gating_to_targets)
        node_to_group = self._assign_cerf_groups(gating_to_targets)
        self._node_to_cerf_group = node_to_group
        self._fill_gating_kernel_args(inserted_gating_nodes, gating_to_targets)
        return node_to_group

    def _check_core_assignments(self) -> None:
        unassigned = [n for n in self.node_list if n.assigned_core_id < 0]
        if unassigned:
            names = ", ".join(n.node_name for n in unassigned[:5])
            suffix = f" (and {len(unassigned)-5} more)" if len(unassigned) > 5 else ""
            raise ValueError(
                f"{len(unassigned)} node(s) have no core assignment: "
                f"{names}{suffix}. "
                f"Call bingo_auto_assign() before compile, or provide "
                f"explicit (chiplet, cluster, core) in BingoNode()."
            )

    def _conditional_targets(self) -> dict:
        """Step 1: gating node -> the targets of its conditional edges."""
        gating_to_targets: dict[BingoNode, set[BingoNode]] = {}
        for u, v, data in self.edges(data=True):
            if data.get("cond", False):
                gating_to_targets.setdefault(u, set()).add(v)
        return gating_to_targets

    @staticmethod
    def _check_no_gated_gating(gating_to_targets: dict) -> None:
        """A CERF-gated node must not be the source of new cond edges.

        If node X is a conditional target (will be CERF-gated) and also has
        outgoing conditional edges, the compiler would insert a gating node on
        X's (CERF-skippable) cluster. When that cluster is inactive the gating
        node cannot run, deadlocking all downstream targets.
        """
        all_cond_targets: set[BingoNode] = set()
        for targets in gating_to_targets.values():
            all_cond_targets.update(targets)
        for source_node in gating_to_targets:
            if source_node in all_cond_targets:
                parent = next(
                    (g.node_name for g, ts in gating_to_targets.items()
                     if source_node in ts), "?")
                raise ValueError(
                    f"Node '{source_node.node_name}' has outgoing conditional "
                    f"edges but is itself a conditional target (gated by "
                    f"'{parent}'). The auto-inserted gating node would be "
                    f"placed on a CERF-skippable cluster, causing a deadlock "
                    f"when that cluster is inactive. To verify results of "
                    f"CERF-gated computations, use post_execute_code in "
                    f"bingo_compile_dfg() instead.")

    def _insert_gating_nodes(self, gating_to_targets: dict) -> dict:
        """Auto-insert a gating node after each source with a cond_dic; it takes over the
        source's targets in gating_to_targets. Returns source -> (gating node, cond_dic)."""
        inserted_gating_nodes = {}  # source_node → (gating_node, cond_dic)
        for source_node in list(gating_to_targets.keys()):
            # Collect cond_dic from edges (all edges from same source share config)
            cond_dic = {}
            for _, v, data in self.out_edges(source_node, data=True):
                if data.get('cond', False) and data.get('cond_dic'):
                    cond_dic = data['cond_dic']
                    break

            # Skip if no cond_dic — use legacy promote-in-place
            if not cond_dic:
                continue

            # Create gating node on same core as source
            gating_node = BingoNode(
                source_node.assigned_chiplet_id,
                source_node.assigned_cluster_id,
                source_node.assigned_core_id,
                node_name=f"__gating_{source_node.node_name}",
            )

            # Splice: source → gating_node → [conditional targets]
            cond_succs = [v for v in self.successors(source_node)
                          if self[source_node][v].get('cond', False)]
            self.bingo_insert_node_after(source_node, gating_node,
                                         successors_to_move=cond_succs)

            inserted_gating_nodes[source_node] = (gating_node, cond_dic)
            # Transfer target ownership from source to gating_node
            gating_to_targets[gating_node] = gating_to_targets.pop(source_node)
        return inserted_gating_nodes

    def _check_conditional_well_formed(self, gating_to_targets: dict) -> None:
        """WF1 acyclic, WF2 one gating source per target, WF5 gating node precedes its targets."""
        # -- WF1: Acyclicity (only checked when conditional edges exist) ------
        if not nx.is_directed_acyclic_graph(self):
            raise ValueError(
                "Conditional DFG is not a DAG — it contains a cycle. "
                "Well-formedness condition WF1 violated."
            )

        # -- WF2: validate single-gating-source per target --------------------
        target_to_gating: dict[BingoNode, BingoNode] = {}
        for gating_node, targets in gating_to_targets.items():
            for t in targets:
                if t in target_to_gating:
                    raise ValueError(
                        f"Node '{t.node_name}' is conditionally gated by both "
                        f"'{target_to_gating[t].node_name}' and "
                        f"'{gating_node.node_name}'.  Hardware supports only "
                        f"one CERF group per task (WF2 violated)."
                    )
                target_to_gating[t] = gating_node

        # -- WF5: gating precedence (each gating node is ancestor of targets) -
        for gating_node, targets in gating_to_targets.items():
            for t in targets:
                if not nx.has_path(self, gating_node, t):
                    raise ValueError(
                        f"Gating node '{gating_node.node_name}' is not an "
                        f"ancestor of conditional target '{t.node_name}'. "
                        f"Well-formedness condition WF5 violated."
                    )

    def _assign_cerf_groups(self, gating_to_targets: dict) -> dict:
        """Steps 2-4: per gating node, one CERF group per connected component of its targets.

        CERF group reuse: if all gating nodes are totally ordered
        (each is an ancestor of the next), their conditional targets
        execute at different times and can safely share group IDs.
        The clear-before-set protocol in the gating task ensures that
        stale group values from a previous layer are overwritten.
        """
        node_to_group: dict[BingoNode, int] = {}

        gating_ordered = [
            n for n in nx.topological_sort(self) if n in gating_to_targets
        ]
        reuse_groups = len(gating_ordered) > 1 and all(
            nx.has_path(self, gating_ordered[i], gating_ordered[i + 1])
            for i in range(len(gating_ordered) - 1)
        )
        pool_start = self._next_cerf_group

        for gating_node in gating_ordered:
            targets = gating_to_targets[gating_node]
            gating_node.node_type = "gating"

            # Reset group counter to pool start for reuse
            if reuse_groups:
                self._next_cerf_group = pool_start

            # Build undirected graph of unconditional edges among targets
            unc = nx.Graph()
            unc.add_nodes_from(targets)
            for t in targets:
                for _, v, d in self.out_edges(t, data=True):
                    if v in targets and not d.get("cond", False):
                        unc.add_edge(t, v)
                for u, _, d in self.in_edges(t, data=True):
                    if u in targets and not d.get("cond", False):
                        unc.add_edge(u, t)

            # Sort components deterministically by lowest node_id so that
            # expert_i always gets the same CERF group across reused layers.
            components = sorted(
                nx.connected_components(unc),
                key=lambda c: min(n.node_id for n in c),
            )

            # Assign CERF groups. If more components than 32, share groups
            # (multiple experts per CERF group — HW skip at group level,
            # SW guard at expert level within active groups).
            num_components = len(components)
            max_cerf = 32 - self._next_cerf_group
            if max_cerf <= 0:
                max_cerf = 32  # will overflow, _alloc_cerf_group raises

            if num_components <= max_cerf:
                # Normal: 1 CERF group per component (no group sharing)
                hint = ("Sequential gating reuse is active — "
                        "too many experts per layer."
                        if reuse_groups else
                        "Consider reducing experts or making "
                        "gating nodes sequential for reuse.")
                # (allocated one by one as the components are annotated, as before)
                component_gids = (self._alloc_cerf_group(hint) for _ in components)
            else:
                # CERF group sharing: multiple components per group.
                # Distributes components round-robin across available groups.
                n_groups = min(max_cerf, 32)
                allocated_gids = [self._alloc_cerf_group(
                    f"Sharing mode: {num_components} components across {n_groups} groups"
                ) for _ in range(n_groups)]
                component_gids = (allocated_gids[i % n_groups] for i in range(num_components))
            # Assign cond_node_index to each target for SW guard
            group_ids = []
            for expert_idx, (component, gid) in enumerate(zip(components, component_gids)):
                for node in component:
                    node.cond_exec_en = True
                    node.cond_exec_group_id = gid
                    node.cond_exec_invert = False
                    node._cond_node_index = expert_idx
                    node_to_group[node] = gid
                if gid not in group_ids:
                    group_ids.append(gid)
            if num_components > max_cerf:
                print(f"CERF group sharing: {num_components} components "
                      f"mapped to {n_groups} groups "
                      f"({num_components/n_groups:.1f} components/group)")

            gating_node.cerf_write_groups = sorted(set(
                gating_node.cerf_write_groups + group_ids
            ))
            # Set gating node reference on all guarded expert nodes (for SW guard wiring)
            for target in targets:
                target._gating_node = gating_node
        return node_to_group

    def _fill_gating_kernel_args(self, inserted_gating_nodes: dict, gating_to_targets: dict) -> None:
        """Kernel and arguments of each inserted gating node, by its cond_dic mode.

        All modes use the unified __host_bingo_kernel_cerf_gating kernel.
        """
        for source_node, (gating_node, cond_dic) in inserted_gating_nodes.items():
            cerf_controlled_mask = sum(1 << g for g in gating_node.cerf_write_groups)
            mode_str = cond_dic.get('mode', 'static')

            gating_node.kernel_name = "__host_bingo_kernel_cerf_gating"

            if mode_str == 'top_k':
                # Count total conditional targets for per-expert activation array
                num_experts = len(gating_to_targets[gating_node])
                cerf_gids_alloc = BingoMemAlloc(
                    f"__cerf_gids_{source_node.node_name}",
                    num_experts, "L3",
                    chip_id=source_node.assigned_chiplet_id, cluster_id=0)
                # Per-expert activation array (uint8_t[num_experts]):
                # Gating kernel writes 1 for selected experts, 0 for others.
                # Expert kernels read their slot via SW guard.
                expert_activation_alloc = BingoMemAlloc(
                    f"__cond_act_{source_node.node_name}",
                    num_experts, "L3",
                    chip_id=source_node.assigned_chiplet_id, cluster_id=0)
                gating_node.kernel_args = HostBingoKernelCerfGatingArgs(
                    mode=BINGO_GATING_MODE_TOP_K,
                    cerf_controlled_mask=cerf_controlled_mask,
                    top_k_or_threshold=cond_dic['k'],
                    cerf_group_ids_addr=cerf_gids_alloc,
                    cond_activation_addr=expert_activation_alloc,
                )
                gating_node._pred_source_node = source_node

            elif mode_str == 'threshold':
                gating_node.kernel_args = HostBingoKernelCerfGatingArgs(
                    mode=BINGO_GATING_MODE_THRESHOLD,
                    cerf_controlled_mask=cerf_controlled_mask,
                    top_k_or_threshold=cond_dic['threshold'],
                )
                gating_node._pred_source_node = source_node

            elif mode_str == 'static':
                write_mask = cond_dic.get('write_mask', cerf_controlled_mask)
                gating_node.kernel_args = HostBingoKernelCerfGatingArgs(
                    mode=BINGO_GATING_MODE_STATIC,
                    cerf_controlled_mask=cerf_controlled_mask,
                    top_k_or_threshold=write_mask,
                )

            elif mode_str == 'custom':
                gating_node.kernel_name = cond_dic['kernel_name']
                args_cls = cond_dic.get('kernel_args_cls')
                args_kwargs = cond_dic.get('kernel_args_kwargs', {})
                if args_cls:
                    gating_node.kernel_args = args_cls(
                        cerf_controlled_mask=cerf_controlled_mask, **args_kwargs)

            else:
                raise ValueError(f"Unknown gating mode: '{mode_str}'")

            # Store expert→CERF group mapping for cerf_group_ids initialization
            self._gating_cerf_mappings[gating_node] = {
                i: gid for i, gid in enumerate(sorted(gating_node.cerf_write_groups))
            }

    def bingo_define_conditional_region(
        self,
        gating_node: BingoNode,
        guarded_nodes: list,
        group_per_node: bool = False,
        invert: bool = False,
    ) -> list[int]:
        """Define a conditional execution region controlled by a gating task.

        The gating_node is marked as type 'gating' (task_type=2 in RTL).
        When it completes on a core, the hardware writes the assigned CERF
        groups, causing guarded_nodes to either execute or be skipped.

        Args:
            gating_node:    The node whose completion activates the CERF groups.
            guarded_nodes:  Nodes whose execution depends on the CERF state.
            group_per_node: If True, each guarded node gets its own CERF group
                            (MoE: each expert independently gated).
                            If False, all guarded nodes share one CERF group
                            (early exit: entire stage gated together).
            invert:         If True, guarded nodes execute when group is INACTIVE.

        Returns:
            List of assigned CERF group IDs. Length equals len(guarded_nodes)
            when group_per_node=True, or [single_id] when False.
        """
        gating_node.node_type = "gating"

        if group_per_node:
            group_ids = []
            for node in guarded_nodes:
                gid = self._alloc_cerf_group()
                node.cond_exec_en = True
                node.cond_exec_group_id = gid
                node.cond_exec_invert = invert
                group_ids.append(gid)
        else:
            gid = self._alloc_cerf_group()
            for node in guarded_nodes:
                node.cond_exec_en = True
                node.cond_exec_group_id = gid
                node.cond_exec_invert = invert
            group_ids = [gid]

        gating_node.cerf_write_groups = sorted(set(
            gating_node.cerf_write_groups + group_ids
        ))
        return group_ids

    # ----------------------------------------------------------------
    # Node Packing / Unpacking
    # ----------------------------------------------------------------
    def _descriptor_fields(self) -> tuple:
        """The fields of a task descriptor from bit 0 up, as (name, width): the layout
        of bingo_hw_manager_task_desc_full_t (bingo_hw_manager_top). The A7 class bits
        follow them (_wd_class_shift). bingo_pack_node and bingo_unpack_node both
        walk this table."""
        cluster_id_width = _idx_width(self.num_clusters_per_chiplet)
        core_id_width = _idx_width(self.num_cores_per_cluster)
        num_cores = self.num_cores_per_cluster
        return (
            # conditional execution (CERF)
            ("cond_exec_invert", 1),
            ("cond_exec_group_id", 5),
            ("cond_exec_en", 1),
            # 00 normal, 01 dummy, 10 gating, 11 normal with the replay forbidden
            ("task_type", 2),
            ("task_id", DESC_TASK_ID_WIDTH),
            ("assigned_chiplet_id", DESC_CHIP_ID_WIDTH),
            ("assigned_cluster_id", cluster_id_width),
            ("assigned_core_id", core_id_width),
            # dep_check_info; the tag is always there to match the RTL struct (0 when
            # identity-aware deps are off)
            ("dep_check_en", 1),
            ("dep_check_code", num_cores),
            ("dep_check_tag", self.dep_tag_width),
            # dep_set_info
            ("dep_set_en", 1),
            ("dep_set_all", 1),
            ("dep_set_chiplet_id", DESC_CHIP_ID_WIDTH),
            ("dep_set_cluster_id", cluster_id_width),
            ("dep_set_code", num_cores),
            ("dep_set_tag", self.dep_tag_width),
            # a device exit routed away from its assigned slot retires in hardware
            ("is_exit", 1),
        )

    def _wd_class_shift(self) -> int:
        return sum(width for _, width in self._descriptor_fields())

    def _wd_classes(self, extra_node=None, *, diagnostics=None) -> dict:
        """Number distinct kernels separately for each chiplet and core type.
        Task-time mode: program-wide cost buckets (_task_time_classes)."""
        if self.task_time and self._task_time_platform is not None:
            return self._task_time_classes(extra_node, diagnostics=diagnostics)
        nodes = list(self.node_list)
        if extra_node is not None and extra_node not in nodes:
            nodes.append(extra_node)
        groups, result = {}, {}
        available = 64 - self._wd_class_shift() >= 3

        for node in sorted(nodes, key=lambda n: n.node_id):
            if node.wd_class is not None and (type(node.wd_class) is not int or not 0 <= node.wd_class <= 7):
                raise ValueError("wd_class must be in 0..7")
            slot = (node.assigned_cluster_id, node.assigned_core_id)
            if not available:
                result[node] = 0
            elif node.wd_class is not None:
                result[node] = node.wd_class
            elif node.node_type == "dummy" or not node.kernel_name:
                result[node] = 0
            elif slot not in self._wd_type_ids:
                result[node] = 0
            else:
                group = (node.assigned_chiplet_id, self._wd_type_ids[slot])
                kernels = groups.setdefault(group, {})
                if node.kernel_name not in kernels:
                    kernels[node.kernel_name] = len(kernels) + 1
                value = kernels[node.kernel_name]
                result[node] = value if value <= 7 else 0
        if diagnostics is not None:
            for group, kernels in groups.items():
                overflow = list(kernels)[7:]
                if overflow:
                    diagnostics.append(
                        f"A7: chiplet/type {group} has more than 7 kernels; "
                        f"class 0 for {', '.join(overflow)}")
        return result

    def _task_time_estimates(self) -> dict:
        """Estimate of every device task (bingo_cost.estimate, bingo_cost.interval), in
        watchdog ticks: node -> dict(cold, e_tot, e_int, own, wait, source, key). A task is
        cold while no unconditional task of its kernel ran before it on its core in the
        descriptor order (each core runs its tasks in that order): the first task
        of a kernel, and every conditional one up to the first unconditional one.
        Every task may wait on the port of a shared memory (its code in
        bingo_cost.CODE_LEVEL, a copy's operands, bingo_cost.shared_levels) for the
        copies of the other clusters of its chiplet that use that memory and are not
        ordered with it in the graph: wait = the sum of their own estimates, added to
        E_tot and E_int; no estimate when one of those copies has none."""
        seen, out = set(), {}
        for node in self._bingo_topological_order():
            if not node.kernel_name or node.node_type == "dummy":
                continue
            slot = (node.assigned_chiplet_id, node.assigned_cluster_id, node.assigned_core_id)
            if self._wd_type_ids.get(slot[1:], 0) == 0:
                continue
            cold = (slot, node.kernel_name) not in seen
            if not node.cond_exec_en:
                seen.add((slot, node.kernel_name))
            family, key, work, ints = bingo_cost.node_key(node)
            e_tot, source = bingo_cost.estimate(node.kernel_name, family, key, work, cold,
                                                self._task_time_platform)
            e_int = bingo_cost.interval(node.kernel_name, key, e_tot, cold, self._task_time_platform, ints)
            out[node] = dict(cold=cold, e_tot=e_tot, e_int=e_int, own=e_tot, wait=0, source=source, key=key,
                             levels=bingo_cost.shared_levels(node.kernel_name, key))
        copies = [node for node, est in out.items() if est["levels"]]
        ordered = {other: nx.descendants(self, other) | nx.ancestors(self, other) for other in copies}
        for node, est in out.items():
            if est["own"] is None:
                continue
            levels, waits = est["levels"] | {bingo_cost.CODE_LEVEL}, []
            for other in copies:
                if (other.assigned_chiplet_id == node.assigned_chiplet_id and
                        other.assigned_cluster_id != node.assigned_cluster_id and
                        levels & out[other]["levels"] and node not in ordered[other]):
                    waits.append(out[other]["own"])
            if None in waits:
                est.update(e_tot=None, e_int=None, source="no estimate of a copy it may wait for on a shared port")
            elif waits:
                est["wait"] = sum(waits)
                est["e_tot"] += est["wait"]
                est["e_int"] += est["wait"]
                est["source"] += f" + shared port {est['wait']}"
        return out

    def _task_time_classes(self, extra_node=None, *, diagnostics=None) -> dict:
        """Task-time mode: classes are cost buckets, one numbering per core type for the
        whole program (a replayed, remapped or imported task finds its bucket under
        the same class on every chiplet). The tasks of a type with an estimate are
        sorted by E_tot and cut into at most 7 - u buckets that make the largest
        ratio bucket maximum / bucket minimum smallest (bingo_cost.buckets); the u
        kernels with a task without estimate keep a class of their own first (no
        table entry: they learn as before). The table entry of a bucket is its
        largest E_tot and the largest S that still covers every task's E_int
        (self._task_time_table: (type, class) -> (E_tot, S))."""
        nodes = list(self.node_list)
        if extra_node is not None and extra_node not in nodes:
            nodes.append(extra_node)
        available = 64 - self._wd_class_shift() >= 3
        estimates = self._task_time_estimates()
        result, per_type = {}, {}
        for node in sorted(nodes, key=lambda n: n.node_id):
            if node.wd_class is not None and (type(node.wd_class) is not int or not 0 <= node.wd_class <= 7):
                raise ValueError("wd_class must be in 0..7")
            slot = (node.assigned_cluster_id, node.assigned_core_id)
            if not available:
                result[node] = 0
            elif node.wd_class is not None:
                result[node] = node.wd_class
            elif node.node_type == "dummy" or not node.kernel_name or slot not in self._wd_type_ids:
                result[node] = 0
            else:
                per_type.setdefault(self._wd_type_ids[slot], []).append(node)
        table = {}
        for type_id, members in sorted(per_type.items()):
            unknown = []
            for node in members:
                est = estimates.get(node)
                if (est is None or est["e_tot"] is None) and node.kernel_name not in unknown:
                    unknown.append(node.kernel_name)
            known = [n for n in members if estimates.get(n) and estimates[n]["e_tot"] is not None]
            if len(unknown) >= bingo_cost.CLASSES and known:
                unknown_classes = {k: i + 1 for i, k in enumerate(unknown[:bingo_cost.CLASSES - 1])}
            else:
                unknown_classes = {k: i + 1 for i, k in enumerate(unknown[:bingo_cost.CLASSES])}
            groups = bingo_cost.buckets([estimates[n]["e_tot"] for n in known],
                                        bingo_cost.CLASSES - len(unknown_classes))
            first = len(unknown_classes) + 1
            for node in members:
                est = estimates.get(node)
                if est is None or est["e_tot"] is None:
                    result[node] = unknown_classes.get(node.kernel_name, 0)
                else:
                    result[node] = first + bingo_cost.bucket_index(groups, est["e_tot"]) - 1
            for index, group in enumerate(groups):
                k = first + index
                inside = [estimates[n] for n in known if result[n] == k]
                code = bingo_cost.encode(group[-1])
                if code == 0:
                    continue
                shift = bingo_cost.bucket_shift(code, [e["e_int"] for e in inside])
                table[(type_id, k)] = (group[-1], shift)
                if diagnostics is not None and group[-1] > 2 * group[0]:
                    diagnostics.append(f"task time: core type {type_id} class {k} spans {group[0]} .. "
                                       f"{group[-1]} ticks (more than 2x)")
            if diagnostics is not None:
                skipped = unknown[len(unknown_classes):]
                if skipped:
                    diagnostics.append(f"task time: core type {type_id} has more than "
                                       f"{len(unknown_classes)} kernels without estimate; class 0 for "
                                       f"{', '.join(skipped)}")
        self._task_time_table = table
        return result

    def _task_time_type_bounds(self, estimates: dict) -> dict:
        """Core type -> (E, reason): the longest estimated interval of the type's tasks
        on every chiplet (a replay or an import runs on any core of the type), or None
        with the reason when one of them has no estimate."""
        out = {}
        for node, est in estimates.items():
            type_id = self._wd_type_ids.get((node.assigned_cluster_id, node.assigned_core_id), 0)
            value, reason = out.get(type_id, (0, None))
            if reason is not None:
                continue
            if est["e_int"] is None:
                out[type_id] = (None, f"{node.node_name}: {est['source']}")
            else:
                out[type_id] = (max(value, est["e_int"]), None)
        return out

    def bingo_pack_node(self, node: BingoNode, *, wd_adapt: bool = False) -> int:
        """Pack the normal node into a 64-bit integer (_descriptor_fields)."""
        num_clusters = self.num_clusters_per_chiplet
        num_cores = self.num_cores_per_cluster
        cluster_id_width = _idx_width(num_clusters)

        # Every value must fit its field: a larger one spills into the next field
        # of the descriptor, and the hardware does not check them. A dummy either
        # checks or sets: the hardware drops one that does both after its check
        # (its set is lost) and runs one that does neither on a core.
        def check(what, value, limit):
            if not 0 <= value < limit:
                raise ValueError(f"Node {node.node_id}: {what} {value} out of range 0 .. {limit - 1}")
        check("task id", node.node_id, 1 << DESC_TASK_ID_WIDTH)
        check("chiplet id", node.assigned_chiplet_id, 1 << DESC_CHIP_ID_WIDTH)
        check("cluster id", node.assigned_cluster_id, num_clusters)
        check("core id", node.assigned_core_id, num_cores)
        check("dep set chiplet id", node.dep_set_chiplet_id, 1 << DESC_CHIP_ID_WIDTH)
        check("dep set cluster id", node.dep_set_cluster_id,
              num_clusters if node.dep_set_enable else 1 << cluster_id_width)
        for core_id in node.dep_check_list:
            check("dep check core", core_id, num_cores)
        for core_id in node.dep_set_list:
            check("dep set core", core_id, num_cores)
        check("dep check tag", node.dep_check_tag or 0, 1 << self.dep_tag_width)
        check("dep set tag", node.dep_set_tag or 0, 1 << self.dep_tag_width)
        check("CERF group", node.cond_exec_group_id, 32)
        if node.node_type == "dummy" and bool(node.dep_check_enable) == bool(node.dep_set_enable):
            raise ValueError(f"Node {node.node_id}: a dummy must either check or set its dependencies "
                             f"(check {node.dep_check_enable}, set {node.dep_set_enable})")

        def core_mask(core_ids):
            mask = 0
            for core_id in core_ids:
                mask |= 1 << core_id
            return mask

        task_type_map = {"normal": 3 if self._node_no_replay(node) else 0, "dummy": 1, "gating": 2}
        values = {
            "cond_exec_invert": int(node.cond_exec_invert),
            "cond_exec_group_id": node.cond_exec_group_id,
            "cond_exec_en": int(node.cond_exec_en),
            "task_type": task_type_map.get(node.node_type, 0),
            "task_id": node.node_id,
            "assigned_chiplet_id": node.assigned_chiplet_id,
            "assigned_cluster_id": node.assigned_cluster_id,
            "assigned_core_id": node.assigned_core_id,
            "dep_check_en": 1 if node.dep_check_enable else 0,
            "dep_check_code": core_mask(node.dep_check_list),
            "dep_check_tag": node.dep_check_tag or 0,
            "dep_set_en": 1 if node.dep_set_enable else 0,
            "dep_set_all": 1 if node.remote_dep_set_all else 0,
            "dep_set_chiplet_id": node.dep_set_chiplet_id,
            "dep_set_cluster_id": node.dep_set_cluster_id,
            "dep_set_code": core_mask(node.dep_set_list),
            "dep_set_tag": node.dep_set_tag or 0,
            "is_exit": int(node.kernel_name == "__snax_bingo_kernel_exit"),
        }
        packed_val = 0
        current_shift = 0
        for name, width in self._descriptor_fields():
            packed_val |= values[name] << current_shift
            current_shift += width

        if current_shift > 64:
            raise ValueError(f"Packed task descriptor exceeds 64 bits: {current_shift} bits used.")
        if wd_adapt:
            packed_val |= self._wd_classes(node)[node] << current_shift

        return packed_val
    def bingo_unpack_node(self, packed_val: int) -> dict:
        """Unpack the 64-bit integer into node fields (_descriptor_fields)."""
        fields = {}
        current_shift = 0
        for name, width in self._descriptor_fields():
            fields[name] = (packed_val >> current_shift) & ((1 << width) - 1)
            current_shift += width
            if name == "task_type":
                fields['node_type'] = {0: "normal", 1: "dummy", 2: "gating", 3: "normal"}[fields['task_type']]
                fields['non_idempotent'] = fields['task_type'] == 3
        fields['wd_class'] = ((packed_val >> current_shift) & 7) if 64 - current_shift >= 3 else 0

        return fields
    def bingo_visualize_dfg(self, filename: str = "dfg_visualization", figsize: tuple = (20, 16)) -> None:
        """Visualize the DFG with different shapes for task types and colors for chiplets."""
        try:
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
        except ImportError:
            print("matplotlib not found. Installing...")
            install_package("matplotlib")
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D

        # Define shapes for different task types
        task_type_shapes = {
            "normal": "o",  # Circle
            "dummy_set": "s",   # Square
            "dummy_check": "v",  # Downward Triangle
        }

        # Define a color map for chiplets
        chiplet_colors = [
            "lightcoral", "lightblue", "lightgreen", "moccasin", "plum", "lightgray", "wheat", "lavender", "lightcyan", "mistyrose"
        ]

        # Custom Layout Calculation
        # X axis: Topological depth
        # Y axis: Hardware resource location (Chiplet > Cluster > Core)
        pos = {}
        try:
            generations = list(nx.topological_generations(self))
        except Exception as e:
            # Fallback for cycles (should not happen in DAG) or other errors
            print(f"Warning: Topological sort failed ({e}), treating all nodes as gen 0")
            generations = [list(self.nodes)]
        
        node_gen_map = {}
        for g_idx, gen in enumerate(generations):
            for node in gen:
                node_gen_map[node] = g_idx
        
        # Parameters for spacing (Compact)
        CORE_H = 1.0
        CLUSTER_PAD = 0.5
        CHIPLET_PAD = 1.5
        
        # To handle multiple nodes at same (gen, core), we shift them in X slightly
        # Key: (gen, chip, cluster, core) -> count
        overlap_tracker = {}

        num_clusters = self.num_clusters_per_chiplet
        num_cores = self.num_cores_per_cluster # includes host core if is_host_as_acc
        
        # Height of one cluster block
        cluster_block_h = (num_cores * CORE_H) + CLUSTER_PAD
        # Height of one chiplet block
        chiplet_block_h = (num_clusters * cluster_block_h) + CHIPLET_PAD
        
        # Mapping from chiplet_id to its index (0, 1, 2...) for compact layout
        sorted_chiplets = sorted(self.chiplet_ids)
        chiplet_idx_map = {cid: idx for idx, cid in enumerate(sorted_chiplets)}

        for node in self.nodes:
            gen = node_gen_map.get(node, 0)
            cid = node.assigned_chiplet_id
            c_idx = chiplet_idx_map.get(cid, 0) # Use the index, not the ID
            
            clid = node.assigned_cluster_id
            coreid = node.assigned_core_id
            
            # Base Y (Top is 0, moving down is negative)
            # Use c_idx for positioning instead of cid
            y = 0
            y -= c_idx * chiplet_block_h
            y -= clid * cluster_block_h
            y -= coreid * CORE_H
            
            # Check overlap
            key = (gen, cid, clid, coreid)
            if key not in overlap_tracker:
                overlap_tracker[key] = 0
            overlap_count = overlap_tracker[key]
            overlap_tracker[key] += 1
            
            # Shift X for overlaps
            # Shift by fraction of generation width
            x = gen + (overlap_count * 0.4)
            
            pos[node] = (x, y)

        # Separate nodes by task type and chiplet
        node_shapes = {shape: [] for shape in task_type_shapes.values()}
        node_colors = {}

        for node in self.nodes:
            task_type = node.node_type  # Get the task type as a string
            if task_type == "dummy":
                if node.dep_set_enable:
                    task_type = "dummy_set"
                elif node.dep_check_enable:
                    task_type = "dummy_check"
            assigned_chiplet = node.assigned_chiplet_id

            # Get the shape for the task type
            shape = task_type_shapes.get(task_type, "o")  # Default to circle if task_type is unknown
            node_shapes[shape].append(node)

            # Get the color for the chiplet
            color = chiplet_colors[assigned_chiplet % len(chiplet_colors)]
            node_colors[node] = color

        # Create figure
        fig, ax_graph = plt.subplots(figsize=figsize)
        
        # Calculate bounds
        all_x = [p[0] for p in pos.values()]
        min_x = min(all_x) if all_x else 0
        max_x = max(all_x) if all_x else 1

        # Draw Region Lines and Labels
        for cid in sorted_chiplets:
            c_idx = chiplet_idx_map[cid]
            # Start Y of this chiplet block, using c_idx
            chiplet_start_y = -(c_idx * chiplet_block_h)
            
            # Label for Chiplet (Column 1)
            # Position it roughly in the middle of the chiplet block vertically
            chiplet_mid_y = chiplet_start_y - ((num_clusters * cluster_block_h)/2)
            ax_graph.text(min_x - 2.5, chiplet_mid_y, 
                          f"Chip 0x{cid:02x}", fontsize=10, fontweight='bold', 
                          va='center', ha='center', color='black')
             
            # Draw Cluster separators and labels
            for clid in range(self.num_clusters_per_chiplet):
                cluster_start_y = chiplet_start_y - (clid * cluster_block_h)
                cluster_end_y = cluster_start_y - (num_cores * CORE_H)
                
                # Label for Cluster (Column 2)
                cluster_mid_y = cluster_start_y - ((num_cores * CORE_H)/2)
                ax_graph.text(min_x - 1.5, cluster_mid_y, 
                              f"Cluster {clid}", fontsize=8, 
                              va='center', ha='center', color='black')
                
                # Label for Cores (Column 3)
                for coreid in range(num_cores):
                    core_y = cluster_start_y - (coreid * CORE_H)
                    ax_graph.text(min_x - 0.8, core_y, 
                                  f"Core {coreid}", fontsize=6, 
                                  va='center', ha='center', color='black')
                    
                    # Draw Core Separator (Horizontal)
                    # Don't draw after the last core, as that is the Cluster separator
                    if coreid < num_cores - 1:
                        core_sep_y = core_y - (CORE_H / 2.0)
                        ax_graph.hlines(y=core_sep_y, xmin=min_x-1.0, xmax=max_x+0.5, 
                                        colors='gray', linestyles='dotted', alpha=0.8, linewidth=1.0)

                # Separator line Y (middle of padding)
                separator_y = cluster_end_y - (CLUSTER_PAD / 2)

                if clid < self.num_clusters_per_chiplet - 1:
                    # Inner cluster separator: dotted
                    ax_graph.hlines(y=separator_y, xmin=min_x-0.5, xmax=max_x+0.5, 
                                    colors='gray', linestyles='dotted', alpha=0.5)
            
            # Separator at bottom of chiplet: dashed
            chiplet_bottom_line_y = -(c_idx * chiplet_block_h) - (self.num_clusters_per_chiplet * cluster_block_h) - (CHIPLET_PAD/2.0)
            ax_graph.hlines(y=chiplet_bottom_line_y, xmin=min_x-3.0, xmax=max_x+1.0, 
                            colors='black', linestyles='dashed', alpha=0.6, linewidth=1.5)

        # Draw nodes with different shapes
        for shape, nodes in node_shapes.items():
            nx.draw_networkx_nodes(
                self, pos, nodelist=nodes,
                node_shape=shape,
                node_color=[node_colors[node] for node in nodes],
                node_size=300, # Smaller size
                ax=ax_graph
            )

        # Draw edges
        nx.draw_networkx_edges(self, pos, ax=ax_graph, alpha=0.6, arrows=True)

        # Draw labels
        labels = {}
        for node in self.nodes:
            # Simplified label: just the ID
            label_string = f"{node.node_id}"
            labels[node] = label_string
        nx.draw_networkx_labels(self, pos, labels=labels, font_size=6, ax=ax_graph)

        # Create a legend for task types
        legend_elements = [
            Line2D([0], [0], marker=shape, color="w", label=task_type, markerfacecolor="black", markersize=10)
            for task_type, shape in task_type_shapes.items()
        ]
        
        # Create a legend for chiplets
        chiplet_legend_elements = [
            Line2D([0], [0], marker="o", color="w", label=f"Chiplet {cid:02x}", markerfacecolor=chiplet_colors[cid % len(chiplet_colors)], markersize=10)
            for cid in sorted(self.chiplet_ids)
        ]
        
        # Combine legends
        all_legends = legend_elements + chiplet_legend_elements
        
        ax_graph.legend(handles=all_legends, loc="best")

        # Save the visualization to a file
        plt.tight_layout()
        plt.savefig(f"{filename}.png")

    def bingo_export_dfg_to_csv(self, filename: str = "dfg_table") -> None:
        """Export the DFG node details to a CSV file."""
        import csv
        
        col_labels = ["ID", "Chiplet", "Cluster", "Core", "Type", "Kernel"]
        table_data = []
        sorted_nodes = sorted(self.nodes, key=lambda n: n.node_id)
        for node in sorted_nodes:
            t_type = node.node_type
            if t_type == "dummy":
                if node.dep_set_enable:
                    t_type = "dummy_set"
                elif node.dep_check_enable:
                    t_type = "dummy_check"
            
            row = [
                f"{node.node_id}",
                f"{node.assigned_chiplet_id:02x}",
                f"{node.assigned_cluster_id}",
                f"{node.assigned_core_id}",
                t_type,
                node.kernel_name
            ]
            table_data.append(row)

        with open(f"{filename}.csv", 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(col_labels)
            writer.writerows(table_data)

    def bingo_emit_task_kernel_name_list(self) -> str:
        """Emit the list of task kernel names."""
        # Generate the kernel name list
        # Can be directly used in C code to get the function name from task id
        kernel_name_list = ""
        normal_node = [node for node in self.node_list if node.node_type == "normal"]
        num_normal_nodes = len(normal_node)
        # Sort the normal nodes by node id
        normal_node.sort(key=lambda x: x.node_id)
        kernel_name_list += f"char kernel_name_list[{num_normal_nodes}][64] = {{\n"
        for node in normal_node:
            kernel_name_list += f'    "{node.kernel_name}", // Node ID {node.node_id}\n'
        kernel_name_list += "};\n"
        return kernel_name_list



    def bingo_emit_task_desc_list(self, target_chiplet_id: int = None) -> str:
        """Emit the task description list in the DFG."""
        task_description_list = ""
        
        # Use topological sort, but ensure Dummy Set nodes 
        # appear immediately after their source node.
        # 1. Get topological sort
        topo_nodes = self._bingo_topological_order()
        all_nodes = topo_nodes
        # # 2. Apply grouping logic
        # all_nodes = []
        # visited = set()
        
        # for node in topo_nodes:
        #     if node in visited:
        #         continue
                
        #     all_nodes.append(node)
        #     visited.add(node)
            
        #     # Find successors that are dummy set nodes
        #     # These nodes must follow the current node immediately in the descriptor list
        #     successors = list(self.successors(node))
        #     dummy_set_succs = [
        #         s for s in successors 
        #         if s.node_type == "dummy" and s.dep_set_enable
        #     ]
            
        #     # Sort by ID for determinism
        #     dummy_set_succs.sort(key=lambda x: x.node_id)
            
        #     for dummy in dummy_set_succs:
        #         if dummy not in visited:
        #             all_nodes.append(dummy)
        #             visited.add(dummy)
        
        chiplets_to_process = [target_chiplet_id] if target_chiplet_id is not None else self.chiplet_ids

        for chiplet_id in chiplets_to_process:
            local_nodes = [node for node in all_nodes if node.assigned_chiplet_id == chiplet_id]
            num_local_nodes = len(local_nodes)
            
            # Emit num_tasks at the beginning
            task_description_list += f"uint32_t bingo_hw_scheduler_num_task_desc_chip_{chiplet_id:02x} = {num_local_nodes};\n"

            if num_local_nodes == 0:
                 # Even if size is 0, we allocate 1 element to avoid issues with size 0 allocation if allocator doesn't support it, or just use 0.
                 # Using 1 for safety, similar to original array [1]
                 task_description_list += f"uint64_t* bingo_hw_scheduler_task_desc_list_chip_{chiplet_id:02x} = (uint64_t*)bingo_l3_alloc(0x{chiplet_id:02x}, 1 * sizeof(uint64_t));\n"
                 task_description_list += f"bingo_hw_scheduler_task_desc_list_chip_{chiplet_id:02x}[0] = 0;\n"
            else:
                task_description_list += f"uint64_t* bingo_hw_scheduler_task_desc_list_chip_{chiplet_id:02x} = (uint64_t*)bingo_l3_alloc(0x{chiplet_id:02x}, bingo_hw_scheduler_num_task_desc_chip_{chiplet_id:02x} * sizeof(uint64_t));\n"
                classes = self._wd_classes()
                for idx, node in enumerate(local_nodes):
                    packed_val = self.bingo_pack_node(node)
                    fields = self.bingo_unpack_node(packed_val)
                    
                    # Create a detailed comment
                    comment = f"// Node ID {node.node_id}\n"
                    comment += f"    // Fields: Type={fields['task_type']}, TaskID={fields['task_id']}\n"
                    comment += f"    //         Assigned: Chiplet={fields['assigned_chiplet_id']:02x}, Cluster={fields['assigned_cluster_id']}, Core={fields['assigned_core_id']}\n"
                    comment += f"    //         DepCheck: En={fields['dep_check_en']}, Code=0b{fields['dep_check_code']:0{self.num_cores_per_cluster}b}\n"
                    comment += f"    //         DepSet:   En={fields['dep_set_en']}, All={fields['dep_set_all']}, Chiplet={fields['dep_set_chiplet_id']:02x}, Cluster={fields['dep_set_cluster_id']}, Code=0b{fields['dep_set_code']:0{self.num_cores_per_cluster}b}"
                    
                    task_description_list += f"bingo_hw_scheduler_task_desc_list_chip_{chiplet_id:02x}[{idx}] = 0x{packed_val:016X}ULL | BINGO_WD_CLASS_BITS({classes[node]}); {comment}\n"
            
        return task_description_list
    
    def bingo_emit_task_id_mapping_lists(self, target_chiplet_id: int = None) -> str:
        """Emit the mapping lists from global task id to dev/host task id."""
        all_nodes = self._device_table_nodes()
        num_nodes = len(all_nodes)
        
        mapping_str = ""
        chiplets_to_process = [target_chiplet_id] if target_chiplet_id is not None else self.chiplet_ids
        
        # 1. Emit global_task_id_to_dev_task_id for each chiplet
        # Also need to emit num_dev_tasks for each chiplet
        for chiplet_id in chiplets_to_process:
            mapping_str += f"int32_t* global_task_id_to_dev_task_id_chip_{chiplet_id:02x} = (int32_t*)bingo_l3_alloc(0x{chiplet_id:02x}, {num_nodes} * sizeof(int32_t));\n"
            dev_task_counter = 0
            
            for idx, node in enumerate(all_nodes):
                kernel_name = node.kernel_name
                # Check if the node is assigned to the current chiplet
                val = "-1"
                comment = ""
                if node.assigned_chiplet_id == chiplet_id:
                    if kernel_name and kernel_name.startswith("__snax"):
                         # It is a device task
                        val = str(dev_task_counter)
                        comment = f" -> Dev Task {dev_task_counter} ({node.node_name})"
                        dev_task_counter += 1
                    else:
                        comment = f" ({node.node_name})"
                
                mapping_str += f"global_task_id_to_dev_task_id_chip_{chiplet_id:02x}[{idx}] = {val}; // Node ID {node.node_id}{comment}\n"
            
            mapping_str += f"uint32_t num_dev_tasks_chip_{chiplet_id:02x} = {dev_task_counter};\n"
            
        # 2. Emit global_task_id_to_host_task_id
        for chiplet_id in chiplets_to_process:
            mapping_str += f"int32_t* global_task_id_to_host_task_id_chip_{chiplet_id:02x} = (int32_t*)bingo_l3_alloc(0x{chiplet_id:02x}, {num_nodes} * sizeof(int32_t));\n"
            host_task_counter = 0
            for idx, node in enumerate(all_nodes):
                kernel_name = node.kernel_name
                val = "-1"
                comment = ""
                if node.assigned_chiplet_id == chiplet_id:
                    if kernel_name and kernel_name.startswith("__host"):
                        val = str(host_task_counter)
                        comment = f" -> Host Task {host_task_counter} ({node.node_name})"
                        host_task_counter += 1
                    else:
                        comment = f" ({node.node_name})"

                mapping_str += f"global_task_id_to_host_task_id_chip_{chiplet_id:02x}[{idx}] = {val}; // Node ID {node.node_id}{comment}\n"
            
            mapping_str += f"uint32_t num_host_tasks_chip_{chiplet_id:02x} = {host_task_counter};\n"
        return mapping_str


    def _collect_memory_handles(self, sorted_nodes):
        """Collect and sort unique BingoMemAlloc from nodes."""
        unique_handles = set()
        for node in sorted_nodes:
            if node.kernel_args:
                for attr, value in node.kernel_args.__dict__.items():
                     if isinstance(value, BingoMemAlloc):
                         unique_handles.add(value)
                     # A view is not its own allocation -- collect the buffer it points into, so a
                     # base only ever referenced through a view is still allocated.
                     elif isinstance(value, BingoMemAllocView):
                         unique_handles.add(value.base)
        
        sorted_handles = sorted(list(unique_handles), key=lambda h: h.name)
        handle_name_map = {h: h.get_c_var_name() for h in sorted_handles}
        return sorted_handles, handle_name_map

    def _validate_memory_handles(self, sorted_handles):
        """Validate memory allocation scopes before emitting C allocation calls."""
        valid_mem_levels = {"L1", "L2", "L3"}
        valid_chiplet_ids = set(self.chiplet_ids)

        for h in sorted_handles:
            if h.mem_level not in valid_mem_levels:
                raise ValueError(
                    f"Memory handle '{h.name}' uses invalid mem_level "
                    f"'{h.mem_level}'. Expected one of {sorted(valid_mem_levels)}."
                )

            if h.size <= 0:
                raise ValueError(
                    f"Memory handle '{h.name}' has invalid size {h.size}. "
                    "Allocation size must be positive."
                )

            if h.chip_id not in valid_chiplet_ids:
                raise ValueError(
                    f"Memory handle '{h.name}' targets chip_id 0x{h.chip_id:02x}, "
                    f"but this DFG only has chiplet IDs "
                    f"{[f'0x{cid:02x}' for cid in self.chiplet_ids]}."
                )

            if h.mem_level == "L1":
                if h.cluster_id < 0 or h.cluster_id >= self.num_clusters_per_chiplet:
                    raise ValueError(
                        f"Memory handle '{h.name}' targets cluster_id "
                        f"{h.cluster_id}, but chiplet 0x{h.chip_id:02x} has "
                        f"clusters 0..{self.num_clusters_per_chiplet - 1}."
                    )
            elif h.cluster_id != 0:
                raise ValueError(
                    f"Memory handle '{h.name}' is allocated in {h.mem_level}, "
                    f"but has cluster_id {h.cluster_id}. Only L1 allocations "
                    "use cluster_id; L2/L3 allocation calls use chip_id only."
                )

    def _validate_kernel_core_assignments(self, sorted_nodes):
        """Validate that kernel namespace matches the HW scheduler core target."""
        valid_chiplet_ids = set(self.chiplet_ids)
        host_core_id = self.num_cores_per_cluster - 1 if self.is_host_as_acc else None
        num_snax_cores = host_core_id if self.is_host_as_acc else self.num_cores_per_cluster
        failures = []

        def node_label(node):
            return (
                f"Node ID {node.node_id} ('{node.node_name}', "
                f"kernel={node.kernel_name})"
            )

        for node in sorted_nodes:
            if node.assigned_chiplet_id not in valid_chiplet_ids:
                failures.append(
                    f"{node_label(node)} targets chiplet 0x{node.assigned_chiplet_id:02x}, "
                    f"but valid chiplets are {[f'0x{cid:02x}' for cid in self.chiplet_ids]}."
                )

            if node.assigned_cluster_id < 0 or node.assigned_cluster_id >= self.num_clusters_per_chiplet:
                failures.append(
                    f"{node_label(node)} targets cluster {node.assigned_cluster_id}, "
                    f"but valid clusters are 0..{self.num_clusters_per_chiplet - 1}."
                )

            if node.assigned_core_id < 0 or node.assigned_core_id >= self.num_cores_per_cluster:
                failures.append(
                    f"{node_label(node)} targets core {node.assigned_core_id}, "
                    f"but valid cores are 0..{self.num_cores_per_cluster - 1}."
                )

            kernel_name = node.kernel_name or ""
            if not kernel_name:
                continue

            if kernel_name.startswith("__host"):
                if not self.is_host_as_acc:
                    failures.append(
                        f"{node_label(node)} is a host kernel, but this DFG was "
                        "created with is_host_as_acc=False."
                    )
                else:
                    if node.assigned_core_id != host_core_id or node.assigned_cluster_id != 0:
                        failures.append(
                            f"{node_label(node)} is a host kernel and must be assigned "
                            f"to chiplet-local host core cluster 0 core {host_core_id}; "
                            f"got cluster {node.assigned_cluster_id} core {node.assigned_core_id}."
                        )
            elif kernel_name.startswith("__snax"):
                if node.assigned_core_id >= num_snax_cores:
                    failures.append(
                        f"{node_label(node)} is a SNAX/device kernel and must be assigned "
                        f"to a real cluster core in 0..{num_snax_cores - 1}; "
                        f"got core {node.assigned_core_id}."
                    )
            else:
                failures.append(
                    f"{node_label(node)} has an unknown kernel namespace. Kernel names "
                    "must start with '__host' or '__snax' so the generated host/device "
                    "task mappings match the HW scheduler routing."
                )

            if node.kernel_args:
                struct_name = node.kernel_args.get_struct_name()
                if kernel_name.startswith("__host") and not struct_name.startswith("__host"):
                    failures.append(
                        f"{node_label(node)} uses host kernel namespace but argument "
                        f"struct '{struct_name}' is not a host argument struct."
                    )
                if kernel_name.startswith("__snax") and not struct_name.startswith("__snax"):
                    failures.append(
                        f"{node_label(node)} uses SNAX kernel namespace but argument "
                        f"struct '{struct_name}' is not a SNAX argument struct."
                    )

        if failures:
            raise ValueError(
                "Bingo kernel/core assignment check failed before C generation:\n"
                + "\n".join(f"- {failure}" for failure in failures)
            )

    def _emit_headers(self, f, extra_include_header_list):
        """Emit C header includes."""
        f.write("// Auto-generated offload_hw_bingo.h\n")
        f.write("#pragma once\n")
        f.write('#include "libbingo/bingo_api.h"\n')
        f.write('#include "host.h"\n')
        for include in extra_include_header_list:
            f.write(f'#include "{include}"\n')
        f.write("\n")
        if self._sdc_pairs:
            f.write('#if !defined(BINGO_SDC) || !BINGO_TEST_CFG\n#error "DMR requires BINGO_SDC and BINGO_TEST_CFG"\n#endif\n')
            f.write('#include "bingo_test_cfg.h"\n')
        if any(fence_fb_types(self, chip) for chip in self.chiplet_ids):
            f.write('#if defined(BINGO_FENCE_FB) && BINGO_TEST_CFG\n#include "bingo_test_cfg.h"\n#endif\n')
        if 64 - self._wd_class_shift() >= 3:
            f.write("#ifdef BINGO_WD_ADAPT\n")
            f.write(f"#define BINGO_WD_CLASS_BITS(c) ((uint64_t)(c) << {self._wd_class_shift()})\n")
            f.write("#else\n#define BINGO_WD_CLASS_BITS(c) 0ULL\n#endif\n\n")
        else:
            f.write("#ifdef BINGO_WD_ADAPT\n")
            f.write(f'#error "A7 needs 3 reserved descriptor bits; this cfg has {64 - self._wd_class_shift()}"\n')
            f.write("#endif\n")
            f.write("#define BINGO_WD_CLASS_BITS(c) 0ULL\n\n")
        if self.task_time:
            self._emit_task_time_header(f)
        diagnostics = []
        self._wd_classes(diagnostics=diagnostics)
        if diagnostics:
            f.write("#ifdef BINGO_WD_ADAPT\n")
            for message in diagnostics:
                message = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
                f.write(f'#warning "{message}"\n')
            f.write("#endif\n\n")

    def _emit_task_time_header(self, f):
        """BINGO_TASK_TIME images: the platform checks and the estimate of every
        device task (comments)."""
        f.write("#ifdef BINGO_TASK_TIME\n")
        f.write('#include "bingo_test_cfg.h"\n')
        if self._task_time_platform is None:
            f.write('#warning "BINGO_TASK_TIME: no task-time calibration of this platform: no estimates"\n')
            f.write("#endif\n\n")
            return
        f.write(f"// Task-time estimates (bingo_cost.py, calibration {self._task_time_platform}), watchdog ticks\n")
        f.write("#if defined(BINGO_SDC)\n")
        f.write('#error "BINGO_TASK_TIME: the estimates are calibrated for the standard device runtime"\n')
        f.write("#endif\n")
        f.write(f"#if BINGO_PM_NORMAL_POWER_LEVEL != {bingo_cost.CAL_NORMAL_LEVEL}\n")
        f.write(f'#error "BINGO_TASK_TIME: calibrated at normal power level {bingo_cost.CAL_NORMAL_LEVEL}"\n')
        f.write("#endif\n")
        f.write(f'_Static_assert(BINGO_WD_TICK_PS == {bingo_cost.CAL_TICK_PS}, '
                f'"BINGO_TASK_TIME: calibrated for a {bingo_cost.CAL_TICK_PS} ps watchdog tick");\n')
        f.write("// Without idle PM the cores stay at the boot divider and the ticks are not scaled\n")
        f.write("#if BINGO_PM_IDLE_ENABLE\n#define BINGO_TASK_TIME_SCALE(t) (t)\n#else\n"
                f"#define BINGO_TASK_TIME_SCALE(t) ({bingo_cost.PM_OFF_FACTOR}u * (t))\n#endif\n")
        f.write("#if BINGO_TEST_CFG\n")
        f.write("// Test images: task_time [3:0] divides every table estimate by 2^n (negative tests),\n"
                "// [4] writes none. Branch-free: the host takes the same time whatever the word.\n")
        f.write("static inline uint32_t bingo_task_time_entry(uint32_t entry) {\n"
                "    uint32_t word = bingo_test_cfg.task_time;\n"
                "    uint32_t shift = word & 15u, e = (entry >> 4) & 15u;\n"
                "    uint32_t keep = -(uint32_t)(((word >> 4) & 1u) == 0u);\n"
                "    uint32_t under = -(uint32_t)(shift > e);\n"
                "    __asm__ volatile(\"\" : \"+r\"(keep), \"+r\"(under));\n"
                "    e = (e - shift) & ~under;\n"
                "    return ((entry & 0x30fu) | (e << 4)) & keep;\n"
                "}\n#else\n#define bingo_task_time_entry(entry) (entry)\n#endif\n")
        f.write("//   node  chip/cluster/core  kernel  size  cold  E_tot  E_int  source\n")
        for node, est in sorted(self._task_time_estimates().items(), key=lambda kv: kv[0].node_id):
            f.write(f"//   {node.node_id:4d}  {node.assigned_chiplet_id:02x}/{node.assigned_cluster_id}/"
                    f"{node.assigned_core_id}  {node.kernel_name.removeprefix('__snax_bingo_kernel_')}  "
                    f"{est['key'] or '-'}  {int(est['cold'])}  {est['e_tot'] if est['e_tot'] is not None else '-'}  "
                    f"{est['e_int'] if est['e_int'] is not None else '-'}  {est['source']}\n")
        f.write("#endif\n\n")

    def _emit_task_time_launch(self, f, chiplet_id):
        """BINGO_TASK_TIME images: per core type H = 2E and C = 4E with E the longest
        estimated interval of its tasks. A test configuration's own per-type words
        win (0 = take these): negative tests, or 0xFFFFFFFF for the parameters. The
        choice is branch-free, so the host takes the same time whichever words win
        (a healthy run is then the same to the picosecond with and without them)."""
        if self._task_time_platform is None:
            return
        bounds = self._task_time_type_bounds(self._task_time_estimates())
        f.write("#ifdef BINGO_TASK_TIME\n")
        f.write("        // Task-time estimates: per core type H = 2E, C = 4E (E: the longest estimated interval)\n")
        for type_id, (value, reason) in sorted(bounds.items()):
            if value is None:
                f.write(f"        // core type {type_id}: no bound ({reason})\n")
                continue
            slot = next(s for s, t_id in sorted(self._wd_type_ids.items()) if t_id == type_id)
            type_expr = f"BINGO_CORE_TYPE_ID({slot[0]}, {slot[1]})"
            f.write(f'        _Static_assert({type_expr} == {type_id}, "Task-time core type mismatch");\n')
            h, c = f"BINGO_TASK_TIME_SCALE({2 * value}u)", f"BINGO_TASK_TIME_SCALE({4 * value}u)"
            f.write("#if BINGO_TEST_CFG\n")
            f.write("        {\n")
            f.write(f"            uint32_t keep = -(uint32_t)((bingo_test_cfg.wd_type_h[{type_id}] | "
                    f"bingo_test_cfg.wd_type_c[{type_id}]) != 0);\n")
            # opaque to the optimizer, which would otherwise turn the masks into branches
            f.write('            __asm__ volatile("" : "+r"(keep));\n')
            f.write(f"            bingo_test_cfg.wd_type_h[{type_id}] = (bingo_test_cfg.wd_type_h[{type_id}] & keep) | "
                    f"({h} & ~keep);\n")
            f.write(f"            bingo_test_cfg.wd_type_c[{type_id}] = (bingo_test_cfg.wd_type_c[{type_id}] & keep) | "
                    f"({c} & ~keep);\n")
            f.write("        }\n")
            f.write("#else\n")
            f.write(f"        bingo_wd_type_set({type_id}, {h}, {c});\n")
            f.write("#endif\n")
        self._wd_classes()
        if self._task_time_table:
            f.write("        // Task-time estimates per (core type, class): [7:0] E_tot (16 + m) << e ticks,\n"
                    "        // [9:8] S (E_int = E_tot >> S); without idle PM twice the time\n")
            f.write("#if BINGO_PM_IDLE_ENABLE\n")
            for (type_id, k), (e_tot, shift) in sorted(self._task_time_table.items()):
                f.write(f"        bingo_wd_est_set({type_id}, {k}, bingo_task_time_entry("
                        f"0x{bingo_cost.entry(e_tot, shift):03x}u));  // E_tot {e_tot}\n")
            f.write("#else\n")
            for (type_id, k), (e_tot, shift) in sorted(self._task_time_table.items()):
                f.write(f"        bingo_wd_est_set({type_id}, {k}, bingo_task_time_entry("
                        f"0x{bingo_cost.entry(bingo_cost.PM_OFF_FACTOR * e_tot, shift):03x}u));\n")
            f.write("#endif\n")
        f.write("#endif\n\n")

    def _emit_debug_kernel_list(self, f):
        """Emit commented-out kernel name list for debugging."""
        f.write("// Kernel Name List\n")
        f.write("// Note: This list is currently for debugging purposes only and is not used in the runtime.\n")
        f.write("// It will be enabled in the future.\n")
        f.write("/*\n")
        f.write(self.bingo_emit_task_kernel_name_list())
        f.write("*/\n")
        f.write("\n")

    def _emit_task_desc_and_mappings(self, f, chiplet_id):
        """Emit task description and ID mapping lists."""
        f.write(f"        uint32_t num_total_tasks = {len(self._device_table_nodes())};\n")
        f.write("        // Task Description List\n")
        task_desc_str = self.bingo_emit_task_desc_list(chiplet_id)
        indented_task_desc = "\n".join(["        " + line for line in task_desc_str.splitlines()])
        f.write(f"{indented_task_desc}\n")

        f.write("        // Task ID Mapping Lists\n")
        mapping_str = self.bingo_emit_task_id_mapping_lists(chiplet_id)
        indented_mapping = "\n".join(["        " + line for line in mapping_str.splitlines()])
        f.write(f"{indented_mapping}\n")

    def _emit_memory_allocations(self, f, chiplet_id, sorted_handles, handle_name_map):
        """Emit memory allocation calls for handles on this chiplet."""
        local_handles = [h for h in sorted_handles if h.chip_id == chiplet_id]
        if local_handles:
            f.write("        // 1. Memory Allocations\n")
            for h in local_handles:
                c_var = handle_name_map[h]
                alloc_call = ""
                if h.mem_level == "L1":
                    alloc_call = f"bingo_l1_alloc(0x{h.chip_id:02x}, {h.cluster_id}, {h.size})"
                elif h.mem_level == "L2":
                        alloc_call = f"bingo_l2_alloc(0x{h.chip_id:02x}, {h.size})"
                else: # L3
                        alloc_call = f"bingo_l3_alloc(0x{h.chip_id:02x}, {h.size})"
                
                f.write(f"        uint64_t {c_var} = {alloc_call};\n")
            f.write("\n")

    def _emit_list_allocations(self, f, chiplet_id):
        """Emit allocations for device/host argument and kernel lists."""
        f.write(f"        // 2. Prepare device/host arg/kernel lists\n")
        f.write(f"        uint32_t* device_arg_list_chip_{chiplet_id:02x} = (uint32_t*)bingo_l3_alloc(0x{chiplet_id:02x}, num_dev_tasks_chip_{chiplet_id:02x} * sizeof(uint32_t));\n")
        f.write(f"        uint32_t* device_kernel_list_chip_{chiplet_id:02x} = (uint32_t*)bingo_l3_alloc(0x{chiplet_id:02x}, num_dev_tasks_chip_{chiplet_id:02x} * sizeof(uint32_t));\n")
        f.write(f"        uint64_t* host_arg_list_chip_{chiplet_id:02x} = (uint64_t*)bingo_l3_alloc(0x{chiplet_id:02x}, num_host_tasks_chip_{chiplet_id:02x} * sizeof(uint64_t));\n")
        f.write(f"        uint64_t* host_kernel_list_chip_{chiplet_id:02x} = (uint64_t*)bingo_l3_alloc(0x{chiplet_id:02x}, num_host_tasks_chip_{chiplet_id:02x} * sizeof(uint64_t));\n\n")

    def _emit_task_initialization(self, f, chiplet_id, sorted_nodes, handle_name_map):
        """Emit initialization for task arguments + per-kernel scratchpad."""
        f.write("        // 3. Task Arguments Init\n")

        local_nodes = [node for node in sorted_nodes if node.assigned_chiplet_id == chiplet_id]

        # Pass 0: Pre-allocate ALL scratchpads so gating node scratchpad C vars
        # are available when expert nodes reference them via SW guard.
        f.write("        // 3a. Pre-allocate scratchpads for all tasks\n")
        for node in local_nodes:
            kernel_name = node.kernel_name
            is_device = kernel_name and kernel_name.startswith("__snax")
            is_host = kernel_name and kernel_name.startswith("__host")
            if not (is_device or is_host):
                continue
            if is_device:
                sp_var = f"sp_dev_{node.node_id}"
                f.write(f"        bingo_kernel_scratchpad_t* {sp_var} = (bingo_kernel_scratchpad_t*)bingo_l1_alloc(0x{chiplet_id:02x}, {node.assigned_cluster_id}, BINGO_KERNEL_SCRATCHPAD_SIZE);\n")
            else:
                sp_var = f"sp_host_{node.node_id}"
                f.write(f"        bingo_kernel_scratchpad_t* {sp_var} = (bingo_kernel_scratchpad_t*)bingo_l3_alloc(0x{chiplet_id:02x}, BINGO_KERNEL_SCRATCHPAD_SIZE);\n")
            node._scratchpad_c_var = sp_var
        f.write("\n")

        # Now wire SW guard fields — gating node scratchpad C vars are all known
        for node in local_nodes:
            if node.kernel_args and node._gating_node is not None:
                gating_sp_var = node._gating_node._scratchpad_c_var
                if gating_sp_var:
                    is_dev = node.kernel_name and node.kernel_name.startswith("__snax")
                    cast = "(uint32_t)" if is_dev else "(uint64_t)"
                    node.kernel_args._gating_sp_c_expr = f"{cast}(uintptr_t){gating_sp_var}"
                if node._cond_node_index is not None:
                    node.kernel_args._cond_node_index = node._cond_node_index

        dev_task_idx = 0
        host_task_idx = 0

        for node in local_nodes:
            kernel_name = node.kernel_name
            is_device = kernel_name and kernel_name.startswith("__snax")
            is_host = kernel_name and kernel_name.startswith("__host")

            if not (is_device or is_host):
                continue

            f.write(f"        // Node ID: {node.node_id} {node.node_name} ({kernel_name})\n")

            # Scratchpad already allocated in pass 0 above
            sp_var = node._scratchpad_c_var
            sp_cast = f"(uint32_t)(uintptr_t){sp_var}" if is_device else f"(uint64_t)(uintptr_t){sp_var}"

            args_struct_type = ""
            if node.kernel_args:
                args_struct_type = node.kernel_args.get_struct_name()
                # Set scratchpad C expression so get_c_field_assignments_with_scratchpad includes it
                node.kernel_args._scratchpad_c_expr = sp_cast

            if is_device:
                args_var = f"args_dev_chip{chiplet_id:02x}_{node.node_id}"

                if node.kernel_args:
                    f.write(f"        {args_struct_type}* {args_var} = ({args_struct_type}*)bingo_l1_alloc(0x{chiplet_id:02x}, {node.assigned_cluster_id}, sizeof({args_struct_type}));\n")
                    field_assignments = node.kernel_args.get_c_field_assignments_with_scratchpad(handle_name_map)
                    for field, value in field_assignments.items():
                            f.write(f"        {args_var}->{field} = {value};\n")
                    # Wire pred_scratchpad_addr for auto-inserted gating nodes
                    if hasattr(node, '_pred_source_node') and node._pred_source_node:
                        pred_sp = node._pred_source_node._scratchpad_c_var
                        f.write(f"        {args_var}->pred_scratchpad_addr = (uint32_t)(uintptr_t){pred_sp};\n")
                    f.write(f"        device_arg_list_chip_{chiplet_id:02x}[{dev_task_idx}] = (uint32_t)(uintptr_t){args_var};\n")
                else:
                    if "exit" in kernel_name:
                        f.write(f"        __snax_bingo_kernel_exit_args_t* {args_var} = (__snax_bingo_kernel_exit_args_t*)bingo_l1_alloc(0x{chiplet_id:02x}, {node.assigned_cluster_id}, sizeof(__snax_bingo_kernel_exit_args_t));\n")
                        f.write(f"        {args_var}->exit_code = 0;\n")
                        f.write(f"        {args_var}->assigned_chiplet_id = 0x{chiplet_id:02x};\n")
                        f.write(f"        {args_var}->assigned_cluster_id = {node.assigned_cluster_id};\n")
                        f.write(f"        {args_var}->assigned_core_id = {node.assigned_core_id};\n")
                        f.write(f"        {args_var}->scratchpad_ptr = {sp_cast};\n")
                        f.write(f"        device_arg_list_chip_{chiplet_id:02x}[{dev_task_idx}] = (uint32_t)(uintptr_t){args_var};\n")
                    else:
                        f.write(f"        device_arg_list_chip_{chiplet_id:02x}[{dev_task_idx}] = 0;\n")

                f.write(f"        device_kernel_list_chip_{chiplet_id:02x}[{dev_task_idx}] = (uint32_t)(uintptr_t)get_device_function(\"{kernel_name}\");\n")
                dev_task_idx += 1

            elif is_host:
                args_var = f"args_host_chip{chiplet_id:02x}_{node.node_id}"

                if node.kernel_args:
                    f.write(f"        {args_struct_type}* {args_var} = ({args_struct_type}*)bingo_l3_alloc(0x{chiplet_id:02x}, sizeof({args_struct_type}));\n")
                    field_assignments = node.kernel_args.get_c_field_assignments_with_scratchpad(handle_name_map)
                    for field, value in field_assignments.items():
                            f.write(f"        {args_var}->{field} = {value};\n")
                    # Wire pred_scratchpad_addr for auto-inserted gating nodes
                    if hasattr(node, '_pred_source_node') and node._pred_source_node:
                        pred_sp = node._pred_source_node._scratchpad_c_var
                        f.write(f"        {args_var}->pred_scratchpad_addr = (uint64_t)(uintptr_t){pred_sp};\n")
                    f.write(f"        host_arg_list_chip_{chiplet_id:02x}[{host_task_idx}] = (uint64_t)(uintptr_t){args_var};\n")
                else:
                    if "exit" in kernel_name:
                        f.write(f"        __host_bingo_kernel_exit_args_t* {args_var} = (__host_bingo_kernel_exit_args_t*)bingo_l3_alloc(0x{chiplet_id:02x}, sizeof(__host_bingo_kernel_exit_args_t));\n")
                        f.write(f"        {args_var}->exit_code = 0;\n")
                        f.write(f"        {args_var}->scratchpad_ptr = {sp_cast};\n")
                        f.write(f"        host_arg_list_chip_{chiplet_id:02x}[{host_task_idx}] = (uint64_t)(uintptr_t){args_var};\n")
                    else:
                        f.write(f"        host_arg_list_chip_{chiplet_id:02x}[{host_task_idx}] = 0;\n")

                f.write(f"        host_kernel_list_chip_{chiplet_id:02x}[{host_task_idx}] = (uint64_t)(uintptr_t)&{kernel_name};\n")
                host_task_idx += 1

            # Emit CERF group ID init for auto-inserted gating nodes
            if node in getattr(self, '_gating_cerf_mappings', {}):
                mapping = self._gating_cerf_mappings[node]
                if hasattr(node, 'kernel_args') and node.kernel_args and hasattr(node.kernel_args, 'cerf_group_ids_addr') and node.kernel_args.cerf_group_ids_addr is not None:
                    cerf_gids_handle = node.kernel_args.cerf_group_ids_addr
                    cerf_gids_var = handle_name_map.get(cerf_gids_handle)
                    if cerf_gids_var:
                        f.write(f"        // Auto-generated CERF group ID mapping\n")
                        f.write(f"        uint8_t* __cerf_gids_{node.node_id} = (uint8_t*)(uintptr_t){cerf_gids_var};\n")
                        for expert_idx, cerf_gid in mapping.items():
                            f.write(f"        __cerf_gids_{node.node_id}[{expert_idx}] = {cerf_gid};\n")
    
    def _emit_scheduler_launch(self, f, chiplet_id):
        """Emit the scheduler initialization and launch calls."""
        f.write("\n")
        f.write('        OFFLOAD_BINGO_HW_DEBUG_PRINT_SAFE("Chip(%x, %x): [Host] Init HW Bingo Scheduler\\r\\n",\n')
        f.write('               get_current_chip_loc_x(), get_current_chip_loc_y());\n\n')
        self._emit_dmr_init(f, chiplet_id)

        if chiplet_id in self._host_fallback_masks:
            mask, value = self._host_fallback_masks[chiplet_id]
            f.write(f"        bingo_cerf_update(0x{mask:08x}u, 0x{value:08x}u);\n")

        entries = [(type_id, row) for (chip, type_id), row in sorted(self._cerf_fallback_table.items())
                   if chip == chiplet_id]
        if entries:
            f.write("#ifdef BINGO_CERF_FB_CLUSTER\n")
            f.write('#error "Do not combine compiler CERF fallback with BINGO_CERF_FB_CLUSTER"\n')
            f.write("#endif\n")
            masks = []
            for type_id, (cluster, core, clear, set_group) in entries:
                type_expr = f"BINGO_CORE_TYPE_ID({cluster}, {core})"
                f.write(f'        _Static_assert({type_expr} == {type_id}, "CERF fallback core type mismatch");\n')
                f.write(f"        bingo_cerf_fb_set({type_expr}, {clear}, {set_group});\n")
                masks.append(f"(1u << {type_expr})")
            f.write(f"        bingo_cerf_fb_enable({' | '.join(masks)});\n\n")

        fence_types = fence_fb_types(self, chiplet_id)
        if fence_types:
            # Only for images built with BINGO_FENCE_FB; a test image may narrow the choice
            masks = []
            f.write("#ifdef BINGO_FENCE_FB\n")
            f.write("        // Fence fallback: a fenced core of these types leaves its tasks to their cheaper host backups\n")
            for type_id in fence_types:
                cluster, core = self._cerf_fallback_table[(chiplet_id, type_id)][:2]
                type_expr = f"BINGO_CORE_TYPE_ID({cluster}, {core})"
                f.write(f'        _Static_assert({type_expr} == {type_id}, "Fence fallback core type mismatch");\n')
                masks.append(f"(1u << {type_expr})")
            f.write("#if BINGO_TEST_CFG\n")
            f.write(f"        bingo_fence_fb_set(({' | '.join(masks)}) & bingo_test_cfg.fence_fb);\n")
            f.write("#else\n")
            f.write(f"        bingo_fence_fb_set({' | '.join(masks)});\n")
            f.write("#endif\n#endif\n\n")

        if self.task_time:
            self._emit_task_time_launch(f, chiplet_id)

        if self._gemm_recovery:
            self._gemm_recovery.emit_configuration(f, self.num_cores_per_cluster)
        f.write(f"        bingo_hw_scheduler_init((uint64_t)(uintptr_t)device_arg_list_chip_{chiplet_id:02x},\n")
        f.write(f"                                (uint64_t)(uintptr_t)device_kernel_list_chip_{chiplet_id:02x},\n")
        f.write(f"                                num_dev_tasks_chip_{chiplet_id:02x},\n")
        f.write(f"                                (uint64_t)(uintptr_t)global_task_id_to_dev_task_id_chip_{chiplet_id:02x},\n")
        f.write(f"                                num_total_tasks,\n")
        f.write(f"                                (uint64_t)(uintptr_t)bingo_hw_scheduler_task_desc_list_chip_{chiplet_id:02x},\n")
        f.write(f"                                bingo_hw_scheduler_num_task_desc_chip_{chiplet_id:02x});\n\n")
        
        f.write(f"        uint32_t err = bingo_hw_scheduler(host_arg_list_chip_{chiplet_id:02x},\n")
        f.write(f"                                          host_kernel_list_chip_{chiplet_id:02x},\n")
        f.write(f"                                          global_task_id_to_host_task_id_chip_{chiplet_id:02x});\n")
        f.write(f"        if (err) return err;\n")

    def _validate_cerf_cross_group_edges(self):
        """Detect unconditional edges from CERF-gated nodes to nodes outside
        their CERF group.  Such edges produce bridge tasks that deadlock when
        the source's CERF group is skipped (the source never signals)."""
        node_to_group = getattr(self, '_node_to_cerf_group', {})
        if not node_to_group:
            return
        for u, v, data in self.edges(data=True):
            if data.get('cond', False):
                continue
            if u not in node_to_group:
                continue
            if getattr(v, 'node_type', 'normal') in ('entry', 'exit', 'gating'):
                continue
            # Exit/entry nodes added by the compiler have SW guard support
            if v.kernel_name and ('exit' in v.kernel_name or 'entry' in v.kernel_name):
                continue
            src_grp = node_to_group[u]
            dst_grp = node_to_group.get(v)
            if dst_grp != src_grp:
                # Explicit fallback branches propagate skipped dependencies,
                # including their ordered backup and unguarded join.
                if u in self._cerf_fallback_nodes and (
                        v in self._cerf_fallback_nodes or not v.cond_exec_en):
                    continue
                dst_info = (f"CERF group {dst_grp}" if dst_grp is not None
                            else "not CERF-gated")
                raise ValueError(
                    f"Unconditional edge '{u.node_name}' (CERF group "
                    f"{src_grp}) -> '{v.node_name}' ({dst_info}) crosses a "
                    f"CERF boundary. When group {src_grp} is skipped, "
                    f"'{u.node_name}' will not signal completion, "
                    f"deadlocking '{v.node_name}'. To verify results of "
                    f"CERF-gated computations, use post_execute_code in "
                    f"bingo_compile_dfg() instead.")

    def bingo_emit_offload_c_code(self, extra_include_header_list: list[str], output_path: str, app_name: str, post_execute_code: list[str] | None = None) -> None:
        """Emit the offload_hw_bingo.h file with kernel_execution logic."""
        
        # 1. Collect Handles
        if self._gemm_recovery:
            self._gemm_recovery.assign_ids(max(node.node_id for node in self.node_list) + 1)
        sorted_nodes = self._device_table_nodes()
        sorted_handles, handle_name_map = self._collect_memory_handles(sorted_nodes)
        self._validate_kernel_core_assignments(sorted_nodes)
        self._validate_memory_handles(sorted_handles)

        # 2. Start emitting C code
        with open(output_path, "w") as f:
            # Step 1: Emit Headers
            self._emit_headers(f, extra_include_header_list)
            if self.allow_unsafe_replay:
                f.write("// TEST ONLY: allow_unsafe_replay=True disables known-hazard rejection.\n")
            
            # Step 2: Emit Debug Kernel List
            self._emit_debug_kernel_list(f)

            # Step 3: Emit kernel_execution function structure
            f.write("int kernel_execution(){\n")
            f.write("    check_kernel_tab_ready();\n")
            f.write(f"    OFFLOAD_BINGO_HW_DEBUG_PRINT_SAFE(\"Chip(%x, %x): [Host] Preparing {app_name} Workload\\r\\n\", get_current_chip_loc_x(), get_current_chip_loc_y());\n")
            f.write("    uint32_t current_chip_id = get_current_chip_id();\n")
            

            # Step 4: Iterate over each chiplet to generate isolated blocks
            for chiplet_id in self.chiplet_ids:
                f.write(f"    if (current_chip_id == 0x{chiplet_id:02x}) {{\n")
                
                # A. Emit Task Description and Mapping Lists
                self._emit_task_desc_and_mappings(f, chiplet_id)
                
                # B. Emit Memory Allocations
                self._emit_memory_allocations(f, chiplet_id, sorted_handles, handle_name_map)
                
                # C. Emit List Allocations
                self._emit_list_allocations(f, chiplet_id)

                # D. Emit Task Initialization
                self._emit_task_initialization(f, chiplet_id, sorted_nodes, handle_name_map)

                # E. Emit Scheduler Launch
                self._emit_scheduler_launch(f, chiplet_id)

                # F. Emit Post-Execute Code (runs after scheduler completes)
                self._emit_dmr_report(f)
                if post_execute_code:
                    f.write("\n        // Post-execution check\n")
                    for line in post_execute_code:
                        f.write(f"        {line}\n")

                f.write("    }\n")
            
            f.write("    return 0;\n")
            f.write("}\n")
    def bingo_compile_dfg(self, app_name: str, output_dir: str, output_file_name: str, extra_include_header_list: list[str] | None, post_execute_code: list[str] | None = None) -> None:
        """Compile the DFG by assigning dep info and emitting C code."""
        # 1. Transformations
        self._expand_dmr()
        self._expand_host_fallbacks()
        if self._gemm_recovery:
            self._gemm_recovery.prepare(self)
        # Add Entry Node
        self.bingo_transform_dfg_add_entry_node()
        # Add Exit Nodes
        self.bingo_transform_dfg_add_exit_nodes()
        self.bingo_visualize_dfg(
            os.path.join(output_dir, "dfg_with_entry_exit_nodes")
        )
        # Compile conditional regions (CERF group assignment)
        # Must be called before dummy node transforms.
        # No-op for non-conditional DFGs (returns empty dict).
        if self._cerf_fallbacks or self._cerf_group_fallbacks or self._host_fallbacks or self._sdc_pairs:
            manual_groups = [n.cond_exec_group_id for n in self.node_list if n.cond_exec_en]
            if manual_groups:
                self._next_cerf_group = max(self._next_cerf_group, max(manual_groups) + 1)
        self.bingo_compile_conditional_regions()
        self._compile_host_fallbacks()
        self._compile_cerf_fallbacks()
        self._compile_dmr()
        self._validate_cerf_cross_group_edges()
        # Identity-aware deps: per-edge tags are allocated LAST (after dep-info
        # assignment). The allocator's min-chain-cover reuses a tag across edges
        # that can never be live together (happens-before / same-core order), so
        # no separate concurrency-bounding pass is needed. The legacy
        # serialize_shared_counter_consumers mitigation was removed -- per-edge
        # tags supersede it. (Untagged mode has no counter-sharing mitigation.)
        # Add Dummy Set/Check Nodes
        self.bingo_transform_add_core_sequencing_edges()
        self.bingo_transform_dfg_add_dummy_set_nodes()
        self.bingo_transform_dfg_add_dummy_check_nodes()
        self.bingo_visualize_dfg(
            os.path.join(output_dir, "final_dfg")
        )
        self.bingo_export_dfg_to_csv(
            os.path.join(output_dir, "final_dfg")
        )
        # Assign Dep Info
        self.bingo_assign_normal_node_dep_set_info()
        self.bingo_assign_normal_node_dep_check_info()
        # Identity-aware deps: allocate per-edge tags LAST, once every set/check
        # op (incl. dummies) is final. Packed into the descriptor by bingo_pack_node.
        if self.enable_tagged_deps:
            self.bingo_transform_dfg_allocate_dep_tags(tag_width=self.dep_tag_width)

        # 2. Emit C Code
        self.bingo_emit_offload_c_code(
            app_name=app_name,
            output_path=os.path.join(output_dir, output_file_name),
            extra_include_header_list=extra_include_header_list,
            post_execute_code=post_execute_code,
        )
        self._write_dmr_report(output_dir)
        if self._auto_host_fallback_types:
            with open(os.path.join(output_dir, "host_fallback_report.json"), "w") as stream:
                json.dump(self._auto_host_fallback_report, stream, indent=2)
                stream.write("\n")
