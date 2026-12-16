"""Checks for the two-cluster stacked GEMM recovery scenes (Scheme 1)."""
from collections import Counter
import re

from bingo_log import CHECK_RE, DISPATCH_RE, DONE_RE, REPLAY_FIELDS_RE


def check_nodes(scene, log, uart):
    expected = scene["gemm_phases"]
    children = [tuple(map(int, match)) for match in re.findall(
        r"BINGO_GEMM_CHILD parent=(\d+) phase=(\d+) gid=(\d+) slot=(\d+)", log)]
    phases = [(parent, phase) for parent, phase, _, _ in children]
    problems = []
    if phases != expected:
        problems.append(f"physical child sequence {phases}, expected {expected}")
    parents = list(dict.fromkeys(parent for parent, _ in expected))
    for event in ("PARENT", "COMMIT"):
        seen = list(map(int, re.findall(rf"BINGO_GEMM_{event} gid=(\d+)", log)))
        if seen != parents:
            problems.append(f"logical {event} GIDs {seen}, expected {parents}")
    if "reject=1" in "\n".join(line for line in log.splitlines() if "BINGO_GEMM_ACK" in line):
        problems.append("GEMM child rejected")
    # Scheme 1 reuses each parent's GID across all its recovery phases (0 synthetic child GIDs).
    for parent, phase, gid, slot in children:
        core = 0 if phase == 2 else 1
        if gid != parent:
            problems.append(f"child phase {phase} of parent {parent} used unexpected GID {gid}")
        if slot != 3 + core:
            problems.append(f"child phase {phase} of parent {parent} targeted slot {slot}, expected {3 + core}")
    # Verify physical dispatch and completion counts on cluster 1 match emitted phases.
    dispatches = Counter((int(t), int(c), int(cl)) for _, _, t, c, cl in DISPATCH_RE.findall(log))
    dones = Counter((int(t), int(c), int(cl)) for _, _, t, c, cl in DONE_RE.findall(log))
    expected_counts = Counter((parent, 0 if phase == 2 else 1, 1) for parent, phase, _, _ in children)
    for key, count in expected_counts.items():
        if dispatches[key] != count or dones[key] != count:
            problems.append(
                f"parent {key[0]} on cluster {key[2]} core {key[1]}: "
                f"dispatches={dispatches[key]} dones={dones[key]}, expected {count}"
            )
    # Only the injected parent's checkout entry should rotate in MOVE; the
    # second GEMM of a first-parent failure is submitted after its dependency.
    replayed = [int(gid) for _, gid, *_ in REPLAY_FIELDS_RE.findall(log) if int(gid) in (3, 4)]
    expected_replay = [scene["fault_gid"]] if parents else []
    if replayed != expected_replay:
        problems.append(f"replayed parents {replayed}, expected {expected_replay}")
    if CHECK_RE.findall(uart) != [("D2_cluster0", "PASS"), ("D2_cluster1", "PASS")]:
        problems.append("expected a full golden match for each cluster's D2")
    if "gemm_output_bytes" in scene:
        checked = re.findall(r"Check \[D2_cluster([01])\]: PASS \((\d+) / (\d+) bytes\)", uart)
        expected_bytes = str(scene["gemm_output_bytes"])
        if checked != [(str(cluster), "0", expected_bytes) for cluster in (0, 1)]:
            problems.append(f"expected two complete {expected_bytes}-byte D2 checks")
    return problems
