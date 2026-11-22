"""Checks for the two-cluster stacked GEMM recovery scenes."""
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
    if len({gid for _, _, gid, _ in children}) != len(children):
        problems.append("reused child GID")
    # A queue push alone does not prove the physical device took and finished the child.
    dispatches = [(int(t), int(c), int(cl)) for _, _, t, c, cl in DISPATCH_RE.findall(log)]
    dones = [(int(t), int(c), int(cl)) for _, _, t, c, cl in DONE_RE.findall(log)]
    for parent, phase, gid, slot in children:
        core = 0 if phase == 2 else 1
        key = (gid, core, 1)
        if slot != 3 + core or dispatches.count(key) != 1 or dones.count(key) != 1:
            problems.append(f"child GID {gid} of parent {parent} did not finish once on cluster 1 core {core}")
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
