"""Offline task-time calibration helpers."""
import itertools
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bingo_cost as cost
from bingo_kernel_args import (SnaxBingoKernelGemmFullArgs, SnaxBingoKernelIdma1dCopyArgs,
                               SnaxBingoKernelInt32AddArgs)
from bingo_mem_handle import BingoMemAlloc, BingoMemSymbol
from bingo_node import BingoNode
from bingo_platform import parse_task_time_platform

COPY = "__snax_bingo_kernel_idma_1d_copy"
GEMM = "__snax_bingo_kernel_gemm_full"
ADD = "__snax_bingo_kernel_int32_add"
EXIT = "__snax_bingo_kernel_exit"


class EncodingTests(unittest.TestCase):
    def test_codes_round_up_within_one_sixteenth(self):
        previous = 0
        for ticks in itertools.chain(range(1, 5000), range(5000, 1015809, 997), [1015808]):
            code = cost.encode(ticks)
            value = cost.decode(code)
            self.assertNotEqual(code, 0, ticks)
            self.assertGreaterEqual(value, ticks)
            self.assertGreaterEqual(value, previous)       # monotonic
            if ticks >= 17:
                self.assertLessEqual(value, ticks * 17 / 16, ticks)
            previous = value

    def test_boundaries(self):
        self.assertEqual(cost.encode(0), 0)
        self.assertEqual(cost.decode(0), 0)
        self.assertEqual(cost.encode(1), 1)                # 16 is code 0 = none: 17 ticks
        self.assertEqual(cost.decode(cost.encode(16)), 17)
        self.assertEqual(cost.decode(cost.encode(17)), 17)
        self.assertEqual(cost.encode(31), 0x0F)
        self.assertEqual(cost.decode(0x10), 32)
        self.assertEqual(cost.decode(0xFF), 1015808)
        self.assertEqual(cost.encode(1015808), 0xFF)
        self.assertEqual(cost.encode(1015809), 0)          # no code: no estimate
        self.assertEqual(cost.decode(cost.encode(2515)), 2560)

    def test_entry_and_shift(self):
        self.assertEqual(cost.entry(2515, 0), cost.encode(2515))
        self.assertEqual(cost.entry(2515, 3) >> 8, 3)
        self.assertEqual(cost.entry(0, 2), 0)
        self.assertEqual(cost.entry(2_000_000, 1), 0)
        code = cost.encode(64925)
        self.assertEqual(cost.bucket_shift(code, [32463]), 1)
        self.assertEqual(cost.bucket_shift(code, [64925]), 0)
        self.assertEqual(cost.bucket_shift(code, [1]), 3)


class BucketTests(unittest.TestCase):
    def worst(self, groups):
        return max(g[-1] / g[0] for g in groups)

    def test_optimal_against_brute_force(self):
        values = [92, 100, 119, 124, 157, 332, 455, 479, 482, 510, 1193, 2523, 2596, 8473]
        for count in range(1, 8):
            groups = cost.buckets(values, count)
            self.assertLessEqual(len(groups), count)
            self.assertEqual(sorted(v for g in groups for v in g), sorted(set(values)))
            best = min(self.worst([values[i:j] for i, j in zip((0,) + cuts, cuts + (len(values),))])
                       for k in range(count) for cuts in itertools.combinations(range(1, len(values)), k))
            self.assertAlmostEqual(self.worst(groups), best)

    def test_small_and_deterministic(self):
        self.assertEqual(cost.buckets([], 7), [])
        self.assertEqual(cost.buckets([5, 5, 5], 7), [[5]])
        self.assertEqual(cost.buckets([3, 1, 2], 7), [[1], [2], [3]])
        self.assertEqual(cost.buckets([10, 11, 100], 2), [[10, 11], [100]])
        groups = cost.buckets([10, 11, 100, 101], 2)
        self.assertEqual(cost.bucket_index(groups, 11), 1)
        self.assertEqual(cost.bucket_index(groups, 101), 2)


class EstimateTests(unittest.TestCase):
    def test_boot_divider_recovery_dma(self):
        self.assertEqual(cost.watchdog_cycles(COPY, "copy", "size=65536 L1r>L1", 65536, "hemaia_ci"),
                         1954 + 2 * 410)
        self.assertEqual(cost.watchdog_cycles(COPY, "copy", "size=4096 L1>L1r", 4096, "hemaia_ci"),
                         231 + 2 * 410)
        self.assertIsNone(cost.watchdog_cycles(COPY, "copy", "size=8192 L1>L1r", 8192, "hemaia_ci"))
        self.assertIsNone(cost.watchdog_cycles(COPY, "copy", "size=4096 L1r>L1", 4096, "hemaia_ci_4cluster"))

    def test_task_keys(self):
        self.assertEqual(cost.task_key(COPY, dict(size=256), "L3", "L1"), ("copy", "size=256 L3>L1", 256))
        self.assertEqual(cost.task_key(GEMM, dict(M=1, K=2, N=1, array_shape_idx=1, transpose_A=0))[1],
                         "M=1 K=2 N=1 array_shape_idx=1")
        self.assertEqual(cost.task_key(ADD, dict(num_elements=512))[1:], ("n=512", 512))
        self.assertEqual(cost.task_key(EXIT, dict(exit_code=0))[1:], ("", 0))

    def test_memory_levels(self):
        l1 = BingoMemAlloc("x", 64, mem_level="L1", cluster_id=1)
        self.assertEqual(cost.mem_level(l1, 1), "L1")
        self.assertEqual(cost.mem_level(l1, 0), "L1r")
        self.assertEqual(cost.mem_level(l1.view(16), 1), "L1")
        self.assertEqual(cost.mem_level(BingoMemAlloc("y", 64), 0), "L3")
        self.assertEqual(cost.mem_level(BingoMemSymbol("w"), 0), "L3")
        self.assertEqual(cost.mem_level(0x80000000, 0), "L3")

    def test_rule(self):
        ci = "hemaia_ci"
        # measured warm, measured cold, warm + cold term, model, out of range, none
        self.assertEqual(cost.estimate(COPY, "copy", "size=256 L3>L1", 256, False, ci), (100, "measured"))
        self.assertEqual(cost.estimate(COPY, "copy", "size=256 L3>L1", 256, True, ci), (510, "measured (cold)"))
        self.assertEqual(cost.estimate(COPY, "copy", "size=128 L1>L3", 128, True, ci),
                         (119 + 410, "measured + cold term"))
        value, source = cost.estimate(COPY, "copy", "size=2048 L3>L1", 2048, False, ci)
        self.assertEqual(source, "model")
        a, b, w_max = cost.CALIBRATION[ci]["models"]["copy L3>L1"]
        self.assertEqual(value, math.ceil(a + b * 2048))
        self.assertEqual(w_max, 262144)                    # the large copies are calibrated
        self.assertEqual(cost.estimate(COPY, "copy", "size=1048576 L3>L1", 1 << 20, False, ci)[0], None)
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=9 K=9 N=9 quantization_enable=1", 729, False, ci)[0],
                         None)
        # a warm execution of a size measured only cold takes the cold value
        self.assertEqual(cost.estimate(ADD, "eltwise", "n=512", 512, False, ci), (64925, "measured (cold)"))
        for kernel in ("__snax_bingo_kernel_sdc_compare", "__host_bingo_kernel_idma", ""):
            self.assertIsNone(cost.estimate(kernel, "x", "size=64", 64, False, ci)[0])
        self.assertIsNone(cost.estimate(COPY, "copy", "size=256 L3>L1", 256, False, None)[0])

    def test_large_copies_are_calibrated_both_ways(self):
        """Own times of 4 KiB .. 256 KiB copies (one cluster at a time): measured sizes,
        the model up to 2x beyond (512 KiB, the L1 of a cluster), nothing beyond."""
        ci = "hemaia_ci"
        for direction in ("L3>L1", "L1>L3"):
            self.assertEqual(cost.CALIBRATION[ci]["models"][f"copy {direction}"][2], 262144)
            value, source = cost.estimate(COPY, "copy", f"size=262144 {direction}", 262144, False, ci)
            self.assertEqual(source, "measured")
            self.assertLess(value, 5000)                           # own time, no other cluster's
            value, source = cost.estimate(COPY, "copy", f"size=524288 {direction}", 524288, False, ci)
            self.assertEqual(source, "model")
            self.assertIsNone(cost.estimate(COPY, "copy", f"size=1048576 {direction}", 1 << 20, False, ci)[0])
        # a cold copy of a size without a warm row: the cold term covers the cold 4 KiB copy
        cal = cost.CALIBRATION[ci]
        a, b, _ = cal["models"]["copy L3>L1"]
        self.assertGreaterEqual(a + b * 4096 + cal["cold_term"][COPY], cal["cold"][(COPY, "size=4096 L3>L1")])

    def test_gemm_cycles(self):
        self.assertEqual(cost.gemm_cycles("M=8 K=512 N=8"), 8 * 8 * 512)
        self.assertEqual(cost.gemm_cycles("M=2 K=4 N=2"), 2 * 2 * 32)            # write-back bound
        self.assertEqual(cost.gemm_cycles("M=1 K=2 N=1 array_shape_idx=1"), 2)   # 1x32 outputs: 1 cycle
        self.assertEqual(cost.gemm_cycles("M=1 K=4 N=1 array_shape_idx=2"), 8)   # 16x16 outputs: 8 cycles
        for key in ("M=1 K=16 N=1 quantization_enable=1", "M=1 K=16 N=1 accumPrevC=1",
                    "M=1 K=16 N=1 transpose_A=1", "M=1 K=16 N=1 array_shape_idx=3", "M=1 K=16", "",
                    "M=x K=16 N=1"):
            self.assertIsNone(cost.gemm_cycles(key), key)

    def test_gemm_model(self):
        ci, cal = "hemaia_ci", cost.CALIBRATION["hemaia_ci"]["gemm"]
        tpc = cost.GEMM_TICKS_PER_CYCLE
        # a measured size keeps its measured worst case
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=8 K=128 N=1", 1024, False, ci), (1449, "measured"))
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=8 K=512 N=8", 32768, True, ci), (16524, "measured (cold)"))
        # an unseen size: fixed part + array cycles, warm and cold
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=4 K=256 N=4", 4096, False, ci),
                         (math.ceil(cal["warm"] + tpc * 4096), "gemm model"))
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=4 K=256 N=4", 4096, True, ci),
                         (math.ceil(cal["cold"] + tpc * 4096), "gemm model (cold)"))
        four = cost.CALIBRATION["hemaia_ci_4cluster"]["gemm"]
        self.assertEqual(cost.estimate(GEMM, "gemm", "M=8 K=512 N=8", 32768, False, "hemaia_ci_4cluster")[0],
                         math.ceil(four["warm"] + tpc * 32768))

    def test_gemm_model_covers_the_calibrated_worst_cases(self):
        """The fixed parts are the largest calibrated residuals: the model is not below
        any measured worst case of a size it applies to (the tables round up by < 1)."""
        for platform, cal in cost.CALIBRATION.items():
            for table, cold in (("warm", False), ("cold", True)):
                for (kernel, key), measured in cal[table].items():
                    if kernel != GEMM or cost.gemm_cycles(key) is None:
                        continue
                    model = cost.gemm_estimate(cal, kernel, key, cold)
                    self.assertGreaterEqual(model, measured - 1, (platform, key, cold))

    def test_interval(self):
        ci, cal = "hemaia_ci", cost.CALIBRATION["hemaia_ci"]["gemm"]
        # GEMM: the fixed part (the array phase beats), capped at E_tot
        self.assertEqual(cost.interval(GEMM, "M=8 K=512 N=8", 16524, True, ci, {}), cal["cold"])
        self.assertEqual(cost.interval(GEMM, "M=4 K=256 N=4", 2936, False, ci, {}), cal["warm"])
        self.assertEqual(cost.interval(GEMM, "M=1 K=2 N=1 array_shape_idx=1", 2596, True, ci, {}),
                         min(2596, cal["cold"]))
        # outside the GEMM model: E_tot >> interval_shift
        self.assertEqual(cost.interval(GEMM, "M=1 K=16 N=1 quantization_enable=1", 3000, False, ci, {}), 3000)
        # a copy: the fixed part of its direction's model (+ the cold term), capped at E_tot
        a = cost.CALIBRATION[ci]["models"]["copy L3>L1"][0]
        self.assertEqual(cost.interval(COPY, "size=262144 L3>L1", 8410, False, ci, dict(size=262144)), math.ceil(a))
        self.assertEqual(cost.interval(COPY, "size=262144 L3>L1", 8410, True, ci, dict(size=262144)),
                         math.ceil(a + cost.CALIBRATION[ci]["cold_term"][COPY]))
        self.assertEqual(cost.interval(COPY, "size=64 L3>L1", 50, False, ci, dict(size=64)), 50)
        self.assertEqual(cost.interval(COPY, "size=128 L3>L3", 482, True, ci, dict(size=128)), 482)   # no model
        self.assertEqual(cost.interval(ADD, "n=512", 64925, True, ci, dict(num_elements=512)), 32463)
        self.assertIsNone(cost.interval(COPY, "size=64 L3>L1", None, False, ci, dict(size=64)))
        self.assertEqual(cost.interval(GEMM, "M=8 K=512 N=8", 16524, True, None, {}), 16524)

    def test_interval_shift(self):
        self.assertEqual(cost.interval_shift(ADD, dict(num_elements=32)), 0)
        self.assertEqual(cost.interval_shift(ADD, dict(num_elements=512)), 1)
        self.assertEqual(cost.interval_shift(ADD, dict(num_elements=1024)), 2)
        self.assertEqual(cost.interval_shift(ADD, dict(num_elements=1 << 20)), 3)
        self.assertEqual(cost.interval_shift(COPY, dict(size=1 << 20)), 0)

    def test_platforms(self):
        self.assertEqual(cost.platform_name(2, 2, 28000), "hemaia_ci")
        self.assertEqual(cost.platform_name(4, 2, 28000), "hemaia_ci_4cluster")
        self.assertIsNone(cost.platform_name(2, 2, 14000))
        self.assertIsNone(cost.platform_name(2, 2, None))
        self.assertIsNone(cost.platform_name(1, 2, 28000))
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "occamy.h"
            header.write_text("#define N_CLUSTERS_PER_CHIPLET 2\n#define N_CORES_PER_CLUSTER 2\n")
            self.assertEqual(parse_task_time_platform(header), dict(num_clusters=2, num_cores=2, tick_ps=None))
            header.write_text(header.read_text() + "#define BINGO_WD_TICK_PS 28000\n")
            self.assertEqual(parse_task_time_platform(header)["tick_ps"], 28000)


if __name__ == "__main__":
    unittest.main()
