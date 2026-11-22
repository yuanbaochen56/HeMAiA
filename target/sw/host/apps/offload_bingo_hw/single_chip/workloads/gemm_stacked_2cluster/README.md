# Two-cluster stacked GEMM recovery experiments

The `gemm_large_*` scenes run two GEMMs on each cluster. The first multiplies a 128 × 512 matrix by a 512 × 128 matrix. The second uses a 128 × 128 int8 view of the first output and multiplies it by a 128 × 32 matrix. The four GEMMs perform 17,825,792 multiply-accumulates in total. The two clusters use distinct inputs and final references. [Large profile](params_large.hjson)

A permanent hang targets cluster 0, core 0 (type 1). Cluster 1 runs its own chain and provides a VersaCore and an iDMA core for recovery. The five tensor buffers occupy 212 KiB per chain. The two sets on cluster 1 use 424 KiB of its 512 KiB TCDM. The compiler registers both logical GEMMs. The test uses the same executable, input matrices, hardware configuration and watchdog settings in all six scenes.

| Scene suffix | Fault on cluster 0 | Intermediate handling |
| --- | --- | --- |
| `healthy` | Healthy control | Recovery enabled |
| `copy` | First GEMM, before the kernel | Return D1, fetch D1 for the next GEMM |
| `forward` | First GEMM, before the kernel | Keep D1 on cluster 1 |
| `after_copy` | First GEMM, after the kernel returns and before DONE | Return D1, fetch D1 |
| `after_forward` | First GEMM, after the kernel returns and before DONE | Keep D1 on cluster 1 |
| `second` | Second GEMM, before the kernel | Fetch D1 from its producer on cluster 0 |

Run from the HeMAiA root with the matching Bingo checkout and Questa environment. The driver archives a result and a test configuration per scene.

```bash
python3 target/sim/automation/test/3_start_bingo_watchdog_sim.py \
    --bingo-repo ../bingo --out-root ../gemm-large-rerun \
    --scenario gemm_large_healthy gemm_large_copy gemm_large_forward \
               gemm_large_after_copy gemm_large_after_forward gemm_large_second
```

Each run checks the final 16,384-byte D2 against its own reference on both clusters. The dispatch log identifies recovery children, their executing core, their physical DONE and the commit of each logical parent. Measure recovery from the watchdog's fenced event to the dispatch of cluster 0's dependent output store (GID 5). Measure workload time from the first input load dispatched on either cluster to the last completed output store. Count recovery payload by matching accepted iDMA backend requests to the dispatch–DONE interval of each recovery copy. Each request contributes its length once.

## System RTL measurements

These runs used Questa 2025.2, Bingo `595de8a5`, and heartbeat and confirmation thresholds of 100,000 and 200,000 cycles. Each row is one deterministic run. All six reached end of computation with zero mismatches across both 16,384-byte outputs.

| Scene | Recovery children (DMA + GEMM) | Recovery DMA (KiB) | Fault dispatch to fence (µs) | Fence to store dispatch (µs) | Workload time (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| `healthy` | 0 + 0 | 0 | — | — | 307.888 |
| `copy` | 6 + 2 | 276 | 5600.168 | 358.820 | 6103.804 |
| `forward` | 4 + 2 | 148 | 5600.168 | 281.260 | 6028.092 |
| `after_copy` | 6 + 2 | 276 | 5715.612 | 358.736 | 6219.388 |
| `after_forward` | 4 + 2 | 148 | 5714.828 | 281.204 | 6142.892 |
| `second` | 3 + 1 | 84 | 5600.168 | 109.676 | 5983.684 |

Keeping the 64 KiB D1 on cluster 1 eliminates its return trip and subsequent fetch. It saves 128 KiB and about 77.5 µs after fencing for either injection point. A second-GEMM fault transfers D1 (64 KiB), B2 (4 KiB) and D2 (16 KiB) and commits only GID 4.
