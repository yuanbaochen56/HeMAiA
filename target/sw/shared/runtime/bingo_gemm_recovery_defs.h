// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Shared ABI between the Bingo HW manager, host runtime, and device runtime
// for scalable hardware GEMM node recovery (Scheme 1).

#pragma once

#include <stdint.h>

// Ready-queue 32-bit word layout (matches bingo_hw_manager_pkg::gemm_rec_meta_t):
//   [11:0]  task_id  : original parent global task ID (normal tasks have [31:12] == 0)
//   [12]    en       : 1 = GEMM recovery child phase, 0 = normal task
//   [14:13] phase    : 0 = CopyA, 1 = CopyB, 2 = Compute, 3 = CopyD
//   [15]    skip_a   : 1 = CopyA skipped; CopyB reuses resident D as A
//   [16]    fwd_out  : 1 = CopyD skipped; Compute marks resident D dirty
#define BINGO_READY_TASK_ID_MASK         0x00000FFFu
#define BINGO_READY_GEMM_REC_EN          (1u << 12)
#define BINGO_READY_GEMM_REC_PHASE_SHIFT 13u
#define BINGO_READY_GEMM_REC_PHASE_MASK  0x3u
#define BINGO_READY_GEMM_REC_SKIP_A      (1u << 15)
#define BINGO_READY_GEMM_REC_FWD_OUT     (1u << 16)

#define BINGO_GEMM_REC_PHASE_COPY_A      0u
#define BINGO_GEMM_REC_PHASE_COPY_B      1u
#define BINGO_GEMM_REC_PHASE_COMPUTE     2u
#define BINGO_GEMM_REC_PHASE_COPY_D      3u

// Per-cluster fixed O(1) L1 scratch pool descriptor allocated by the host and
// passed to the clusters via BINGO_GEMM_POOL_PTR (pointer) and BINGO_GEMM_POOL_CNT
// (cluster count).
typedef struct {
    uint32_t act_buf[2]; // Two ping-pong L1 scratch buffers (each >= max(A, D))
    uint32_t b_buf;      // Weight B L1 scratch buffer (>= max(B))
    uint32_t act_size;   // Capacity of each act_buf in bytes
    uint32_t b_size;     // Capacity of b_buf in bytes
} bingo_gemm_rec_pool_t;
