// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

#include "bingo_hw_heartbeat.h"
#include "bingo_gemm_recovery_defs.h"
#if BINGO_TEST_CFG
#include "bingo_test_cfg.h"
#endif

#define BINGO_RET_SUCC 0
#define BINGO_RET_EXIT 1
#define BINGO_RET_FAIL 2

#include "bingo_sdc_inject.h"

#if BINGO_GEMM_NODE_RECOVERY
#include <stddef.h>
#include "../../../host/runtime/libbingo/include/libbingo/device_kernel_args.h"
#include "gemm_shapes.h"
#endif

//================================================================================
// Debug
//================================================================================

#ifdef BINGO_DEBUG_LEVEL
#define _BINGO_PRINTF(...)             \
    if (1) {                        \
        printf_safe("[Bingo Dev] "__VA_ARGS__); \
    }
#define BINGO_PRINTF(d, ...)        \
    if (BINGO_DEBUG_LEVEL >= d) {   \
        _BINGO_PRINTF(__VA_ARGS__); \
    }
#else
#define BINGO_PRINTF(d, ...)
#endif

inline bingo_sw_offload_unit_t *get_bingo_sw_offload_unit() {
    return (bingo_sw_offload_unit_t *)&(cls()->bingo_sw_offload_unit);
}

inline bingo_hw_offload_unit_t *get_bingo_hw_offload_unit() {
    return (bingo_hw_offload_unit_t *)&(cls()->bingo_hw_offload_unit);
}

//================================================================================
// Data
//================================================================================
/**
 * @brief Pointer to the snax kernel table
 *
 */
extern uint32_t __snax_symtab_start;
extern uint32_t __snax_symtab_end;

//================================================================================
// Functions
//================================================================================

inline void bingo_sw_offload_wait_worker_wfi() {
    uint32_t scratch = get_bingo_sw_offload_unit()->workers_in_loop;
    while (__atomic_load_n(&get_bingo_sw_offload_unit()->workers_wfi, __ATOMIC_RELAXED) != scratch)
        ;
}

inline void bingo_sw_offload_wake_workers(){
    // Guard to wake only if all workers are wfi
    bingo_sw_offload_wait_worker_wfi();
    // Wake the cluster cores. We do this with cluster relative hart IDs and do
    // not wake the last hart since this is the main thread
    uint32_t numcores = snrt_cluster_core_num();
    // (1 << numcores) - 1 will  create a bitmask with all bits set to 1
    // e.g. 4 cores will be (1<<4)-1 = 0b1111
    // We clear the MSB by ~(1 << (numcores-1)) to not wake the manager core
    // e.g. 4 cores will be ~(1 << (4-1)) = 0b0111
    snrt_int_cluster_set((~(1 << (numcores-1))) & ((1 << numcores) - 1));
}

inline void bingo_sw_offload_worker_wfi(uint32_t cluster_core_idx) {
    __atomic_add_fetch(&get_bingo_sw_offload_unit()->workers_wfi, 1, __ATOMIC_RELAXED);
    snrt_wfi();
    snrt_int_cluster_clr(1 << cluster_core_idx);
    __atomic_add_fetch(&get_bingo_sw_offload_unit()->workers_wfi, -1, __ATOMIC_RELAXED);
}


/**
 * @brief Debugging info to printf
 * @details
 */
inline void bingo_sw_offload_print_status() {
    BINGO_PRINTF(1, "workers_in_loop=%d\n", get_bingo_sw_offload_unit()->workers_in_loop);
}

/**
 * Getters
 */
inline uint32_t bingo_sw_offload_get_workers_in_loop() {
    return __atomic_load_n(&get_bingo_sw_offload_unit()->workers_in_loop, __ATOMIC_RELAXED);
}
inline uint32_t bingo_sw_offload_get_workers_in_wfi() {
    return __atomic_load_n(&get_bingo_sw_offload_unit()->workers_wfi, __ATOMIC_RELAXED);
}


/**
 * @brief Initialize the bingo offload unit
 */
inline void bingo_sw_offload_init() {
    // Initialize the offload manager
    // This will let the dm to manage the offload
    if (snrt_is_dm_core()) {
        snrt_memset((void *)get_bingo_sw_offload_unit(), 0, sizeof(bingo_sw_offload_unit_t));
    }
    // Make sure the bingo offload unit is reset by the DM core
    snrt_cluster_hw_barrier();
}

/**
 * @brief send all workers in loop to exit()
 * @param core_idx cluster-local core index
 */
inline void bingo_sw_offload_exit() {
    // make sure queue is empty
    // set exit flag and wake cores
    bingo_sw_offload_wait_worker_wfi();
    get_bingo_sw_offload_unit()->exit_flag = 1;
    bingo_sw_offload_wake_workers();
}

/**
 * @brief Enter the event unit loop, never exits
 *
 * @param cluster_core_idx cluster-local core index
 */
inline void bingo_sw_offload_event_loop(uint32_t cluster_core_idx) {
    // This function is called by the non-manager cores
    // count number of workers in loop
    __atomic_add_fetch(&get_bingo_sw_offload_unit()->workers_in_loop, 1, __ATOMIC_RELAXED);
    // Enable the interrupt for the core
    snrt_interrupt_enable(IRQ_M_CLUSTER);
    // Set the core to WFI
    
    while (1)
    {
        if (get_bingo_sw_offload_unit()->exit_flag) {
            // If exit flag is set, we stop the event loop
            snrt_interrupt_disable(IRQ_M_CLUSTER);
            break;
        }
        if (get_bingo_sw_offload_unit()->start_flag) {
            // If start flag is enabled, we execute the offload function
            get_bingo_sw_offload_unit()->offloadFn(get_bingo_sw_offload_unit()->offloadArgs);

        }
        // enter wait for interrupt
        __atomic_add_fetch(&get_bingo_sw_offload_unit()->fini_count, 1, __ATOMIC_RELAXED);
        bingo_sw_offload_worker_wfi(cluster_core_idx);
    }
}

/**
 * @brief Set function to execute by each cores
 * @details
 *
 * @param offloadFn pointer to worker function to be executed
 * @param offloadArg pointer to function arguments
 */
inline void bingo_sw_offload_dispatch(uint32_t (*offloadFn)(uint32_t), uint32_t offloadArgs) {
    // This function is called by the manager core to dispatch the offload
    // function to the workers
    uint32_t scratch;
    bingo_sw_offload_wait_worker_wfi();
    get_bingo_sw_offload_unit()->offloadFn = offloadFn;
    get_bingo_sw_offload_unit()->offloadArgs = offloadArgs;
    get_bingo_sw_offload_unit()->start_flag = 1;
    get_bingo_sw_offload_unit()->exit_flag = 0;
    get_bingo_sw_offload_unit()->fini_count = 0;
    // Wake up the workers ro run the offload function
    bingo_sw_offload_wake_workers();
    // When the workers are done, they will add the fini_count by 1 and set itself to wfi again

    // The Manager core will also execute the offload function
    offloadFn(offloadArgs);
    // When the Manager core is done, check the state of the fini_count
    // if other workers are not done, wait for them to finish
    while (__atomic_load_n(&get_bingo_sw_offload_unit()->fini_count, __ATOMIC_RELAXED) != bingo_sw_offload_get_workers_in_loop())
        ;
    // stop workers from re-executing the task
    get_bingo_sw_offload_unit()->start_flag = 0;
}

inline int32_t bingo_sw_offload_manager(){
    bingo_sw_offload_init();

    if(snrt_is_dm_core()) {
        // Wait for all cores to be ready
        while (bingo_sw_offload_get_workers_in_wfi() != (snrt_cluster_core_num() - 1)) {
            // Wait for all cores to be in WFI
        }
    } else {
        // We set other cores to WFI and wait for the manager to start
        bingo_sw_offload_event_loop(snrt_cluster_core_idx());
        return 0;
    }

    while(1){
        // (1) Wait for the offload trigger cmd == MBOX_DEVICE_START
        h2c_mailbox_read((uint32_t *)&(get_bingo_sw_offload_unit()->cmd));
        // printf("[Cluster %d] Received command: 0x%x\n", snrt_cluster_idx(), bingo_sw_offload_unit_ptr->cmd);
        if (MBOX_DEVICE_STOP == (get_bingo_sw_offload_unit()->cmd)) {
            // Got MBOX_DEVICE_STOP from host, stopping execution now.
            // Set the exit flag to stop the workers
            bingo_sw_offload_exit();
            break;
        } else if (MBOX_DEVICE_START != (get_bingo_sw_offload_unit()->cmd)) {
            // Got unexpected command 0x%x, stopping execution now.
            return -1;
        }
        // (2) The host sends the task id
        h2c_mailbox_read((uint32_t *)&(get_bingo_sw_offload_unit()->task_id));
        // printf("[Cluster %d] Received task id: 0x%x\n", snrt_cluster_idx(), get_bingo_sw_offload_unit()->task_id);
        // (3) The host sends through the mailbox the pointer to the function that should be executed on the accelerator.
        h2c_mailbox_read((uint32_t *)&(get_bingo_sw_offload_unit()->offloadFn));
        // printf("[Cluster %d] Received function pointer: 0x%x\n", snrt_cluster_idx(), (uint32_t)(get_bingo_sw_offload_unit()->offloadFn));
        // (4) The host sends through the mailbox the pointer to the arguments that should be used.
        h2c_mailbox_read((uint32_t *)&(get_bingo_sw_offload_unit()->offloadArgs));
        // printf("[Cluster %d] Received function args: 0x%x\n", snrt_cluster_idx(), get_bingo_sw_offload_unit()->offloadArgs);
        // Bookkeeping the start cycles
        get_bingo_sw_offload_unit()->start_cycles = snrt_mcycle();
        // (5) The manager core will execute the offload function
        bingo_sw_offload_dispatch(get_bingo_sw_offload_unit()->offloadFn, get_bingo_sw_offload_unit()->offloadArgs);
        // Bookkeeping the end cycles
        get_bingo_sw_offload_unit()->end_cycles = snrt_mcycle();
        // printf("[Cluster %d] Task %d finish with CC=%d \n", 
                // snrt_cluster_idx(),
                // get_bingo_sw_offload_unit()->task_id,
                // get_bingo_sw_offload_unit()->end_cycles-get_bingo_sw_offload_unit()->start_cycles);
        // (6) return the result through the mailbox to the host
        bingo_c2h_msg_fields_t c2h_msg;
        c2h_msg.cluster_id = snrt_cluster_idx();
        c2h_msg.flag = MBOX_DEVICE_DONE;
        c2h_msg.task_id = (uint16_t)get_bingo_sw_offload_unit()->task_id;
        c2h_msg.reserved = 0;
        c2h_mailbox_write(bingo_c2h_msg_encode(c2h_msg));
    }
    return 0;
}

// This is the bingo hw offload manager function
// It will be used together with the bingo hw manager at the Quad Ctrl
// By using the hw manager, the granularity of offloading is down to the core level
// So each core will run the following function

// Before running this device function, the host will write two ptrs to the SoC CTRL
// One is the ptr to the arg_list, another is the ptr to the fn_list
// In the beginning of the bingo_hw_offload_manager(), it will read these two ptrs and store them locally
// Later when the device core obtains the task_id, it will check the two lists to get the function ptr and arg ptr

inline uint32_t read_bingo_hw_manager_ready_queue(){
    uint32_t task_id;
    asm volatile("csrr %0, 0x5fe" : "=r"(task_id));
    // Add a dummy dependency to force the CPU to wait for the read to finish
    asm volatile("beq %0, %0, 1f; 1:" :: "r"(task_id));
    return task_id;
}

inline void write_bingo_hw_manager_done_queue(uint32_t task_id){
    asm volatile("csrw 0x5ff, %0" : : "r"(task_id));
}

// Watchdog heartbeat (see bingo_hw_heartbeat.h: a write to CSR 0x5fe on HeMAiA).
// Busy cores must pulse this periodically so the HW watchdog does not mark them
// dead_suspect. Idle cores need no beats (timer only runs while busy).
inline void write_bingo_hw_manager_heartbeat(uint32_t value){
    bingo_hw_manager_heartbeat(value);
}

// Fault injection for the watchdog tests, compiled out of a default build. Where
// the fault comes from:
//   BINGO_TEST_CFG 1    the T1 data at run time (bingo_test_cfg_t), handed to
//                       bingo_hw_offload_manager as arguments: fault_gid,
//                       fault_stall_cycles, fault_cluster / fault_core (UINT32_MAX:
//                       any), fault_pre_stall_cycles, fault_after_kernel; with
//                       BINGO_WD_LATE also fault_pre_stall_from, with BINGO_SDC the
//                       SDC fields, with BINGO_TASK_TIME fault_beat_period (a stall
//                       that keeps beating). BINGO_WD_FAULT2_GID adds a second
//                       fault fixed at compile time.
//   BINGO_WD_FAULT_GID  the BINGO_WD_FAULT_* macros, fixed at compile time
//   neither             no fault
// Either way the core that matches stalls before the kernel (or after it with
// fault_after_kernel / BINGO_WD_FAULT_AFTER_KERNEL) on the fault task, and for
// fault_pre_stall_cycles before each of its other tasks.
#if BINGO_TEST_CFG
inline void bingo_wd_fault_stall(uint32_t cycles){
    uint32_t start, now;
    asm volatile("csrr %0, mcycle" : "=r"(start));
    do {
        asm volatile("csrr %0, mcycle" : "=r"(now));
    } while (cycles == 0 || (now - start) < cycles);
}
#ifdef BINGO_TASK_TIME
// Test-only: a stall that keeps beating every PERIOD core cycles, as a core that
// polls an accelerator which never finishes (the wait loops of the DMA and GEMM
// kernels beat on every poll). Only a total-time budget (BINGO_WD_BUDGET) catches
// it. PERIOD 0: the silent stall above. CYCLES 0: forever.
inline void bingo_wd_fault_stall_beating(uint32_t cycles, uint32_t period){
    if (period == 0) {
        bingo_wd_fault_stall(cycles);
        return;
    }
    uint32_t start, last, now;
    asm volatile("csrr %0, mcycle" : "=r"(start));
    last = start;
    do {
        asm volatile("csrr %0, mcycle" : "=r"(now));
        if (now - last >= period) {
            write_bingo_hw_manager_heartbeat(1);
            last = now;
        }
    } while (cycles == 0 || (now - start) < cycles);
}
#define BINGO_TEST_FAULT_STALL(cycles) bingo_wd_fault_stall_beating(cycles, fault_beat_period)
#else
#define BINGO_TEST_FAULT_STALL(cycles) bingo_wd_fault_stall(cycles)
#endif
#else
#ifdef BINGO_WD_FAULT_GID
// Test-only fault injection for the bingo HW watchdog (compiled out unless
// BINGO_WD_FAULT_GID is defined): the core that receives global task
// BINGO_WD_FAULT_GID stalls for BINGO_WD_FAULT_STALL_CYCLES core cycles without
// any heartbeat before it runs the kernel normally. 0 = hang forever.
// BINGO_WD_FAULT_AFTER_KERNEL=1 instead stalls after the kernel has returned,
// before its ending heartbeat and done. The default remains the pre-kernel stall.
// BINGO_WD_FAULT_CLUSTER / BINGO_WD_FAULT_CORE (default -1: any) restrict the
// fault to one core, so a substitute that gets the task replayed runs it normally.
// BINGO_WD_FAULT_PRE_STALL_CYCLES (default 0) adds fault precursors: every
// other task of that core first stalls that many cycles, then runs normally.
#ifndef BINGO_WD_FAULT_STALL_CYCLES
#define BINGO_WD_FAULT_STALL_CYCLES 0
#endif
#ifndef BINGO_WD_FAULT_CLUSTER
#define BINGO_WD_FAULT_CLUSTER -1
#endif
#ifndef BINGO_WD_FAULT_CORE
#define BINGO_WD_FAULT_CORE -1
#endif
#ifndef BINGO_WD_FAULT_PRE_STALL_CYCLES
#define BINGO_WD_FAULT_PRE_STALL_CYCLES 0
#endif
#ifndef BINGO_WD_FAULT_AFTER_KERNEL
#define BINGO_WD_FAULT_AFTER_KERNEL 0
#endif
inline void bingo_wd_fault_stall(uint32_t cycles){
    uint32_t start, now;
    asm volatile("csrr %0, mcycle" : "=r"(start));
    do {
        asm volatile("csrr %0, mcycle" : "=r"(now));
    } while (cycles == 0 || (now - start) < cycles);
}
#endif
#endif

/**
 * @brief Initialize the bingo HW offload unit
 */
inline void bingo_hw_offload_init() {
    // Initialize the HW offload manager
    if (snrt_is_dm_core()) {
        // Now we can read the ptrs
        get_bingo_hw_offload_unit()->dev_arg_list_ptr = readw(quad_ctrl_arg_ptr_addr(snrt_cluster_idx()));
        get_bingo_hw_offload_unit()->dev_kernel_list_ptr = readw(quad_ctrl_kernel_ptr_addr(snrt_cluster_idx()));
        get_bingo_hw_offload_unit()->gid_to_dev_tid_list_ptr = readw(quad_ctrl_global_id_to_dev_id_addr(snrt_cluster_idx()));
#if BINGO_GEMM_NODE_RECOVERY
        {
            bingo_hw_offload_unit_t *u = get_bingo_hw_offload_unit();
            uint32_t pool_ptr = readw(quad_ctrl_bingo_gemm_pool_ptr_addr());
            uint32_t pool_cnt = readw(quad_ctrl_bingo_gemm_pool_cnt_addr());
            uint32_t cl = snrt_cluster_idx();
            if (pool_ptr != 0 && cl < pool_cnt) {
                const volatile bingo_gemm_rec_pool_t *p =
                    &((const volatile bingo_gemm_rec_pool_t *)(uintptr_t)pool_ptr)[cl];
                u->gemm_rec_act_buf[0] = p->act_buf[0];
                u->gemm_rec_act_buf[1] = p->act_buf[1];
                u->gemm_rec_b_buf      = p->b_buf;
                u->gemm_rec_act_size   = p->act_size;
                u->gemm_rec_b_size     = p->b_size;
            } else {
                u->gemm_rec_act_buf[0] = 0;
                u->gemm_rec_act_buf[1] = 0;
                u->gemm_rec_b_buf      = 0;
                u->gemm_rec_act_size   = 0;
                u->gemm_rec_b_size     = 0;
            }
            u->gemm_rec_a_idx         = 0;
            u->gemm_rec_d_idx         = 1;
            u->gemm_rec_res_home_addr = 0;
            u->gemm_rec_res_size      = 0;
            u->gemm_rec_res_idx       = 0;
            u->gemm_rec_res_dirty     = 0;
        }
#endif
        BINGO_PRINTF(1, "[Cluster %d Core %d]: HW offload unit initialized with arg ptr=0x%x, kernel ptr=0x%x, gid to dev tid ptr=0x%x\r\n",
               snrt_cluster_idx(), snrt_cluster_core_idx(),
               get_bingo_hw_offload_unit()->dev_arg_list_ptr,
               get_bingo_hw_offload_unit()->dev_kernel_list_ptr,
               get_bingo_hw_offload_unit()->gid_to_dev_tid_list_ptr);

    }
    // Make sure the bingo offload unit is reset by the DM core
    snrt_cluster_hw_barrier();
}

inline int32_t bingo_hw_offload_get_dev_task_id(uint32_t global_task_id){
    // Get the dev task id from the global task id
    return (int32_t)readw((uintptr_t)(get_bingo_hw_offload_unit()->gid_to_dev_tid_list_ptr + global_task_id * sizeof(uint32_t)));
}

inline uint32_t bingo_hw_offload_get_kernel_ptr(uint32_t dev_task_id){
    // Get the kernel ptr from the dev task id
    return readw((uintptr_t)(get_bingo_hw_offload_unit()->dev_kernel_list_ptr + dev_task_id * sizeof(uint32_t)));
}

inline uint32_t bingo_hw_offload_get_arg_ptr(uint32_t dev_task_id){
    // Get the arg ptr from the dev task id
    return readw((uintptr_t)(get_bingo_hw_offload_unit()->dev_arg_list_ptr + dev_task_id * sizeof(uint32_t))); 
}

#if BINGO_GEMM_NODE_RECOVERY
static inline void bingo_gemm_rec_dma_wait_all(void) {
#if defined(BINGO_TASK_TIME) || defined(BINGO_DMA_BEAT)
    register uint32_t busy asm("t0");
    do {
        bingo_hw_manager_heartbeat(1);
        // dmstati t0, 2 (status.busy)
        asm volatile(
            ".word (0b0000100 << 25) | \
                   (  0b00010 << 20) | \
                   (    0b000 << 12) | \
                   (      (5) <<  7) | \
                   (0b0101011 <<  0)   \n"
            : "=r"(busy));
    } while (busy);
#else
    snrt_dma_wait_all();
#endif
}

static inline uint32_t bingo_gemm_rec_operand_bytes(
    const __snax_bingo_kernel_gemm_full_args_t *a,
    uint32_t *a_bytes, uint32_t *b_bytes, uint32_t *d_bytes)
{
    if (!a || a->M == 0 || a->K == 0 || a->N == 0 ||
        a->array_shape_idx >= BINGO_NUM_ARRAY_SHAPES) {
        return 0;
    }
    const bingo_gemm_shape_params_t *sh = &bingo_gemm_shape_params[a->array_shape_idx];
    uint32_t a_elems = a->M * a->K * sh->meshRow * sh->tileSize;
    uint32_t b_elems = a->K * a->N * sh->tileSize * sh->meshCol;
    uint32_t d_elems = a->M * a->N * sh->meshRow * sh->meshCol;
    uint32_t d_elem_bytes = a->quantization_enable ? 1u :
                            (a->int32tofp16_enable ? 2u : 4u);
    *a_bytes = a->int4_a_enable ? (a_elems >> 1) : a_elems;
    *b_bytes = a->int4_b_enable ? (b_elems >> 1) : b_elems;
    *d_bytes = d_elems * d_elem_bytes;
    return 1;
}

static inline uint32_t bingo_gemm_recovery_exec(
    uint32_t phase, uint32_t skip_a, uint32_t fwd_out,
    uint32_t kernel_ptr, uint32_t arg_ptr)
{
    bingo_hw_offload_unit_t *u = get_bingo_hw_offload_unit();
    const __snax_bingo_kernel_gemm_full_args_t *orig =
        (const __snax_bingo_kernel_gemm_full_args_t *)(uintptr_t)arg_ptr;
    uint32_t a_bytes = 0, b_bytes = 0, d_bytes = 0;

    if (u->gemm_rec_act_buf[0] == 0 || u->gemm_rec_act_buf[1] == 0 || u->gemm_rec_b_buf == 0 ||
        !bingo_gemm_rec_operand_bytes(orig, &a_bytes, &b_bytes, &d_bytes)) {
        printf_safe("[Cluster %d Core %d]: Error! GEMM recovery pool/args invalid\r\n",
                    snrt_cluster_idx(), snrt_cluster_core_idx());
        return BINGO_RET_FAIL;
    }

    if (phase == BINGO_GEMM_REC_PHASE_COPY_A) {
        if (!snrt_is_dm_core()) return BINGO_RET_FAIL;
        if (a_bytes > u->gemm_rec_act_size || b_bytes > u->gemm_rec_b_size ||
            d_bytes > u->gemm_rec_act_size) {
            printf_safe("[Cluster %d Core %d]: Error! GEMM recovery scratch overflow (A=%u B=%u D=%u)\r\n",
                        snrt_cluster_idx(), snrt_cluster_core_idx(), a_bytes, b_bytes, d_bytes);
            return BINGO_RET_FAIL;
        }
        // Lazy writeback if a prior private intermediate from another chain/cluster
        // was left dirty in this cluster's scratch pool before eviction.
        if (u->gemm_rec_res_dirty && u->gemm_rec_res_home_addr != 0) {
            snrt_dma_start_1d_wideptr(
                chiplet_addr_transform((uint64_t)u->gemm_rec_res_home_addr),
                chiplet_addr_transform((uint64_t)u->gemm_rec_act_buf[u->gemm_rec_res_idx]),
                u->gemm_rec_res_size);
            bingo_gemm_rec_dma_wait_all();
            u->gemm_rec_res_dirty = 0;
        }
        u->gemm_rec_a_idx = 0;
        u->gemm_rec_d_idx = 1;
        snrt_dma_start_1d_wideptr(
            chiplet_addr_transform((uint64_t)u->gemm_rec_act_buf[0]),
            chiplet_addr_transform((uint64_t)orig->input_A_addr),
            a_bytes);
        bingo_gemm_rec_dma_wait_all();
        return BINGO_RET_SUCC;
    }

    if (phase == BINGO_GEMM_REC_PHASE_COPY_B) {
        if (!snrt_is_dm_core()) return BINGO_RET_FAIL;
        if (skip_a) {
            if (u->gemm_rec_res_home_addr != orig->input_A_addr ||
                u->gemm_rec_res_size < a_bytes ||
                b_bytes > u->gemm_rec_b_size || d_bytes > u->gemm_rec_act_size) {
                printf_safe("[Cluster %d Core %d]: Error! GEMM recovery resident mismatch (have=0x%x want=0x%x)\r\n",
                            snrt_cluster_idx(), snrt_cluster_core_idx(),
                            u->gemm_rec_res_home_addr, orig->input_A_addr);
                return BINGO_RET_FAIL;
            }
            u->gemm_rec_a_idx = u->gemm_rec_res_idx;
            u->gemm_rec_d_idx = 1u - u->gemm_rec_res_idx;
        }
        snrt_dma_start_1d_wideptr(
            chiplet_addr_transform((uint64_t)u->gemm_rec_b_buf),
            chiplet_addr_transform((uint64_t)orig->input_B_addr),
            b_bytes);
        bingo_gemm_rec_dma_wait_all();
        return BINGO_RET_SUCC;
    }

    if (phase == BINGO_GEMM_REC_PHASE_COMPUTE) {
        __snax_bingo_kernel_gemm_full_args_t local_args;
        {
            const uint32_t *src = (const uint32_t *)(const void *)orig;
            volatile uint32_t *dst = (volatile uint32_t *)(void *)&local_args;
            for (uint32_t i = 0; i < (uint32_t)(sizeof(local_args) / sizeof(uint32_t)); ++i) {
                dst[i] = src[i];
            }
        }
        local_args.input_A_addr  = u->gemm_rec_act_buf[u->gemm_rec_a_idx];
        local_args.input_B_addr  = u->gemm_rec_b_buf;
        local_args.output_D_addr = u->gemm_rec_act_buf[u->gemm_rec_d_idx];
        uint32_t ret = ((uint32_t (*)(uint32_t))kernel_ptr)((uint32_t)(uintptr_t)&local_args);
        if (ret == BINGO_RET_SUCC) {
            u->gemm_rec_res_home_addr = orig->output_D_addr;
            u->gemm_rec_res_size      = d_bytes;
            u->gemm_rec_res_idx       = u->gemm_rec_d_idx;
            u->gemm_rec_res_dirty     = fwd_out ? 1u : 0u;
        }
        return ret;
    }

    if (phase == BINGO_GEMM_REC_PHASE_COPY_D) {
        if (!snrt_is_dm_core()) return BINGO_RET_FAIL;
        snrt_dma_start_1d_wideptr(
            chiplet_addr_transform((uint64_t)orig->output_D_addr),
            chiplet_addr_transform((uint64_t)u->gemm_rec_act_buf[u->gemm_rec_d_idx]),
            d_bytes);
        bingo_gemm_rec_dma_wait_all();
        u->gemm_rec_res_dirty = 0;
        return BINGO_RET_SUCC;
    }

    return BINGO_RET_FAIL;
}
#endif

#if BINGO_TEST_CFG
inline int32_t bingo_hw_offload_manager(uint32_t fault_gid, uint32_t fault_stall_cycles,
        uint32_t fault_cluster, uint32_t fault_core, uint32_t fault_pre_stall_cycles,
        uint32_t fault_after_kernel
#ifdef BINGO_WD_LATE
        , uint32_t fault_pre_stall_from
#endif
#ifdef BINGO_SDC
        , const volatile bingo_test_cfg_t *sdc_cfg
#endif
#ifdef BINGO_TASK_TIME
        , uint32_t fault_beat_period
#endif
        ){
#else
inline int32_t bingo_hw_offload_manager(){
#endif
    // Step 1: Get the arg_list and fn_list ptrs from the quad ctrl CFG
    uint32_t cur_arg_ptr;
    uint32_t cur_kernel_ptr;
    uint32_t raw_ready_word;
    uint32_t cur_global_task_id;
    int32_t cur_dev_task_id;
    uint32_t kernel_return_value;
    uint32_t err = 0;
    bingo_hw_offload_init();
    while(1){
        // Step 2: Reading the Ready Queue to get the task id
        // Using CSR to read the ready queue
        // 1. Blocking read
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_GET_READY_START);
        raw_ready_word = read_bingo_hw_manager_ready_queue();
        cur_global_task_id = raw_ready_word & BINGO_READY_TASK_ID_MASK;
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_GET_READY_END);

        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_PREP_START);
        // 2. Then we get the dev task id from the global task id
        cur_dev_task_id = bingo_hw_offload_get_dev_task_id(cur_global_task_id);
        if (cur_dev_task_id == -1){
            BINGO_PRINTF(2, "[Cluster %d Core %d]: Error: Invalid dev task id for global task id %d\r\n",
               snrt_cluster_idx(), snrt_cluster_core_idx(),
               cur_global_task_id);
            err=1;
            break;
        }
        cur_arg_ptr = bingo_hw_offload_get_arg_ptr(cur_dev_task_id);
        cur_kernel_ptr = bingo_hw_offload_get_kernel_ptr(cur_dev_task_id);
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_PREP_END);

        BINGO_PRINTF(1, "[Cluster %d Core %d]: Task %d Info: Dev tid=%d, arg ptr=0x%x, kernel ptr=0x%x\r\n",
               snrt_cluster_idx(), snrt_cluster_core_idx(),
               cur_global_task_id,
               cur_dev_task_id,
               cur_arg_ptr,
               cur_kernel_ptr);
        BINGO_PRINTF(2, "[Cluster %d Core %d]: Task %d Info: Running Dev Kernel ...\r\n",
               snrt_cluster_idx(),
               snrt_cluster_core_idx(),
               cur_global_task_id);
        // 3. Execute the function
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_RUN_KERNEL_START);
#if BINGO_GEMM_NODE_RECOVERY
        if (raw_ready_word & BINGO_READY_GEMM_REC_EN) {
            uint32_t rec_phase = (raw_ready_word >> BINGO_READY_GEMM_REC_PHASE_SHIFT) &
                                 BINGO_READY_GEMM_REC_PHASE_MASK;
            uint32_t rec_skip_a = (raw_ready_word & BINGO_READY_GEMM_REC_SKIP_A) != 0;
            uint32_t rec_fwd_out = (raw_ready_word & BINGO_READY_GEMM_REC_FWD_OUT) != 0;
            write_bingo_hw_manager_heartbeat(1);
            kernel_return_value = bingo_gemm_recovery_exec(
                rec_phase, rec_skip_a, rec_fwd_out, cur_kernel_ptr, cur_arg_ptr);
            write_bingo_hw_manager_heartbeat(1);
            asm volatile("fence rw, rw" ::: "memory");
        } else
#endif
        {
#if BINGO_TEST_CFG
        if ((fault_cluster == UINT32_MAX || snrt_cluster_idx() == fault_cluster) &&
            (fault_core == UINT32_MAX || snrt_cluster_core_idx() == fault_core)) {
            if (cur_global_task_id == fault_gid) {
                if (!fault_after_kernel) BINGO_TEST_FAULT_STALL(fault_stall_cycles);
            } else if (fault_pre_stall_cycles != 0
#ifdef BINGO_WD_LATE
                       && cur_global_task_id >= fault_pre_stall_from
#endif
            ) {
                BINGO_TEST_FAULT_STALL(fault_pre_stall_cycles);
            }
        }
#ifdef BINGO_WD_FAULT2_GID
        // Test-only second fault, fixed at compile time (the test configuration
        // holds one): global task BINGO_WD_FAULT2_GID hangs when it runs on core
        // BINGO_WD_FAULT2_CORE of cluster BINGO_WD_FAULT2_CLUSTER, e.g. on the
        // substitute that took over the first victim's tasks. Elsewhere the task
        // runs normally, so the same image serves the one-fault and the healthy runs.
        if (snrt_cluster_idx() == (uint32_t)BINGO_WD_FAULT2_CLUSTER &&
            snrt_cluster_core_idx() == (uint32_t)BINGO_WD_FAULT2_CORE &&
            cur_global_task_id == (uint32_t)BINGO_WD_FAULT2_GID) {
            bingo_wd_fault_stall(0);
        }
#endif
#else
#ifdef BINGO_WD_FAULT_GID
        if (((BINGO_WD_FAULT_CLUSTER < 0) || (snrt_cluster_idx() == (uint32_t)BINGO_WD_FAULT_CLUSTER)) &&
            ((BINGO_WD_FAULT_CORE < 0) || (snrt_cluster_core_idx() == (uint32_t)BINGO_WD_FAULT_CORE))) {
            if (cur_global_task_id == BINGO_WD_FAULT_GID) {
#if !BINGO_WD_FAULT_AFTER_KERNEL
                bingo_wd_fault_stall(BINGO_WD_FAULT_STALL_CYCLES);
#endif
            } else if (BINGO_WD_FAULT_PRE_STALL_CYCLES != 0) {
                bingo_wd_fault_stall(BINGO_WD_FAULT_PRE_STALL_CYCLES);
            }
        }
#endif
#endif
        // Start-of-task beat: reset watchdog after dispatch into ready queue.
        write_bingo_hw_manager_heartbeat(1);
        kernel_return_value = ((uint32_t (*)(uint32_t))cur_kernel_ptr)(cur_arg_ptr);
#if defined(BINGO_SDC) && BINGO_TEST_CFG
        if (kernel_return_value == BINGO_RET_SUCC) {
            bingo_sdc_inject(cur_global_task_id, cur_kernel_ptr, cur_arg_ptr, sdc_cfg);
        }
#endif
#if BINGO_TEST_CFG
        if (fault_after_kernel &&
            (fault_cluster == UINT32_MAX || snrt_cluster_idx() == fault_cluster) &&
            (fault_core == UINT32_MAX || snrt_cluster_core_idx() == fault_core) &&
            cur_global_task_id == fault_gid) {
            BINGO_TEST_FAULT_STALL(fault_stall_cycles);
        }
#else
#if defined(BINGO_WD_FAULT_GID) && BINGO_WD_FAULT_AFTER_KERNEL
        if (((BINGO_WD_FAULT_CLUSTER < 0) || (snrt_cluster_idx() == (uint32_t)BINGO_WD_FAULT_CLUSTER)) &&
            ((BINGO_WD_FAULT_CORE < 0) || (snrt_cluster_core_idx() == (uint32_t)BINGO_WD_FAULT_CORE)) &&
            cur_global_task_id == BINGO_WD_FAULT_GID) {
            bingo_wd_fault_stall(BINGO_WD_FAULT_STALL_CYCLES);
        }
#endif
#endif
        // End-of-task beat before done (covers kernels that never poll in a wait loop).
        write_bingo_hw_manager_heartbeat(1);
        }
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_RUN_KERNEL_END);

        // 4. Write the Done queue to notify the bingo hw scheduler
        BINGO_TRACE_MARKER(BINGO_TRACE_MGR_WRITE_DONE_START);
        if (kernel_return_value == BINGO_RET_SUCC){
            BINGO_PRINTF(2, "[Cluster %d Core %d]: Task %d Info: Succ!\r\n",
                   snrt_cluster_idx(),
                   snrt_cluster_core_idx(),
                   cur_global_task_id);
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            BINGO_TRACE_MARKER(BINGO_TRACE_MGR_WRITE_DONE_END);
            // THen keep reading the next ready task id
        } else if (kernel_return_value == BINGO_RET_EXIT){
            // Exit signal received from the kernel
            // There will be special kernel to return a 1 to exit the hw offload manager
            // Access the clint mutex to printf the error message
            BINGO_PRINTF(2, "[Cluster %d Core %d]: Task %d Info: Exiting ...\r\n",
                   snrt_cluster_idx(),
                   snrt_cluster_core_idx(),
                   cur_global_task_id);
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            BINGO_TRACE_MARKER(BINGO_TRACE_MGR_WRITE_DONE_END);
            // Taken-over exits return SUCC and keep polling, so only a real
            // exit reports that this physical core is now idle.
            write_bingo_hw_manager_heartbeat(BINGO_HW_HEARTBEAT_EXIT);
            break;
        } else if (kernel_return_value == BINGO_RET_FAIL){
            // Other error code
            err = kernel_return_value;
            // Access the clint mutex to printf the error message
            BINGO_PRINTF(1, "[Cluster %d Core %d]: Task %d Error: Error!!!, error code=%d\r\n",
                   snrt_cluster_idx(),
                   snrt_cluster_core_idx(),
                   cur_global_task_id,
                   kernel_return_value);
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            BINGO_TRACE_MARKER(BINGO_TRACE_MGR_WRITE_DONE_END);
            break;
        } else {
            // Unknown error code
            err = kernel_return_value;
            // Access the clint mutex to printf the error message
            BINGO_PRINTF(1, "[Cluster %d Core %d]: Task %d Error: Unknown return code=%d\r\n",
                   snrt_cluster_idx(),
                   snrt_cluster_core_idx(),
                   cur_global_task_id,
                   kernel_return_value);
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            BINGO_TRACE_MARKER(BINGO_TRACE_MGR_WRITE_DONE_END);
            break;
        }
    }
    return err;
}

inline int32_t bingo_offload_manager(){
    // First wait for the host to finish init
    while(readw(quad_ctrl_host_init_done_addr()) == 0){
            // wait for the host to finish init
    }
    // Determine whether to use SW offload or HW offload
    // we use the 4th scratch register to indicate the offload type
    // SW offload = 1
    // HW offload = 2
    uint32_t offload_type = readw(soc_ctrl_kernel_tab_scratch_addr(3));
#if BINGO_TEST_CFG
    const volatile bingo_test_cfg_t *cfg =
        (const volatile bingo_test_cfg_t *)(uintptr_t)readw(soc_ctrl_scratch_addr(3));
    uint32_t fault_gid = cfg->fault_gid;
    uint32_t fault_stall_cycles = cfg->fault_stall_cycles;
    uint32_t fault_cluster = cfg->fault_cluster;
    uint32_t fault_core = cfg->fault_core;
    uint32_t fault_pre_stall_cycles = cfg->fault_pre_stall_cycles;
    uint32_t fault_after_kernel = cfg->fault_after_kernel;
#ifdef BINGO_WD_LATE
    uint32_t fault_pre_stall_from = cfg->fault_pre_stall_from;
#endif
#ifdef BINGO_TASK_TIME
    uint32_t fault_beat_period = cfg->fault_beat_period;
#endif
#endif

    if (offload_type == 1){
        // Software offload
        return bingo_sw_offload_manager();
    } else if (offload_type == 2){
        // Hardware offload
#if BINGO_TEST_CFG
        return bingo_hw_offload_manager(fault_gid, fault_stall_cycles, fault_cluster,
            fault_core, fault_pre_stall_cycles, fault_after_kernel
#ifdef BINGO_WD_LATE
            , fault_pre_stall_from
#endif
#ifdef BINGO_SDC
            , cfg
#endif
#ifdef BINGO_TASK_TIME
            , fault_beat_period
#endif
            );
#else
        return bingo_hw_offload_manager();
#endif
    } else {
        // Invalid offload type
        printf_safe("[Cluster %d] Error: Invalid offload type %d\r\n", snrt_cluster_idx(), offload_type);
        return -1;
    }
}