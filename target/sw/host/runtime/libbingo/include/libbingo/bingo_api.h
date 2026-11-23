// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

// The bingo host-side runtime API
// Mainly three parts:
// 1) Memory allocation (L2 and L3)
// 2) Mailbox communication
// 3) Task management

#pragma once

#include <stdint.h>
#include <stdbool.h>
// Memory allocators
#include "allocators.h"
// HW mailbox
#include "mailbox.h"
// Chip id
#include "chip_id.h"
// Bingo utils
#include "bingo_utils.h"
// Generic I/O
#include "io.h"
// printf
#include "uart.h"
// Occamy
#include "occamy.h"
// Heterogeneous runtime
#include "heterogeneous_runtime.h"
// kernel args
#include "device_kernel_args.h"
#include "host_kernel_args.h"
// Perf Tracing
#include "perf_tracing.h"
// DMA
#include "sys_dma.h"

#define HOST_SLEEP_CYCLES 100
#define MAX_SUCCESSORS 8                 // Maximum number of (local) successor tasks tracked directly
#define BINGO_MAX_REMOTE_SUCC 8          // Maximum number of remote successors (fan-out messages)

// Device control commands
#define MBOX_DEVICE_READY (0x01U)
#define MBOX_DEVICE_START (0x02U)
#define MBOX_DEVICE_BUSY (0x03U)
#define MBOX_DEVICE_DONE (0x04U)
#define MBOX_DEVICE_STOP (0x0FU)

// Return codes for hw-bingo tasks
#define BINGO_RET_SUCC 0
#define BINGO_RET_EXIT 1
#define BINGO_RET_FAIL 2

#ifdef BINGO_DEBUG_LEVEL
#define _BINGO_PRINTF(...)             \
    if (1) {                        \
        printf_safe("[Bingo Host] "__VA_ARGS__); \
    }
#define BINGO_PRINTF(d, ...)        \
    if (BINGO_DEBUG_LEVEL >= d) {   \
        _BINGO_PRINTF(__VA_ARGS__); \
    }
#else
#define BINGO_PRINTF(d, ...)
#endif

#ifdef OFFLOAD_BINGO_HW_DEBUG
#define OFFLOAD_BINGO_HW_DEBUG_PRINT_SAFE(...) printf_safe(__VA_ARGS__)
#else
#define OFFLOAD_BINGO_HW_DEBUG_PRINT_SAFE(...)
#endif


///////////////////////////////
///// Data Structure      /////
///////////////////////////////

//////////////////////////////////
// The BINGO SW TASk Descriptor///
//////////////////////////////////
// The task is running on the cluster
// Forward declaration for remote successor struct (defined below)
struct bingo_remote_succ;

// Distributed runtime task descriptor. Carries the task's identity and execution
// info plus explicit local/remote dependency tracking, which decentralized
// scheduling needs.
typedef struct task {
  // ---- Identity & user-specified execution info ----
  uint16_t task_id;             // Globally unique task id (stable across chips)
  uint32_t fn_ptr;              // Device-visible function pointer (kept 32-bit: device address space)
  uint32_t args_ptr;            // Pointer to argument struct in device-visible memory
  uint8_t  assigned_chip_id;    // Target chip for execution
  uint8_t  assigned_cluster_id; // Optional intra-chip cluster / core group

  // ---- Dependency bookkeeping (decentralized) ----

  // Initial counts (for debugging / reset) and live remaining counters for local and remote predecessors.
  uint8_t  local_pred_initial;      // Number of predecessors that reside on the same chip
  uint8_t  local_pred_remaining;    // Remaining local predecessors (decremented by local completions)
  uint8_t  remote_pred_initial;     // Number of predecessors that reside on other chips
  uint8_t  remote_pred_remaining;   // Remaining remote predecessors (decremented by mailbox notifications)

  // ---- Successor fan-out (LOCAL) ----
  uint8_t  num_local_successors;           // Number of local successor tasks in 'local_successors'
  struct task *local_successors[MAX_SUCCESSORS]; // Direct pointers to local successors (fast in-process decrement)

  // ---- Successor fan-out (REMOTE) ----
  uint8_t  num_remote_successors;   // Number of remote successors in 'remote_successors'
  struct bingo_remote_succ {
    uint8_t  chip_id;               // Destination chip id
    uint16_t task_id;               // Remote task id (no pointer available cross-process)
  } remote_successors[BINGO_MAX_REMOTE_SUCC];

  // ---- Runtime state flags ----
  bool offloaded;                   // Task has been submitted to device on its assigned chip
  bool completed;                   // Device signalled completion locally
  bool enqueued_ready;              // Placed into ready queue (prevents double insertion)
  bool completion_notified;         // Remote completion notification already broadcast (only once)

  // ---- Optional diagnostics / profiling ----
  uint32_t debug_seq_issue;         // Sequence number when issued (monotonic per chip)
  uint32_t debug_seq_complete;      // Sequence number when completed
} bingo_task_t;



// ---------------------------------------------------------------
// Intra-chip (C2H) mailbox message format (32-bit) from cluster to host
// ---------------------------------------------------------------
// Unified with inter-chip style: provide encode/decode helpers instead of C bitfields
// to avoid implementation-defined layout/packing.
// Layout (MSB -> LSB):
//  [31:28]  reserved (future use: version, severity, etc.)
//  [27:12]  task_id   (16 bits)
//  [11:4]   cluster_id (8 bits)
//  [3:0]    flag (4 bits) -> uses MBOX_DEVICE_* constants (fits in 4 bits)
// A single 32-bit word is enough for most events. Extra payload (e.g., kernel cycles)
// follows in subsequent words when the flag semantics require it (e.g., DONE => next
// word = kernel cycles). This mirrors the pattern already used but formalizes the first
// word structure.

#define BINGO_C2H_FLAG_MASK        0xFu
#define BINGO_C2H_CLUSTER_MASK     0xFFu
#define BINGO_C2H_TASK_MASK        0xFFFFu
#define BINGO_C2H_FLAG_SHIFT       0
#define BINGO_C2H_CLUSTER_SHIFT    4
#define BINGO_C2H_TASK_SHIFT       12
#define BINGO_C2H_RESERVED_SHIFT   28

typedef struct {
  uint16_t task_id;   // 16-bit task identifier
  uint8_t  cluster_id;// Source cluster id
  uint8_t  flag;      // Lower 4 bits meaningful (MBOX_DEVICE_*)
  uint8_t  reserved;  // Upper 4 bits of the original packed word (kept for future)
} bingo_c2h_msg_fields_t;

static inline uint32_t bingo_c2h_msg_encode(bingo_c2h_msg_fields_t f) {
  return ((uint32_t)(f.reserved & 0xF)    << BINGO_C2H_RESERVED_SHIFT) |
         ((uint32_t)(f.task_id  & BINGO_C2H_TASK_MASK)    << BINGO_C2H_TASK_SHIFT) |
         ((uint32_t)(f.cluster_id & BINGO_C2H_CLUSTER_MASK) << BINGO_C2H_CLUSTER_SHIFT) |
         ((uint32_t)(f.flag & BINGO_C2H_FLAG_MASK) << BINGO_C2H_FLAG_SHIFT);
}

static inline bingo_c2h_msg_fields_t bingo_c2h_msg_decode(uint32_t w) {
  bingo_c2h_msg_fields_t f;
  f.flag       = (uint8_t)((w >> BINGO_C2H_FLAG_SHIFT) & BINGO_C2H_FLAG_MASK);
  f.cluster_id = (uint8_t)((w >> BINGO_C2H_CLUSTER_SHIFT) & BINGO_C2H_CLUSTER_MASK);
  f.task_id    = (uint16_t)((w >> BINGO_C2H_TASK_SHIFT) & BINGO_C2H_TASK_MASK);
  f.reserved   = (uint8_t)((w >> BINGO_C2H_RESERVED_SHIFT) & 0xF);
  return f;
}


// ------------------------------
// Inter-chip mailbox message format (64-bit)
// ------------------------------
// We encode control information into a single 64-bit dword for efficient mailbox usage.
// Layout (MSB -> LSB):
//  [63:56] message type
//  [55:48] source chip id
//  [47:16] sequence (optional tracing / wrap-around) OR reserved (can be zero)
//  [15:0]  payload (task id or other type-specific data)
// Rationale: keeps task id as full 32-bit field (scales to large DAGs) while providing
// compact type + origin metadata; allows simple mask/shift ops (no branching) and
// future extensibility via sequence for ordering / debugging.

typedef enum {
  BINGO_MSG_TASK_COMPLETE = 0x01,  // Payload = completed task id
  BINGO_MSG_TASK_READY    = 0x02,  // (Optional future) Payload = task id becoming ready remotely
  BINGO_MSG_HEARTBEAT     = 0x7E,  // Liveness / watchdog
  BINGO_MSG_DIAG          = 0x7F   // Diagnostic / test message
} bingo_msg_type_t;

typedef struct {
  uint8_t  type;       // bingo_msg_type_t
  uint8_t  src_chip;   // Originating chip id
  uint32_t seq;        // Sequence (debug / ordering) - wrap allowed
  uint16_t payload;    // Task id or type-specific value
} bingo_msg_fields_t;

// Pack fields into 64-bit word
static inline uint64_t bingo_msg_encode(bingo_msg_fields_t f) {
  return ((uint64_t)f.type     << 56) |
         ((uint64_t)f.src_chip << 48) |
         ((uint64_t)f.seq      << 16) |
         ((uint64_t)f.payload);
}

// Unpack 64-bit word into structured fields
static inline bingo_msg_fields_t bingo_msg_decode(uint64_t w) {
  bingo_msg_fields_t f;
  f.type     = (uint8_t)(w >> 56);
  f.src_chip = (uint8_t)(w >> 48);
  f.seq      = (uint32_t)(w >> 16);
  f.payload  = (uint16_t)(w & 0xFFFFu);
  return f;
}

// ------------------------------
// Per-chip scheduler runtime state (host-side)
// ------------------------------
// Maintains ready queue and accounting; declared here for visibility to tests / tools.
typedef struct {
  uint8_t  chip_id;          // This scheduler's chip
  uint16_t ready_cap;        // Capacity of ring buffer (power-of-two recommended)
  uint16_t ready_mask;       // Mask for fast modulo (ready_cap - 1) when power-of-two
  uint16_t ready_head;       // Dequeue index
  uint16_t ready_tail;       // Enqueue index
  bingo_task_t **ready_ring; // Array of task pointers (allocated at init)
  uint32_t inflight;         // Tasks currently offloaded and not yet completed
  uint32_t completed;        // Cumulative completions (local)
  uint64_t tx_msgs;          // Messages transmitted
  uint64_t rx_msgs;          // Messages received
  uint32_t seq_counter;      // Monotonic sequence for message stamping
} bingo_chip_sched_t;

//////////////////////////////////////
// BINGO HW Manager Task Descriptor //
//////////////////////////////////////

typedef struct hw_manager_task {
    uint8_t  task_type;            // 2-bit: 0=Normal, 1=Dummy, 2=Gating, 3=Normal, replay forbidden
    uint16_t task_id;              // Task ID
    uint8_t  assigned_chiplet_id;  // Target chiplet for execution
    uint8_t  assigned_cluster_id;  // Target cluster for execution
    uint8_t  assigned_core_id;     // Target core for execution
    bool     dep_check_enabled;    // Whether dependency checking is enabled
    uint8_t  dep_check_code;       // Dependency check code
    uint8_t  dep_check_tag;        // Per-edge identity tag this check expects (EnableTaggedDeps)
    bool     dep_set_enabled;      // Whether dependency setting is enabled
    bool     dep_set_all_chiplet;  // Whether to set dependency on all chiplets
    uint8_t  dep_set_code;         // Dependency set code
    uint8_t  dep_set_tag;          // Per-edge identity tag this set carries (EnableTaggedDeps)
    uint8_t  dep_set_chiplet_id;   // Chiplet ID to set dependency
    uint8_t  dep_set_cluster_id;   // Cluster ID to set dependency
    // DARTS Tier 1: Conditional Execution
    bool     cond_exec_en;         // Conditional execution enabled
    uint8_t  cond_exec_group_id;   // CERF group (0-15)
    bool     cond_exec_invert;     // Skip when group ACTIVE (if true)
} bingo_hw_manager_task_desc_t;

static inline uint64_t encode_bingo_hw_manager_task_desc(bingo_hw_manager_task_desc_t desc) {
    uint64_t encoded = 0;

    // DARTS Tier 1: Conditional Execution fields (bits 0-5)
    encoded |= ENCODE_BITFIELD(desc.cond_exec_invert, COND_EXEC_INVERT_WIDTH, COND_EXEC_INVERT_SHIFT);
    encoded |= ENCODE_BITFIELD(desc.cond_exec_group_id, COND_EXEC_GROUP_ID_WIDTH, COND_EXEC_GROUP_ID_SHIFT);
    encoded |= ENCODE_BITFIELD(desc.cond_exec_en, COND_EXEC_EN_WIDTH, COND_EXEC_EN_SHIFT);

    // Task type (2 bits): 0=Normal, 1=Dummy, 2=Gating
    encoded |= ENCODE_BITFIELD(desc.task_type, TASK_TYPE_WIDTH, TASK_TYPE_SHIFT);

    // Task ID (12 bits)
    encoded |= ENCODE_BITFIELD(desc.task_id, TASK_ID_WIDTH, TASK_ID_SHIFT);

    // Assigned chiplet ID (8 bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_chiplet_id, ASSIGNED_CHIPLET_ID_WIDTH, ASSIGNED_CHIPLET_ID_SHIFT);

    // Assigned cluster ID (N_CLUSTERS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_cluster_id, ASSIGNED_CLUSTER_ID_WIDTH, ASSIGNED_CLUSTER_ID_SHIFT);

    // Assigned core ID (N_CORES_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_core_id, ASSIGNED_CORE_ID_WIDTH, ASSIGNED_CORE_ID_SHIFT);

    // Dep check enabled (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_check_enabled, DEP_CHECK_ENABLED_WIDTH, DEP_CHECK_ENABLED_SHIFT);

    // Dep check code (N_CORES_PER_CLUSTER bits)
    encoded |= ENCODE_BITFIELD(desc.dep_check_code, DEP_CHECK_CODE_WIDTH, DEP_CHECK_CODE_SHIFT);

    // Dep check tag (DEP_TAG_WIDTH bits) -- MSB of dep_check_info
    encoded |= ENCODE_BITFIELD(desc.dep_check_tag, DEP_CHECK_TAG_WIDTH, DEP_CHECK_TAG_SHIFT);

    // Dep set enabled (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_set_enabled, DEP_SET_ENABLED_WIDTH, DEP_SET_ENABLED_SHIFT);

    // Dep set all chiplet (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_set_all_chiplet, DEP_SET_ALL_CHIPLET_WIDTH, DEP_SET_ALL_CHIPLET_SHIFT);

    // Dep set chiplet ID (N_CHIPLETS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_chiplet_id, DEP_SET_CHIPLET_ID_WIDTH, DEP_SET_CHIPLET_ID_SHIFT);

    // Dep set cluster ID (N_CLUSTERS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_cluster_id, DEP_SET_CLUSTER_ID_WIDTH, DEP_SET_CLUSTER_ID_SHIFT);

    // Dep set code (N_CORES_PER_CLUSTER bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_code, DEP_SET_CODE_WIDTH, DEP_SET_CODE_SHIFT);

    // Dep set tag (DEP_TAG_WIDTH bits) -- MSB of dep_set_info
    encoded |= ENCODE_BITFIELD(desc.dep_set_tag, DEP_SET_TAG_WIDTH, DEP_SET_TAG_SHIFT);

    return encoded;
}

static inline bingo_hw_manager_task_desc_t decode_bingo_hw_manager_task_desc(uint64_t encoded) {
    bingo_hw_manager_task_desc_t desc = {0};
    // DARTS Tier 1: Conditional Execution fields
    desc.cond_exec_invert   = BINGO_EXTRACT_BITS(encoded, COND_EXEC_INVERT_SHIFT + COND_EXEC_INVERT_WIDTH - 1, COND_EXEC_INVERT_SHIFT);
    desc.cond_exec_group_id = BINGO_EXTRACT_BITS(encoded, COND_EXEC_GROUP_ID_SHIFT + COND_EXEC_GROUP_ID_WIDTH - 1, COND_EXEC_GROUP_ID_SHIFT);
    desc.cond_exec_en       = BINGO_EXTRACT_BITS(encoded, COND_EXEC_EN_SHIFT + COND_EXEC_EN_WIDTH - 1, COND_EXEC_EN_SHIFT);
    desc.task_type          = BINGO_EXTRACT_BITS(encoded, TASK_TYPE_SHIFT + TASK_TYPE_WIDTH - 1, TASK_TYPE_SHIFT);
    desc.task_id            = BINGO_EXTRACT_BITS(encoded, TASK_ID_SHIFT + TASK_ID_WIDTH - 1, TASK_ID_SHIFT);
    desc.assigned_chiplet_id = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CHIPLET_ID_SHIFT + ASSIGNED_CHIPLET_ID_WIDTH - 1, ASSIGNED_CHIPLET_ID_SHIFT);
    desc.assigned_cluster_id = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CLUSTER_ID_SHIFT + ASSIGNED_CLUSTER_ID_WIDTH - 1, ASSIGNED_CLUSTER_ID_SHIFT);
    desc.assigned_core_id    = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CORE_ID_SHIFT + ASSIGNED_CORE_ID_WIDTH - 1, ASSIGNED_CORE_ID_SHIFT);
    desc.dep_check_enabled   = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_ENABLED_SHIFT + DEP_CHECK_ENABLED_WIDTH - 1, DEP_CHECK_ENABLED_SHIFT);
    desc.dep_check_code      = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_CODE_SHIFT + DEP_CHECK_CODE_WIDTH - 1, DEP_CHECK_CODE_SHIFT);
    desc.dep_check_tag       = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_TAG_SHIFT + DEP_CHECK_TAG_WIDTH - 1, DEP_CHECK_TAG_SHIFT);
    desc.dep_set_enabled     = BINGO_EXTRACT_BITS(encoded, DEP_SET_ENABLED_SHIFT + DEP_SET_ENABLED_WIDTH - 1, DEP_SET_ENABLED_SHIFT);
    desc.dep_set_all_chiplet = BINGO_EXTRACT_BITS(encoded, DEP_SET_ALL_CHIPLET_SHIFT + DEP_SET_ALL_CHIPLET_WIDTH - 1, DEP_SET_ALL_CHIPLET_SHIFT);
    desc.dep_set_chiplet_id  = BINGO_EXTRACT_BITS(encoded, DEP_SET_CHIPLET_ID_SHIFT + DEP_SET_CHIPLET_ID_WIDTH - 1, DEP_SET_CHIPLET_ID_SHIFT);
    desc.dep_set_cluster_id  = BINGO_EXTRACT_BITS(encoded, DEP_SET_CLUSTER_ID_SHIFT + DEP_SET_CLUSTER_ID_WIDTH - 1, DEP_SET_CLUSTER_ID_SHIFT);
    desc.dep_set_code        = BINGO_EXTRACT_BITS(encoded, DEP_SET_CODE_SHIFT + DEP_SET_CODE_WIDTH - 1, DEP_SET_CODE_SHIFT);
    desc.dep_set_tag         = BINGO_EXTRACT_BITS(encoded, DEP_SET_TAG_SHIFT + DEP_SET_TAG_WIDTH - 1, DEP_SET_TAG_SHIFT);
    return desc;
}

// Builder helpers for conditional tasks
static inline bingo_hw_manager_task_desc_t bingo_hw_build_gating_task(
    uint16_t task_id, uint8_t chiplet_id, uint8_t cluster_id, uint8_t core_id) {
    bingo_hw_manager_task_desc_t desc = {0};
    desc.task_type = 2;  // gating
    desc.task_id = task_id;
    desc.assigned_chiplet_id = chiplet_id;
    desc.assigned_cluster_id = cluster_id;
    desc.assigned_core_id = core_id;
    return desc;
}

static inline bingo_hw_manager_task_desc_t bingo_hw_build_conditional_task(
    uint16_t task_id, uint8_t chiplet_id, uint8_t cluster_id, uint8_t core_id,
    uint8_t cerf_group_id, bool invert) {
    bingo_hw_manager_task_desc_t desc = {0};
    desc.task_type = 0;  // normal
    desc.task_id = task_id;
    desc.assigned_chiplet_id = chiplet_id;
    desc.assigned_cluster_id = cluster_id;
    desc.assigned_core_id = core_id;
    desc.cond_exec_en = true;
    desc.cond_exec_group_id = cerf_group_id;
    desc.cond_exec_invert = invert;
    return desc;
}

////////////////////
///// API      /////
////////////////////

// Fatal exit: terminate the simulation with a non-zero exit code, never returns.
// Implemented in start.S; used to fail fast (rather than spin) on unrecoverable
// runtime errors such as a heap out-of-memory.
__attribute__((noreturn)) void host_abort(uint64_t exit_code);

// Allocator init (L2 and L3)
int bingo_hemaia_system_mmap_init();

// Getters for heap managers
uint64_t bingo_get_l2_comm_buffer(uint8_t chip_id);
uint64_t bingo_get_l2_heap_manager(uint8_t chip_id);
uint64_t bingo_get_l3_heap_manager(uint8_t chip_id);
uint64_t bingo_get_l1_heap_manager(uint8_t chip_id, uint32_t cluster_id);

// Allocator API
uint64_t bingo_l1_alloc(uint8_t chip_id, uint32_t cluster_id, uint64_t size);
uint64_t bingo_l2_alloc(uint8_t chip_id, uint64_t size);
uint64_t bingo_l3_alloc(uint8_t chip_id, uint64_t size);
void bingo_l1_free(uint8_t chip_id, uint32_t cluster_id, uint64_t ptr);
void bingo_l2_free(uint8_t chip_id, uint64_t ptr);
void bingo_l3_free(uint8_t chip_id, uint64_t ptr);

// Mempool chiplet allocator — manages the heap region on a remote mempool
// chip's SPM Wide. The chip is split into a low 32 MiB data region (static
// weights/inputs) and a top 32 MiB heap region; addresses are D2D-transformed
// so they are directly usable from any compute chiplet.
//   bingo_get_mempool_data_base()    -> start of the data region (low 32 MiB)
//   bingo_get_mempool_heap_manager() -> heap handle (top 32 MiB)
int bingo_mempool_init(uint8_t mempool_loc_x, uint8_t mempool_loc_y);
uint64_t bingo_get_mempool_data_base(uint8_t mempool_loc_x, uint8_t mempool_loc_y);
uint64_t bingo_get_mempool_heap_manager(uint8_t mempool_loc_x, uint8_t mempool_loc_y);
uint64_t bingo_mempool_alloc(uint8_t mempool_loc_x, uint8_t mempool_loc_y, uint64_t size);
void bingo_mempool_free(uint8_t mempool_loc_x, uint8_t mempool_loc_y, uint64_t ptr);


// Mailbox read/write functions
/////////////////////////////////////
///// Host to Host Mailbox      /////
/////////////////////////////////////
// H2H mailbox status/error codes
#define BINGO_MB_OK            0
#define BINGO_MB_ERR_PARAM    -1
#define BINGO_MB_ERR_TIMEOUT  -2

// Blocking write: waits until space available or timeout
// timeout_cycles = 0 means wait forever
// retry_hint allows caller to observe loop iterations (can pass NULL)
int bingo_write_h2h_mailbox(uint8_t chip_id, uint64_t dword,
                            uint64_t timeout_cycles, uint32_t *retry_hint);

// Blocking read: waits until data available or timeout
// timeout_cycles = 0 means wait forever
// retry_hint allows caller to observe loop iterations (can pass NULL)
int bingo_read_h2h_mailbox(uint64_t *buffer,
                           uint64_t timeout_cycles, uint32_t *retry_hint);

// Non-blocking attempts
// Return: 1 = success (read/write performed), 0 = would block, <0 = error
int bingo_try_write_h2h_mailbox(uint8_t chip_id, uint64_t dword);
int bingo_try_read_h2h_mailbox(uint64_t *buffer);
////////////////////////////////////////
///// Host to Cluster Mailbox      /////
////////////////////////////////////////
// H2C mailbox
// There are one H2C mailbox for each cluster in a chip
// For example, if a chip has 4 clusters, it has 4 H2C mailboxes
// Host can only write to its own chip's H2C mailbox
// And since clusters are 32bit, the messages are 32bit wide
// Blocking write: waits until space available or timeout
// timeout_cycles = 0 means wait forever
// retry_hint allows caller to observe loop iterations (can pass NULL)
int bingo_write_h2c_mailbox(uint8_t cluster_id, uint32_t word, uint64_t timeout_cycles, uint32_t *retry_hint);
// Non-blocking attempts
// Return: 1 = success (read/write performed), 0 = would block, <0 = error
int bingo_try_write_h2c_mailbox(uint8_t cluster_id, uint32_t word);
////////////////////////////////////////
///// Cluster to Host Mailbox      /////
////////////////////////////////////////
// C2H mailbox
// There is only one C2H mailbox per chip
// Since clusters are 32bit, the messages are 32bit wide
// Host can only read from its own chip's C2H mailbox
// Blocking read: waits until data available or timeout
// timeout_cycles = 0 means wait forever
// retry_hint allows caller to observe loop iterations (can pass NULL)
int bingo_read_c2h_mailbox(uint32_t *buffer, uint64_t timeout_cycles, uint32_t *retry_hint);
// Non-blocking attempts
// Return: 1 = success (read/write performed), 0 = would block, <0 = error
int bingo_try_read_c2h_mailbox(uint32_t *buffer);


// Core Bingo Runtime Dependency Scheduling
// Create a new task
bingo_task_t *bingo_task_create(uint32_t fn_ptr, uint32_t args_ptr, uint8_t assigned_chip_id, uint8_t assigned_cluster_id);

// Declare dependency on the current task
void bingo_task_add_depend(bingo_task_t *task, bingo_task_t *dep_task);

// Offload the task (writes command + metadata to H2C mailbox of its assigned cluster)
void bingo_task_offload(bingo_task_t *task);

// Local (per-chip) decentralized scheduling loop; executes only tasks whose
// assigned_chip_id equals the current chip id. Handles offload, completion,
// inter-chip dependency notifications.
void bingo_runtime_schedule(bingo_task_t **task_list, uint32_t num_tasks);

void bingo_close_all_clusters(bingo_task_t **task_list, uint32_t num_tasks);

/////////////////////////
// BINGO HW Scheduler //
/////////////////////////
// Legacy Bingo PM configuration values retained for source compatibility.
// Exposed so DVFS can seed its ack with the correct boot (= normal) level instead of a
// stale 0 (which would otherwise cause a spurious initial RAISE doorbell).
#define BINGO_PM_IDLE_POWER_LEVEL   25
#define BINGO_PM_NORMAL_POWER_LEVEL 6
// Power domain of a slot that belongs to none (the host slot of cluster 0 and
// the tied-off slots of the other clusters): any value of 32 or more does
// (bingo_hw_manager_pkg::PmMaxDomains)
#define BINGO_PM_NO_DOMAIN          99
// Recovery boost: level of a domain whose core runs a dead core's tasks (a
// smaller clock divider than the normal level); 0 = off
#ifndef BINGO_PM_BOOST_POWER_LEVEL
#define BINGO_PM_BOOST_POWER_LEVEL  0
#endif
// Which cores get the boost level: [0] 0 = the substitutes of fenced cores,
// 1 = busy survivors of a core type that lost a core; [11:8] boosted domains
// per lost core (0 = no limit); [23:16] minimum load of a boosted core
#ifndef BINGO_BOOST_POLICY
#define BINGO_BOOST_POLICY          0
#endif
// Idle power management: 1 = the manager drops idle cluster domains to the idle
// level (the default); 0 = the domains stay at their boot level (an evaluation
// control that separates the scheduling from the clock changes)
#ifndef BINGO_PM_IDLE_ENABLE
#define BINGO_PM_IDLE_ENABLE        1
#endif
// Idle entry delay: quad_ctrl cycles a core must be idle before its power
// domain may drop to the idle level; 0 = at once
#ifndef BINGO_PM_IDLE_ENTRY_DELAY
#define BINGO_PM_IDLE_ENTRY_DELAY   0
#endif
// Access wake: quad_ctrl cycles a cluster accessed from outside (e.g. the host
// reading its L1) keeps its power domain awake after the last access; 0 = off
#ifndef BINGO_PM_ACCESS_WAKE_HOLD
#define BINGO_PM_ACCESS_WAKE_HOLD   0
#endif
// Recovery hold uses top-clock cycles. Access-only DFS level is valid only
// between normal and idle; both controls default to the original PM policy.
#ifndef BINGO_RECOVERY_HOLD
#define BINGO_RECOVERY_HOLD 0
#endif
#ifndef BINGO_PM_ACCESS_LEVEL
#define BINGO_PM_ACCESS_LEVEL 0
#endif
void bingo_pm_set_recovery_hold(uint32_t cycles);
void bingo_pm_set_access_level(uint32_t level);
// Level 3: quad_ctrl cycles a proxy waits for the remote done of an exported
// task before it gives up (stops, BINGO_STATUS.REMOTE_TIMEOUT); 0 = forever
#ifndef BINGO_REMOTE_PROXY_TIMEOUT
#define BINGO_REMOTE_PROXY_TIMEOUT  0
#endif
// Core parking: bingo slots (bit core + cluster * cores per cluster) that drain
// and hand their later tasks to a live core of their type; 0 = none
#ifndef BINGO_PARK_REQ
#define BINGO_PARK_REQ              0
#endif
// CERF degradation, programmed at init when BINGO_CERF_FB_CLUSTER is defined:
// once a slot of the core type of (BINGO_CERF_FB_CLUSTER, BINGO_CERF_FB_CORE)
// is stuck or rejected, the manager clears CERF group BINGO_CERF_FB_CLEAR and
// sets BINGO_CERF_FB_SET. Undefined (default) = table off.
// Fault precursors, written at init (0 = off): a heartbeat or done of a busy
// core arriving after BINGO_RISK_LATE quad cycles is late; BINGO_RISK_POLICY
// [3:0] late beats make a slot at risk, [4] park it, [5] derate its domain,
// [15:8] derate level; the counts halve every BINGO_RISK_EPOCH cycles.
#ifndef BINGO_RISK_LATE
#define BINGO_RISK_LATE             0
#endif
#ifndef BINGO_RISK_POLICY
#define BINGO_RISK_POLICY           0
#endif
#ifndef BINGO_RISK_EPOCH
#define BINGO_RISK_EPOCH            0
#endif
// Shorter confirm threshold for registered at-risk busy slots. Same watchdog
// timer/ticks as H and C; 0 disables it. Only H_eff(type) < R < C_eff(type) is valid.
#ifndef BINGO_RISK_CONFIRM
#define BINGO_RISK_CONFIRM          0
#endif
#ifdef BINGO_CERF_FB_CLUSTER
#ifndef BINGO_CERF_FB_CORE
#error "BINGO_CERF_FB_CLUSTER needs BINGO_CERF_FB_CORE, BINGO_CERF_FB_CLEAR and BINGO_CERF_FB_SET"
#endif
#endif

// Configure the power-management registers (idle/normal power levels, per-core
// power domains, EN_IDLE_PM) without starting a task offload. Exposed so a test
// can arm the PM + DVFS on a single chiplet.
// Compatibility entry point for the former scheduler power manager.
void bingo_hw_scheduler_init_pm(void);

// Number of watchdog threshold pairs in the quad controller register map.
#define BINGO_WD_NUM_TYPES 16
#ifndef BINGO_EVLOG_ENABLE
#define BINGO_EVLOG_ENABLE 0
#endif
void bingo_evlog_enable(uint32_t on);
void bingo_evlog_clear(void);
uint32_t bingo_evlog_read(uint64_t *buf, uint32_t max);
uint32_t bingo_evlog_dropped(void);
void bingo_evlog_print(void);
// Power-domain counters of bingo (BINGO_PM_COUNT): for the domain of cluster
// `cluster`, the manager cycles at the idle, normal and boost level, at any
// other level (access servo, derate), and with an active core (neither waiting
// for a task, nor exited, nor fenced). They wrap at 2^32: read before and
// after a window and subtract. Relative energy of the window (fixed voltage):
// dynamic ~ sum of cycles x normal / level, leakage ~ the cycles.
enum {
    BINGO_PM_COUNT_IDLE, BINGO_PM_COUNT_NORMAL, BINGO_PM_COUNT_BOOST,
    BINGO_PM_COUNT_OTHER, BINGO_PM_COUNT_ACTIVE, BINGO_PM_COUNTERS
};
uint32_t bingo_pm_count(uint32_t cluster, uint32_t counter);
#ifdef BINGO_PM_COUNT_LOG
// Print the counters of every cluster domain and the configured levels
// (test images built with -DBINGO_PM_COUNT_LOG, after the event log)
void bingo_pm_count_print(void);
#endif
// Static watchdog limits in manager cycles, installed by the graph compiler before launch.
// A zero pair selects the RTL defaults. Each dispatch samples its physical core type's pair.
void bingo_wd_type_set(uint32_t type, uint32_t h, uint32_t c);
void bingo_wd_adapt_set(uint32_t ctrl);
// Predictive late threshold ([10:9] FRAC) and the learning rules ([6]
// LOCAL_ONLY, [8:7] MOVED_SH); [11] and [5:4] reserved and always written as zero.
void bingo_wd_late_set(uint32_t ctrl);
// Fence fallback (bit t = core type t, 0 = off): a fenced or parked core of a
// set type takes no substitute, so a fence leaves its tasks to the CERF
// degradation of that type. Write it before the first task is dispatched.
void bingo_fence_fb_set(uint32_t type_mask);
// Compile-time task-time estimate of one (core type, task class) (BINGO_WD_EST):
// entry [7:0] the time from dispatch to done in watchdog ticks, (16 + m) << e with
// e = [7:4], m = [3:0], 0 = no estimate; [9:8] S, the longest interval without
// progress being that time >> S. Until a class is learned, the learned watchdog
// bounds start from its estimate; with EST_FLOOR (below) it stays their lower
// bound. Write it before the first task is dispatched.
void bingo_wd_est_set(uint32_t type, uint32_t task_class, uint32_t entry);
// Total-time budget against those estimates (BINGO_WD_BUDGET, 0 = off): [0] EN,
// [1] ACTION (0 one late beat, 1 a fence), [4:2] SH_B (budget = estimate << SH_B),
// [6:5] FRAC_B (a done after (1 + FRAC_B/4) x estimate is late), [7] EST_FLOOR (the
// estimate also bounds the learned watchdog bounds from below), [31:12] BFLOOR;
// [11:8] reserved and written as zero.
void bingo_wd_budget_set(uint32_t ctrl);
// Task-time images (BINGO_TASK_TIME): the init writes BINGO_WD_BUDGET (default
// build; a test image its T1 wd_budget word) with EST_FLOOR set, unless
// BINGO_WD_EST_FLOOR is 0 or, in a test image, [5] of the T1 task_time word is
// set (experiments): then [7] stays as the budget word has it.
#ifndef BINGO_WD_BUDGET
#define BINGO_WD_BUDGET 0
#endif
#ifndef BINGO_WD_EST_FLOOR
#define BINGO_WD_EST_FLOOR 1
#endif
// Substitute choice (BINGO_SUB_SPARE, 0 = none): clusters searched first for the
// substitute of a fenced or parked core, bit c for cluster c (e.g. a cluster
// the program leaves empty). Write it before the first fence or park.
void bingo_sub_spare_set(uint32_t cluster_mask);
// Install both parent/child ranges and arm the sequencer before the scheduler starts.
#if BINGO_GEMM_NODE_RECOVERY
void bingo_gemm_recovery_set(uint32_t slots, uint32_t first, uint32_t second);
#endif
// Substitute choice (BINGO_SUB_PART, all ones = one partition): four bits per
// cluster (cluster c at [4c+3:4c]), the partitions it belongs to; a core of
// another cluster takes over a core's tasks only if the two clusters share one.
// Write it before the first fence or park.
void bingo_sub_part_set(uint32_t partitions);

void bingo_hw_scheduler_init(uint64_t dev_arg_base_addr, uint64_t dev_kernel_base_addr, uint32_t num_dev_tasks, uint64_t global_task_id_to_dev_task_id_base_addr, uint32_t num_total_tasks, uint64_t bingo_hw_scheduler_task_desc_list_base, uint32_t bingo_hw_scheduler_num_task_desc);

// Prints the HW manager's fault status (BINGO_STATUS, fenced / dead_suspect cores) on the UART
void bingo_hw_scheduler_print_status();
uint32_t bingo_hw_scheduler(uint64_t *host_arg_list, uint64_t *host_kernel_list, int32_t *global_task_id_to_host_task_id);

/////////////////////////////
// DARTS CERF Runtime API  //
/////////////////////////////
// Write full CERF bitmask and trigger latch (bit[i] = group i active)
void bingo_cerf_write_mask(uint32_t mask);

// Read-modify-write: update only controlled groups, then trigger latch.
// Preserves other gating nodes' groups during pipelined execution.
void bingo_cerf_update(uint32_t controlled_mask, uint32_t write_mask);

// Clear all CERF groups (full reset between inference batches)
void bingo_cerf_clear_all(void);

// CERF degradation table, one entry per core type (BINGO_CORE_TYPE_ID in
// occamy.h): when a slot of an enabled type is stuck or rejected, the manager
// clears group clear_group and sets group set_group, once per enable.
void bingo_cerf_fb_set(uint32_t core_type, uint32_t clear_group, uint32_t set_group);
// Enable bit t for core type t; clearing a bit clears its event and re-arms it
void bingo_cerf_fb_enable(uint32_t type_mask);
// Core types whose degradation was applied (bit t = core type t)
uint32_t bingo_cerf_fb_evt(void);

// Sticky slots blocked by replay protection, in BINGO_CORE_FENCED bit order.
uint32_t bingo_replay_blocked(void);
// Sticky bus errors of the manager's AXI-Lite masters (BINGO_STATUS[11:9]):
// [0] a task descriptor read failed (that descriptor was dropped and the fetch
// stopped), [1] a power-manager write failed, [2] its DVFS read of the CLINT word.
uint32_t bingo_bus_error(void);

// 1 if a ready task waits for the host: reading the ready queue will not stall.
// Inline, so images that never poll keep their exact code layout.
static inline uint32_t bingo_host_ready_pending(void) {
    return readw((uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_bingo_host_ready_pending_addr())) & 0x1;
}

#if BINGO_TEST_CFG && defined(BINGO_C6_SW_CERF)
// Core types whose CERF entry the host applied in software (C6 mode 1), in the
// bit order of bingo_cerf_fb_evt().
uint32_t bingo_c6_sw_cerf_evt(void);
#endif
