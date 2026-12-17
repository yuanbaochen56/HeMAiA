// Copyright 2020 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
// Licensed under Solderpad Hardware License, Version 0.51, see LICENSE for details.
{
   param_list: [
    { name: "NumClusters",
      desc: "Number of clusters in the chip.",
      type: "int",
      default: "${nr_clusters}"
    },
    { name: "NumTotalCores",
      desc: "Number of cores in the chip",
      type: "int",
      default: "${bingo_hw_manager_nr_cores_per_chiplet}"
    },    
    { name: "NumBingoCoreTypes",
      desc: "Number of bingo core types (entries of the CERF degradation table).",
      type: "int",
      default: "${bingo_nr_core_types}"
    },
    { name: "NumBingoPmCounts",
      desc: "Number of bingo power-domain counters: five per cluster domain.",
      type: "int",
      default: "${nr_clusters * 5}"
    },
  ], 
  name: "occamy_quad_periph",
  clock_primary: "clk_i",
  bus_interfaces: [
    { protocol: "reg_iface", direction: "device" }
  ],
  regwidth: 32,
  registers: [
    { multireg:
      { name: "ARG_PTR_LIST_BASE_ADDR",
        desc: "The base address of the arg ptrs.",
        swaccess: "rw",
        hwaccess: "none",
        count: "NumClusters",
        cname: "arg_ptr_list_base_addr",
        fields: [
          {
            bits: "31:0",
            resval: "0",
            name: "ARG_PTR_LIST_BASE_ADDR",
            desc: '''
                  The base address of the arg ptrs.
                  '''
          }
        ]
      }
    },
    { multireg:
      { name: "KERNEL_PTR_LIST_BASE_ADDR",
        desc: "The base address of the kernel ptrs.",
        swaccess: "rw",
        hwaccess: "none",
        count: "NumClusters",
        cname: "kernel_ptr_list_base_addr",
        fields: [
          {
            bits: "31:0",
            resval: "0",
            name: "KERNEL_PTR_LIST_BASE_ADDR",
            desc: '''
                  The base address of the kernel ptrs.
                  '''
          }
        ]
      }
    },
    { multireg:
      { name: "GLOBAL_TASK_ID_TO_DEV_TASK_ID_BASE_ADDR",
        desc: "The base address of the global task id to device task id mapping.",
        swaccess: "rw",
        hwaccess: "none",
        count: "NumClusters",
        cname: "global_task_id_to_dev_task_id_base_addr",
        fields: [
          {
            bits: "31:0",
            resval: "0",
            name: "GLOBAL_TASK_ID_TO_DEV_TASK_ID_BASE_ADDR",
            desc: '''
                  The base address of the global task id to device task id mapping.
                  '''
          }
        ]
      }
    },
    { name: "TASK_DESC_LIST_BASE_ADDR_HI",
      desc: "The higher 32bit base address of the task desciptor lists.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "TASK_DESC_LIST_BASE_ADDR_HI",
          desc: '''
                The higher 32bit base address of the task descriptor lists.
                '''
        }
      ]
    },
    { name: "TASK_DESC_LIST_BASE_ADDR_LO",
      desc: "The lower 32bit base address of the task desciptor lists.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "TASK_DESC_LIST_BASE_ADDR_LO",
          desc: '''
                The lower 32bit base address of the task descriptor lists.
                '''
        }
      ]
    },
    { name: "NUM_TASK",
      desc: "The number of task.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "NUM_TASK",
          desc: '''
                The number of tasks.
                '''
        }
      ]
    },
    { name: "START_BINGO_HW_MANAGER",
      desc: "Start the BINGO HW Manager",
      swaccess: "rw",
      hwaccess: "hrw",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "START_BINGO_HW_MANAGER",
          desc: '''
                Start the BINGO HW Manager.
                '''
        }
      ]
    },
    { name: "HOST_INIT_DONE",
      desc: "Host initialization done",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "HOST_INIT_DONE",
          desc: '''
                Host initialization done.
                '''
        }
      ]
    },
    { name: "EN_IDLE_PM",
      desc: "Enable the idle power optimization",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "EN_IDLE_PM",
          desc: '''
                Enable the idle power optimization of the BINGO HW Scheduler.
                '''
        }
      ]
    },
    { name: "IDLE_POWER_LEVEL",
      desc: "Core power level when at idle",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "IDLE_POWER_LEVEL",
          desc: '''
                The power level when the core is idle
                '''
        }
      ]
    },
    { name: "NORM_POWER_LEVEL",
      desc: "Core power level when at normal",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "NORM_POWER_LEVEL",
          desc: '''
                The power level when the core is running
                '''
        }
      ]
    },
    { name: "PM_BASE_ADDR_HI",
      desc: "The higher 32bit base address of the power manager.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "PM_BASE_ADDR_HI",
          desc: '''
                The higher 32bit base address of the power manager.
                '''
        }
      ]
    },
    { name: "PM_BASE_ADDR_LO",
      desc: "The lower 32bit base address of the power manager.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "PM_BASE_ADDR_LO",
          desc: '''
                The lower 32bit base address of the power manager.
                '''
        }
      ]
    },
    { multireg:
      { name: "CORE_POWER_DOMAIN",
        desc: "The power domains for each core.",
        swaccess: "rw",
        hwaccess: "hro",
        count: "NumTotalCores",
        cname: "core_power_domain",
        fields: [
          {
            bits: "31:0",
            resval: "0",
            name: "CORE_POWER_DOMAIN",
            desc: '''
                  The power domains for each core
                  '''
          }
        ]
      }
    },
    // DARTS Tier 1: CERF (Conditional Execution Register File) CSRs
    { name: "CERF_STATE",
      desc: "DARTS CERF: 32-bit bitmask of active groups (bit[i] = group i)",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "CERF_STATE",
          desc: '''Bit i = 1 means group i is active'''
        }
      ]
    },
    { name: "CERF_WRITE_EN",
      desc: "DARTS CERF: write enable (write 1 to latch CERF_STATE into HW, auto-clears)",
      swaccess: "rw",
      hwaccess: "hrw",
      fields: [
        {
          bits: "0",
          resval: "0",
          name: "CERF_WRITE_EN",
          desc: '''Write 1 to trigger CERF latch; HW clears after one cycle'''
        }
      ]
    },
    { name: "CERF_STATUS",
      desc: "DARTS CERF: read-back of actual HW CERF state (read-only)",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "CERF_STATUS",
          desc: '''Actual CERF bitmask from HW controller (read-only). Use this for read-modify-write.'''
        }
      ]
    },
    // DVFS: mode select + host<->PM doorbell handshake registers
    { name: "PM_MODE",
      desc: "Power management mode: 0 = DFS (PM scales clock), 1 = DVFS (PM notifies host)",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "PM_MODE",
          desc: '''0 = DFS (autonomous clock scaling), 1 = DVFS (notify host to scale V+F)'''
        }
      ]
    },
    { name: "DVFS_CLINT_MSIP_ADDR_HI",
      desc: "Higher 32bit of the CLINT MSIP word address used for the DVFS doorbell.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "DVFS_CLINT_MSIP_ADDR_HI",
          desc: '''Higher 32bit of the CLINT MSIP word address (host programs {chip_id, 0x0400_0000}).'''
        }
      ]
    },
    { name: "DVFS_CLINT_MSIP_ADDR_LO",
      desc: "Lower 32bit of the CLINT MSIP word address used for the DVFS doorbell.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "DVFS_CLINT_MSIP_ADDR_LO",
          desc: '''Lower 32bit of the CLINT MSIP word address.'''
        }
      ]
    },
    { name: "DVFS_REQUEST",
      desc: "DVFS request published by the PM for the host ISR (read-only).",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "DVFS_REQUEST",
          desc: '''bit0 = pending, bit1 = direction (1=raise/0=lower), bits[15:8] = target level'''
        }
      ]
    },
    { name: "DVFS_ACK",
      desc: "Host acknowledge: the power level the host has applied (closes the DVFS handshake).",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        {
          bits: "31:0",
          resval: "0",
          name: "DVFS_ACK",
          desc: '''Host writes the applied target level here after driving PMIC + clk/rst.'''
        }
      ]
    },
    // Bingo HW manager watchdog / replay / level-3 remote link status
    { name: "BINGO_STATUS",
      desc: "Bingo HW manager status (read-only, live; the sticky bits clear only on reset).",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "0", resval: "0", name: "REPLAY_STUCK",
          desc: '''A fenced core holds a task that no live core may run (replay_stuck_o), on this chiplet or, for a level-3 export, on the chiplet that rejected it.'''
        },
        { bits: "1", resval: "0", name: "REMOTE_DONE_MISMATCH",
          desc: '''Sticky: a remote done did not belong to the exported head task of its proxy slot (remote_done_mismatch_o).'''
        },
        { bits: "7:2", resval: "0", name: "REMOTE_LINK_ERROR",
          desc: '''Sticky bingo_hw_manager_remote_link error_o: [0] SLVERR on a sent packet (resent), [1] unknown packet kind, [2] sequence error, [3] packet from an unknown peer, [4] credit overflow, [5] a packet dropped after its last resend (lost).'''
        },
        { bits: "8", resval: "0", name: "REMOTE_TIMEOUT",
          desc: '''Sticky: a proxy slot gave up waiting for the remote done of an exported task (REMOTE_PROXY_TIMEOUT) and stopped as on a reject (remote_timeout_o).'''
        },
        { bits: "11:9", resval: "0", name: "BUS_ERROR",
          desc: '''Sticky bingo_hw_manager_top bus_error_o (SLVERR or DECERR on an AXI-Lite master of the manager): [0] a task descriptor read (the descriptor is dropped and the fetch stops), [1] a write of the power manager to the clock controller or the CLINT, [2] the DVFS read of the CLINT word.'''
        }
      ]
    },
    { name: "BINGO_CORE_DEAD_SUSPECT",
      desc: "Bingo watchdog: busy cores without heartbeat (bit core + cluster * cores per cluster, host slot included).",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_CORE_DEAD_SUSPECT",
          desc: '''Bit i: bingo slot i is dead_suspect (not sticky).'''
        }
      ]
    },
    { name: "BOOST_POWER_LEVEL",
      desc: "Bingo recovery boost: power level (clock divider) of a domain whose core runs a dead core's tasks; 0 = off",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BOOST_POWER_LEVEL",
          desc: '''Power level while a substitute of a fenced core is busy (0: no boost).'''
        }
      ]
    },
    { name: "IDLE_ENTRY_DELAY",
      desc: "Bingo control plane: cycles a core must be idle before its power domain may drop to the idle level; 0 = at once",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "IDLE_ENTRY_DELAY",
          desc: '''Idle entry delay in quad_ctrl cycles (0: the domain drops as soon as all its cores are idle).'''
        }
      ]
    },
    { name: "REMOTE_PROXY_TIMEOUT",
      desc: "Bingo level 3: cycles a proxy slot waits for the remote done of its exported head before it gives up (stops, REMOTE_TIMEOUT); 0 = wait forever",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "REMOTE_PROXY_TIMEOUT",
          desc: '''Proxy timeout in quad_ctrl cycles (0: never).'''
        }
      ]
    },
    { name: "ACCESS_WAKE_HOLD",
      desc: "Bingo control plane: a cluster accessed from outside (e.g. the host reading its L1) keeps its power domain awake this many cycles after the last access; 0 = off",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "ACCESS_WAKE_HOLD",
          desc: '''Access wake hold in quad_ctrl cycles (0: accesses do not affect the power level).'''
        }
      ]
    },
    { name: "BINGO_PARK_REQ",
      desc: "Bingo core parking request (bit core + cluster * cores per cluster, host slot included): the slot drains, then its later tasks run on a live core of its type; 0 = no change.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_PARK_REQ",
          desc: '''Bit i: park bingo slot i (level, see bingo_hw_manager_ctrl). Clearing it moves a parked slot back once its tasks on the substitute retired.'''
        }
      ]
    },
    { name: "BINGO_PARK_FAIL",
      desc: "Bingo core parking failed (same bits as BINGO_PARK_REQ): no live core of the type, the slot runs another slot's tasks, or its substitute died with none left; stays set until the request bit is cleared.",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_PARK_FAIL",
          desc: '''Bit i: the park of bingo slot i failed.'''
        }
      ]
    },
    { name: "BINGO_CORE_FENCED",
      desc: "Bingo watchdog: fenced (confirmed dead, sticky) cores (bit core + cluster * cores per cluster, host slot included).",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_CORE_FENCED",
          desc: '''Bit i: bingo slot i is fenced.'''
        }
      ]
    },
    // Bingo CERF degradation (bingo_hw_manager_ctrl): once a slot of an enabled
    // core type is stuck or rejected, the manager clears one CERF group and sets
    // another, once per enable. Kept after the existing registers so their
    // offsets do not move.
    { name: "BINGO_CERF_FB_EN",
      desc: "Bingo CERF degradation enable (bit t = core type t, see BINGO_CORE_TYPE_ID in occamy_memory_map.h); 0 = off. Clearing a bit clears its BINGO_CERF_FB_EVT bit and re-arms the type.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "${bingo_nr_core_types-1}:0", resval: "0", name: "BINGO_CERF_FB_EN",
          desc: '''Bit t: degrade when a slot of core type t is stuck or rejected.'''
        }
      ]
    },
    { multireg:
      { name: "BINGO_CERF_FB_MAP",
        desc: "Bingo CERF degradation of one core type: the CERF group to clear and the one to set (the same group ends set).",
        swaccess: "rw",
        hwaccess: "hro",
        count: "NumBingoCoreTypes",
        cname: "bingo_cerf_fb_map",
        fields: [
          { bits: "4:0", resval: "0", name: "CLEAR_GROUP",
            desc: '''CERF group cleared when this type degrades.'''
          },
          { bits: "12:8", resval: "0", name: "SET_GROUP",
            desc: '''CERF group set when this type degrades.'''
          }
        ]
      }
    },
    { name: "BINGO_CERF_FB_EVT",
      desc: "Bingo CERF degradation done (bit t = core type t); stays set until that enable bit is cleared.",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "${bingo_nr_core_types-1}:0", resval: "0", name: "BINGO_CERF_FB_EVT",
          desc: '''Bit t: the CERF update of core type t was applied.'''
        }
      ]
    },
    { name: "BINGO_RISK_LATE",
      desc: "Bingo fault precursors: a heartbeat or done of a busy core whose watchdog timer reached this many cycles (of the normal clock) is a late beat; 0 = off.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK_LATE",
          desc: '''Late-beat threshold in quad ctrl cycles.'''
        }
      ]
    },
    { name: "BINGO_RISK_POLICY",
      desc: "Bingo fault precursors: [3:0] late beats that make a slot at risk (0 = off), [4] park an at-risk slot, [5] derate its domain (with [4]: once the park failed), [15:8] derate level.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK_POLICY",
          desc: '''Threshold, actions and derate level (see bingo_hw_manager_top).'''
        }
      ]
    },
    { name: "BINGO_RISK_EPOCH",
      desc: "Bingo fault precursors: the late-beat counts are halved every this many quad ctrl cycles; 0 = never.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK_EPOCH",
          desc: '''Halving period of the late-beat counts.'''
        }
      ]
    },
    { name: "BINGO_RISK_CLEAR",
      desc: "Bingo fault precursors: bit i (same bits as BINGO_PARK_REQ) clears the risk of slot i and keeps its count at 0 while set; a parked at-risk slot then moves back.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK_CLEAR",
          desc: '''Bit i: clear the risk of bingo slot i.'''
        }
      ]
    },
    { name: "BINGO_RISK",
      desc: "Bingo fault precursors: at-risk slots (same bits as BINGO_PARK_REQ); sticky until cleared or the slot is fenced.",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK",
          desc: '''Bit i: bingo slot i is at risk.'''
        }
      ]
    },
    { name: "BINGO_BOOST_POLICY",
      desc: "Bingo boost choice: [0] 0 = the substitutes of fenced cores, 1 = capacity (busy survivors of a core type that lost a core); [11:8] boosted domains per lost core (0 = no limit); [23:16] minimum load (checkout occupancy) of a boosted core.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_BOOST_POLICY",
          desc: '''Policy, credit and minimum load (see bingo_hw_manager_top).'''
        }
      ]
    },
    { name: "BINGO_REPLAY_BLOCKED",
      desc: "Bingo tasks blocked because replay is forbidden; sticky until reset, same slot bits as BINGO_CORE_FENCED.",
      swaccess: "ro",
      hwaccess: "hwo",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_REPLAY_BLOCKED",
          desc: '''Bit i: a possibly started task, or a task needing unsupported level-3 recovery, blocked bingo slot i.'''
        }
      ]
    },
    { name: "BINGO_RISK_CONFIRM",
      desc: "At-risk busy-slot confirm threshold in watchdog ticks. 0 disables it; only H_eff(type) < R < C_eff(type) with C nonzero is valid.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", resval: "0", name: "BINGO_RISK_CONFIRM",
          desc: '''Uses registered risk, not suspicion. Does not restart the timer; done and heartbeat retain priority.'''
        }
      ]
    },
    { multireg: {
      name: "BINGO_WD_TYPE_H",
      desc: "Compiled suspect threshold H for this core type, in manager clock cycles.",
      swaccess: "rw",
      hwaccess: "hro",
      count: "NumBingoCoreTypes",
      cname: "bingo_wd_type_h",
      fields: [
        { bits: "31:0", resval: "0", name: "THRESHOLD",
          desc: "Dispatch samples H and C together. A zero H or a C at or below H selects both RTL defaults."
        }
      ]
    }},
    { multireg: {
      name: "BINGO_WD_TYPE_C",
      desc: "Compiled fence threshold C for this core type, in manager clock cycles.",
      swaccess: "rw",
      hwaccess: "hro",
      count: "NumBingoCoreTypes",
      cname: "bingo_wd_type_c",
      fields: [
        { bits: "31:0", resval: "0", name: "THRESHOLD",
          desc: "A programmed pair requires C greater than H. A zero RTL confirm parameter always selects detection-only mode."
        }
      ]
    }},
    { name: "BINGO_EVLOG_CTRL",
      desc: "Observation-only control event logger.",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "0", name: "ENABLE", resval: "0", desc: "Enable event capture." }]
    },
    { name: "BINGO_EVLOG_CLEAR",
      desc: "Clear FIFO, pending events and dropped count once per value change. Timestamp is preserved.",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "31:0", resval: "0", desc: "Change value to clear." }]
    },
    { name: "BINGO_EVLOG_POP",
      desc: "Pop one FIFO item once per value change.",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "31:0", resval: "0", desc: "Change value to pop." }]
    },
    { name: "BINGO_EVLOG_COUNT",
      desc: "Current FIFO occupancy.",
      swaccess: "ro", hwaccess: "hwo",
      fields: [{ bits: "31:0", resval: "0", desc: "Number of queued events." }]
    },
    { name: "BINGO_EVLOG_DROPPED",
      desc: "Saturating count of FIFO overflow and pending collisions.",
      swaccess: "ro", hwaccess: "hwo",
      fields: [{ bits: "15:0", resval: "0", desc: "Dropped events." }]
    },
    { name: "BINGO_EVLOG_LO",
      desc: "FIFO head: code [31:24], cluster/core [23:16], argument [15:0]. Code bit 7 marks saturated age.",
      swaccess: "ro", hwaccess: "hwo",
      fields: [{ bits: "31:0", resval: "0", desc: "Low word of oldest event." }]
    },
    { name: "BINGO_EVLOG_HI",
      desc: "FIFO head: exact event-edge timestamp in top clock cycles, modulo 2^32, unless code bit 7 is set.",
      swaccess: "ro", hwaccess: "hwo",
      fields: [{ bits: "31:0", resval: "0", desc: "Timestamp of oldest event." }]
    },
    { name: "BINGO_RECOVERY_HOLD",
      desc: "Top-clock cycles to keep a live local substitute awake after the post-fence SMT update. Zero disables holding.",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "31:0", resval: "0", desc: "Recovery hold cycles." }]
    },
    { name: "BINGO_PM_ACCESS_LEVEL",
      desc: "DFS divider for a domain awake only for external access. Valid only when normal < level < idle, checked using all 32 bits; otherwise normal. Derate still takes the slower divider.",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "31:0", resval: "0", desc: "Access-only servo divider; zero disables." }]
    },
    { name: "BINGO_HOST_READY_PENDING",
      desc: "A ready task waits in the host slot's ready queue. Lets the host poll instead of stalling on the ready/done queue read.",
      swaccess: "ro", hwaccess: "hwo",
      fields: [{ bits: "0", resval: "0", desc: "Host ready queue not empty." }]
    },
    { name: "BINGO_WD_ADAPT",
      desc: "Type/class watchdog bounds. History learns even when EN is zero and clears only on reset. Class zero or unavailable reserved bits retain static thresholds.",
      swaccess: "rw", hwaccess: "hro",
      fields: [
        { bits: "0", name: "EN", resval: "0", desc: "Use learned thresholds; does not gate learning." },
        { bits: "1", name: "LOAD_GUARD", resval: "0", desc: "Require peak load over the whole execution, not reset by heartbeats, to be no greater than learned load." },
        { bits: "4:2", name: "SH_H", resval: "0", desc: "Shift of maximum interval for suspect threshold." },
        { bits: "7:5", name: "SH_C", resval: "0", desc: "Shift of maximum interval for fence threshold." },
        { bits: "11:8", name: "WARMUP", resval: "0", desc: "Minimum samples; zero means one." },
        { bits: "31:12", name: "FLOOR", resval: "0", desc: "Suspect threshold floor in watchdog ticks." }
      ]
    },
    { name: "BINGO_WD_LATE",
      desc: "Predict late progress from learned type/class bounds, independently of watchdog adaptive detection. LOCAL_ONLY and MOVED_SH act on learning and on every learned threshold, also with EN zero. Zero disables prediction, learning exclusion and both rules.",
      swaccess: "rw", hwaccess: "hro",
      fields: [
        { bits: "0", name: "EN", resval: "0", desc: "Enable learned late thresholds and exclusion of late executions." },
        { bits: "3:1", name: "SH_L", resval: "0", desc: "Shift of learned maximum for late threshold." },
        { bits: "6", name: "LOCAL_ONLY", resval: "0", desc: "Learn only executions on their own logical slot that never ran at a level faster than normal." },
        { bits: "8:7", name: "MOVED_SH", resval: "0", desc: "Extra shift of the learned maximum, for every learned threshold, while a slot runs a task away from its own logical slot." },
        { bits: "10:9", name: "FRAC", resval: "0", desc: "Late threshold is (1 + FRAC/4) times the learned maximum before SH_L." },
        { bits: "31:12", name: "LFLOOR", resval: "0", desc: "Late threshold floor in watchdog ticks." }
      ]
    },
    // Kept after the existing registers so their offsets do not move.
    { name: "BINGO_FENCE_FB",
      desc: "Bingo fence fallback (bit t = core type t, see BINGO_CORE_TYPE_ID in occamy_memory_map.h); 0 = off. A fenced or parked slot of a set type takes no substitute at any level: a fenced one becomes stuck, so BINGO_CERF_FB_* degrades the type instead of a replay. Write before the first task.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "${bingo_nr_core_types-1}:0", resval: "0", name: "BINGO_FENCE_FB",
          desc: '''Bit t: core type t takes no substitute at a fence or a park.'''
        }
      ]
    },
    // Read from the counters themselves (no copy in this register file).
    { multireg: {
      name: "BINGO_PM_COUNT",
      desc: "Bingo power-domain counters (bingo_hw_manager_pm_counters), in manager clock cycles, wrapping at 2^32. Register 5 c + k is counter k of the power domain of cluster c (domain 1 + c): k = 0 cycles at the idle level, 1 at the normal level, 2 at the boost level, 3 at any other level (access servo, derate), 4 cycles in which a core of the domain is neither waiting for a task, nor exited, nor fenced.",
      swaccess: "ro",
      hwaccess: "hwo",
      hwext: "true",
      count: "NumBingoPmCounts",
      cname: "bingo_pm_count",
      fields: [
        { bits: "31:0", resval: "0", name: "CYCLES",
          desc: "Manager clock cycles."
        }
      ]
    }},
    // Kept after the existing registers so their offsets do not move.
    { name: "BINGO_WD_EST",
      desc: "Bingo compile-time task-time estimate of one (core type, task class), see bingo_hw_manager_wd_est. Each write stores one entry (a write pulse); reads return 0. Until a class is learned, the learned watchdog bounds start from its estimate. Entries reset to 0 (no estimate).",
      swaccess: "wo",
      hwaccess: "hro",
      hwqe: "true",
      fields: [
        { bits: "9:0", resval: "0", name: "ENTRY",
          desc: '''[7:0] time from dispatch to done in watchdog ticks, (16 + m) << e with e = [7:4], m = [3:0], 0 = no estimate; [9:8] S: the longest interval without progress is that time >> S.'''
        },
        { bits: "14:12", resval: "0", name: "TASK_CLASS",
          desc: '''Task class (the descriptor's class bits); 0 is ignored.'''
        },
        { bits: "19:16", resval: "0", name: "CORE_TYPE",
          desc: '''Core type (BINGO_CORE_TYPE_ID in occamy.h).'''
        }
      ]
    },
    { name: "BINGO_WD_BUDGET",
      desc: "Bingo total-time budget of every monitored slot against the compile-time estimate of its task (bingo_hw_manager_wd_budget). Heartbeats do not restart it, so it catches a core that keeps beating while it polls a stuck accelerator. 0 = off.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "0", name: "EN", resval: "0", desc: "Budget on." },
        { bits: "1", name: "ACTION", resval: "0", desc: "At the budget: 0 one late beat (fault precursor), 1 a fence." },
        { bits: "4:2", name: "SH_B", resval: "0", desc: "Budget = estimate << SH_B (moved tasks << MOVED_SH more), at least BFLOOR." },
        { bits: "6:5", name: "FRAC_B", resval: "0", desc: "A done after (1 + FRAC_B / 4) times the estimate is a late beat." },
        { bits: "7", name: "EST_FLOOR", resval: "0", desc: "The estimate is also a lower bound of the learned watchdog bounds (bingo_hw_manager_wd_adapt), not only their value until the class is learned. Independent of EN." },
        { bits: "31:12", name: "BFLOOR", resval: "0", desc: "Smallest budget in watchdog ticks." }
      ]
    },
    { name: "BINGO_SUB_SPARE",
      desc: "Bingo substitute choice (bingo_hw_manager_slot_table): clusters searched first for the substitute of a fenced or parked slot, one bit per cluster (e.g. a cluster the program leaves empty as a cold spare). 0 = none. Write it before the first fence or park.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", name: "SPARE", resval: "0", desc: "Bit c: cluster c is a spare." }
      ]
    },
    { name: "BINGO_SUB_PART",
      desc: "Bingo substitute choice (bingo_hw_manager_slot_table): the partitions of every cluster, four bits per cluster (cluster c at [4c+3:4c]). A core of another cluster takes over the tasks of a fenced or parked core only if the two clusters share a partition; without one in its partitions the core is stuck (CERF degradation, or level 3). All ones = one partition. Write it before the first fence or park.",
      swaccess: "rw",
      hwaccess: "hro",
      fields: [
        { bits: "31:0", name: "PARTITION", resval: "0xffffffff", desc: "Bits [4c+3:4c]: the partitions of cluster c." }
      ]
    },
    { name: "BINGO_GEMM_SLOTS",
      desc: "Enable (31), forward private intermediate (30), pin explicit slots (29), optional pinned DMA (23:16), spare GEMM (15:8), home GEMM (7:0).",
      swaccess: "rw", hwaccess: "hro",
      fields: [{ bits: "31:0", name: "VALUE", resval: "0", desc: "Enable, forwarding/pin policy and optional pinned physical slots." }]
    },
    { name: "BINGO_GEMM_POOL_PTR",
      desc: "Base address of the per-cluster bingo_gemm_rec_pool_t scratch pool table (SW host-to-device metadata).",
      swaccess: "rw", hwaccess: "none",
      fields: [{ bits: "31:0", name: "VALUE", resval: "0", desc: "L3 address of the per-cluster scratch pool descriptor array." }]
    },
    { name: "BINGO_GEMM_POOL_CNT",
      desc: "Number of cluster entries in the bingo_gemm_rec_pool_t scratch pool table (SW host-to-device metadata).",
      swaccess: "rw", hwaccess: "none",
      fields: [{ bits: "31:0", name: "VALUE", resval: "0", desc: "Cluster entry count in the scratch pool descriptor array." }]
    },
  ]
}
