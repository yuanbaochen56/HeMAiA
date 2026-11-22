// Author: Fanchen Kong <fanchen.kong@kuleuven.be>
`include "common_cells/registers.svh"

module occamy_quad_periph import occamy_quad_periph_reg_pkg::*; #(
  parameter BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER = 4,
  parameter BINGO_HW_MANAGER_NR_CLUSTER = 1,
  parameter REG_WIDTH = 32,
  parameter type reg_req_t = logic,
  parameter type reg_rsp_t = logic,
  parameter type reg_data_t = logic [REG_WIDTH-1:0]
) (
  input clk_i,
  input rst_ni,

  // Below Register interface can be changed
  input  reg_req_t reg_req_i,
  output reg_rsp_t reg_rsp_o,
  // To HW
  // Task Description Fetch
  output logic [47:0] bingo_hw_manager_task_list_base_addr_o,
  output reg_data_t bingo_hw_manager_num_task_o,
  output reg_data_t bingo_hw_manager_start_o,
  input  reg_data_t bingo_hw_manager_reset_start_i,
  input  logic        bingo_hw_manager_reset_start_en_i,
  // Power Management
  output logic [47:0] bingo_hw_manager_pm_base_addr_o,
  output reg_data_t bingo_hw_manager_enable_idle_pm_o,
  output reg_data_t bingo_hw_manager_idle_power_level_o,
  output reg_data_t bingo_hw_manager_boost_power_level_o,
  output reg_data_t bingo_hw_manager_idle_entry_delay_o,
  output reg_data_t bingo_hw_manager_access_wake_hold_o,
  output reg_data_t bingo_hw_manager_recovery_hold_o,
  output reg_data_t bingo_hw_manager_pm_access_level_o,
  output reg_data_t bingo_hw_manager_norm_power_level_o,
  output reg_data_t [BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER-1:0][BINGO_HW_MANAGER_NR_CLUSTER-1:0] bingo_hw_manager_core_power_domain_o,
  // Conditional execution (CERF)
  output logic        cerf_write_en_o,
  output logic [31:0] cerf_write_data_o,
  input  logic [31:0] cerf_state_i,
  // DVFS: mode select, CLINT doorbell address, host ack, published request
  output reg_data_t   bingo_hw_manager_pm_mode_o,
  output logic [47:0] bingo_hw_manager_dvfs_clint_msip_addr_o,
  output reg_data_t   bingo_hw_manager_dvfs_ack_o,
  input  reg_data_t   bingo_hw_manager_dvfs_request_i,
  // Bingo status (read-only registers)
  input  logic        bingo_hw_manager_replay_stuck_i,
  input  logic        bingo_hw_manager_remote_done_mismatch_i,
  input  logic        bingo_hw_manager_remote_timeout_i,
  output reg_data_t   bingo_hw_manager_remote_proxy_timeout_o,
  // Bingo core parking (bit core + cluster * cores per cluster)
  output reg_data_t   bingo_hw_manager_park_req_o,
  input  reg_data_t   bingo_hw_manager_park_fail_i,
  // Bingo CERF degradation table (index: core type)
  output logic [NumBingoCoreTypes-1:0]      bingo_hw_manager_cerf_fb_en_o,
  output logic [NumBingoCoreTypes-1:0][4:0] bingo_hw_manager_cerf_fb_clear_o,
  output logic [NumBingoCoreTypes-1:0][4:0] bingo_hw_manager_cerf_fb_set_o,
  input  logic [NumBingoCoreTypes-1:0]      bingo_hw_manager_cerf_fb_evt_i,
  // Bingo fault precursors (late threshold, policy, halving epoch, clear;
  // at-risk slots, same bits as park)
  output reg_data_t   bingo_hw_manager_risk_late_o,
  output reg_data_t   bingo_hw_manager_risk_policy_o,
  output reg_data_t   bingo_hw_manager_risk_epoch_o,
  output reg_data_t   bingo_hw_manager_risk_confirm_o,
  output logic [NumBingoCoreTypes-1:0][31:0] bingo_hw_manager_wd_type_h_o,
  output logic [NumBingoCoreTypes-1:0][31:0] bingo_hw_manager_wd_type_c_o,
  output logic [31:0] bingo_hw_manager_wd_adapt_o,
  output logic [31:0] bingo_hw_manager_wd_late_o,
  // Fence fallback: core types that take no substitute (0 = off)
  output logic [NumBingoCoreTypes-1:0]      bingo_hw_manager_fence_fb_o,
  // Task-time estimates: one-cycle write pulse and entry, class, type (BINGO_WD_EST)
  output logic        bingo_hw_manager_wd_est_we_o,
  output logic [31:0] bingo_hw_manager_wd_est_data_o,
  // Total-time budget (BINGO_WD_BUDGET)
  output logic [31:0] bingo_hw_manager_wd_budget_o,
  // Substitute choice: spare clusters (BINGO_SUB_SPARE), partitions (BINGO_SUB_PART)
  output logic [31:0] bingo_gemm_slots_o,
  output logic [31:0] bingo_gemm_first_o,
  output logic [31:0] bingo_gemm_second_o,
  output logic [31:0] bingo_hw_manager_sub_spare_o,
  output logic [31:0] bingo_hw_manager_sub_part_o,
  output reg_data_t   bingo_hw_manager_risk_clear_o,
  input  reg_data_t   bingo_hw_manager_risk_i,
  output logic       bingo_evlog_enable_o,
  output logic [31:0] bingo_evlog_clear_o,
  output logic [31:0] bingo_evlog_pop_o,
  input logic [63:0] bingo_evlog_head_i,
  input logic [31:0] bingo_evlog_count_i,
  input logic [15:0] bingo_evlog_dropped_i,
  // Bingo boost choice (policy, credit per lost core, minimum load)
  output reg_data_t   bingo_hw_manager_boost_policy_o,
  input  logic [5:0]  bingo_hw_manager_remote_link_error_i,
  input  logic [2:0]  bingo_hw_manager_bus_error_i,
  input  logic [BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER-1:0][BINGO_HW_MANAGER_NR_CLUSTER-1:0] bingo_hw_manager_core_dead_suspect_i,
  input  logic [BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER-1:0][BINGO_HW_MANAGER_NR_CLUSTER-1:0] bingo_hw_manager_core_fenced_i,
  input  logic [BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER-1:0][BINGO_HW_MANAGER_NR_CLUSTER-1:0] bingo_hw_manager_replay_blocked_i,
  // A ready task waits for the host (non-blocking poll of the ready/done queue)
  input  logic        bingo_hw_manager_host_ready_pending_i,
  // Bingo power-domain counters, five per cluster domain (BINGO_PM_COUNT)
  input  logic [NumBingoPmCounts-1:0][31:0] bingo_hw_manager_pm_count_i
);

  occamy_quad_periph_hw2reg_t hw2reg;
  occamy_quad_periph_reg2hw_t reg2hw;
  // Task Description
  assign bingo_hw_manager_task_list_base_addr_o[31:0] = reg2hw.task_desc_list_base_addr_lo.q;
  assign bingo_hw_manager_task_list_base_addr_o[47:32] = reg2hw.task_desc_list_base_addr_hi.q[15:0];
  assign bingo_hw_manager_num_task_o = reg2hw.num_task.q;
  assign bingo_hw_manager_start_o = reg2hw.start_bingo_hw_manager.q;
  assign hw2reg.start_bingo_hw_manager.d  = bingo_hw_manager_reset_start_i;
  assign hw2reg.start_bingo_hw_manager.de = bingo_hw_manager_reset_start_en_i;
  // Power Management
  assign bingo_hw_manager_pm_base_addr_o[31:0] = reg2hw.pm_base_addr_lo.q;
  assign bingo_hw_manager_pm_base_addr_o[47:32] = reg2hw.pm_base_addr_hi.q[15:0];
  assign bingo_hw_manager_enable_idle_pm_o = reg2hw.en_idle_pm.q;
  assign bingo_hw_manager_idle_power_level_o = reg2hw.idle_power_level.q;
  assign bingo_hw_manager_boost_power_level_o = reg2hw.boost_power_level.q;
  assign bingo_hw_manager_idle_entry_delay_o  = reg2hw.idle_entry_delay.q;
  assign bingo_hw_manager_access_wake_hold_o  = reg2hw.access_wake_hold.q;
  assign bingo_hw_manager_recovery_hold_o = reg2hw.bingo_recovery_hold.q;
  assign bingo_hw_manager_pm_access_level_o = reg2hw.bingo_pm_access_level.q;
  assign bingo_hw_manager_norm_power_level_o = reg2hw.norm_power_level.q;
  always_comb begin
    for (int core = 0; core < BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER; core++) begin
      for (int cluster = 0; cluster < BINGO_HW_MANAGER_NR_CLUSTER; cluster++) begin
        bingo_hw_manager_core_power_domain_o[core][cluster] = reg2hw.core_power_domain[core + cluster*BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER].q;
      end
    end
  end
  // Conditional execution (CERF)
  assign cerf_write_data_o = reg2hw.cerf_state.q;
  assign cerf_write_en_o   = reg2hw.cerf_write_en.q;
  // Auto-clear write_en: HW writes 0 back after latch takes effect
  assign hw2reg.cerf_write_en.d  = '0;
  assign hw2reg.cerf_write_en.de = reg2hw.cerf_write_en.q;
  // CERF_STATUS: HW writes actual controller state for SW read-back
  assign hw2reg.cerf_status.d  = cerf_state_i;
  assign hw2reg.cerf_status.de = 1'b1;  // always update
  // DVFS: SW->HW config
  assign bingo_hw_manager_pm_mode_o = reg2hw.pm_mode.q;
  assign bingo_hw_manager_dvfs_clint_msip_addr_o[31:0]  = reg2hw.dvfs_clint_msip_addr_lo.q;
  assign bingo_hw_manager_dvfs_clint_msip_addr_o[47:32] = reg2hw.dvfs_clint_msip_addr_hi.q[15:0];
  assign bingo_hw_manager_dvfs_ack_o = reg2hw.dvfs_ack.q;
  // DVFS_REQUEST: HW publishes the request for SW read-back (always update)
  assign hw2reg.dvfs_request.d  = bingo_hw_manager_dvfs_request_i;
  assign hw2reg.dvfs_request.de = 1'b1;
  // Bingo status: always update. Core bitmaps use the CORE_POWER_DOMAIN order
  // (bit core + cluster * BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER).
  if (BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER * BINGO_HW_MANAGER_NR_CLUSTER > REG_WIDTH) begin : gen_bingo_status_check
    $error("BINGO_CORE_DEAD_SUSPECT / BINGO_CORE_FENCED hold at most %0d bingo slots", REG_WIDTH);
  end
  assign hw2reg.bingo_status.replay_stuck.d          = bingo_hw_manager_replay_stuck_i;
  assign hw2reg.bingo_status.replay_stuck.de         = 1'b1;
  assign hw2reg.bingo_status.remote_done_mismatch.d  = bingo_hw_manager_remote_done_mismatch_i;
  assign hw2reg.bingo_status.remote_timeout.d        = bingo_hw_manager_remote_timeout_i;
  assign hw2reg.bingo_status.remote_timeout.de       = 1'b1;
  assign bingo_hw_manager_remote_proxy_timeout_o     = reg2hw.remote_proxy_timeout.q;
  assign bingo_hw_manager_park_req_o                 = reg2hw.bingo_park_req.q;
  assign hw2reg.bingo_park_fail.d                    = bingo_hw_manager_park_fail_i;
  assign hw2reg.bingo_park_fail.de                   = 1'b1;
  assign bingo_hw_manager_cerf_fb_en_o               = reg2hw.bingo_cerf_fb_en.q;
  for (genvar t = 0; t < NumBingoCoreTypes; t++) begin : gen_bingo_cerf_fb_map
    assign bingo_hw_manager_cerf_fb_clear_o[t] = reg2hw.bingo_cerf_fb_map[t].clear_group.q;
    assign bingo_hw_manager_cerf_fb_set_o[t]   = reg2hw.bingo_cerf_fb_map[t].set_group.q;
  end
  assign hw2reg.bingo_cerf_fb_evt.d                  = bingo_hw_manager_cerf_fb_evt_i;
  assign hw2reg.bingo_cerf_fb_evt.de                 = 1'b1;
  assign bingo_hw_manager_risk_late_o                = reg2hw.bingo_risk_late.q;
  assign bingo_hw_manager_risk_policy_o              = reg2hw.bingo_risk_policy.q;
  assign bingo_hw_manager_risk_epoch_o               = reg2hw.bingo_risk_epoch.q;
  assign bingo_hw_manager_risk_confirm_o             = reg2hw.bingo_risk_confirm.q;
  // The watchdog CSR words, with the layout of bingo_hw_manager_pkg (the
  // register fields by name, reserved bits 0)
  assign bingo_hw_manager_wd_adapt_o = bingo_hw_manager_pkg::wd_adapt_csr_t'{
      floor:      reg2hw.bingo_wd_adapt.floor.q,
      warmup:     reg2hw.bingo_wd_adapt.warmup.q,
      sh_c:       reg2hw.bingo_wd_adapt.sh_c.q,
      sh_h:       reg2hw.bingo_wd_adapt.sh_h.q,
      load_guard: reg2hw.bingo_wd_adapt.load_guard.q,
      en:         reg2hw.bingo_wd_adapt.en.q
  };
  assign bingo_hw_manager_wd_late_o = bingo_hw_manager_pkg::wd_late_csr_t'{
      lfloor:     reg2hw.bingo_wd_late.lfloor.q,
      rsvd11:     1'b0,
      frac:       reg2hw.bingo_wd_late.frac.q,
      moved_sh:   reg2hw.bingo_wd_late.moved_sh.q,
      local_only: reg2hw.bingo_wd_late.local_only.q,
      rsvd4:      2'b0,
      sh_l:       reg2hw.bingo_wd_late.sh_l.q,
      en:         reg2hw.bingo_wd_late.en.q
  };
  assign bingo_hw_manager_fence_fb_o = reg2hw.bingo_fence_fb.q;
  // A write of BINGO_WD_EST updates all three fields: the entry's qe is the pulse
  assign bingo_hw_manager_wd_est_we_o   = reg2hw.bingo_wd_est.entry.qe;
  assign bingo_hw_manager_wd_est_data_o = bingo_hw_manager_pkg::wd_est_wr_t'{
      rsvd20:     12'b0,
      core_type:  reg2hw.bingo_wd_est.core_type.q,
      rsvd15:     1'b0,
      wd_class:   reg2hw.bingo_wd_est.task_class.q,
      rsvd10:     2'b0,
      entry:      reg2hw.bingo_wd_est.entry.q
  };
  assign bingo_gemm_slots_o = reg2hw.bingo_gemm_slots.q;
  assign bingo_gemm_first_o = reg2hw.bingo_gemm_first.q;
  assign bingo_gemm_second_o = reg2hw.bingo_gemm_second.q;
  assign bingo_hw_manager_sub_spare_o = reg2hw.bingo_sub_spare.q;
  assign bingo_hw_manager_sub_part_o  = reg2hw.bingo_sub_part.q;
  assign bingo_hw_manager_wd_budget_o = bingo_hw_manager_pkg::wd_budget_csr_t'{
      bfloor:     reg2hw.bingo_wd_budget.bfloor.q,
      rsvd8:      4'b0,
      est_floor:  reg2hw.bingo_wd_budget.est_floor.q,
      frac_b:     reg2hw.bingo_wd_budget.frac_b.q,
      sh_b:       reg2hw.bingo_wd_budget.sh_b.q,
      action:     reg2hw.bingo_wd_budget.action.q,
      en:         reg2hw.bingo_wd_budget.en.q
  };
  for (genvar t = 0; t < NumBingoCoreTypes; t++) begin : gen_bingo_wd_type
    assign bingo_hw_manager_wd_type_h_o[t] = reg2hw.bingo_wd_type_h[t].q;
    assign bingo_hw_manager_wd_type_c_o[t] = reg2hw.bingo_wd_type_c[t].q;
  end
  assign bingo_hw_manager_risk_clear_o               = reg2hw.bingo_risk_clear.q;
  assign hw2reg.bingo_risk.d                         = bingo_hw_manager_risk_i;
  assign hw2reg.bingo_risk.de                        = 1'b1;
  assign bingo_evlog_enable_o = reg2hw.bingo_evlog_ctrl.q;
  assign bingo_evlog_clear_o = reg2hw.bingo_evlog_clear.q;
  assign bingo_evlog_pop_o = reg2hw.bingo_evlog_pop.q;
  assign hw2reg.bingo_evlog_count.d = bingo_evlog_count_i;
  assign hw2reg.bingo_evlog_count.de = 1'b1;
  assign hw2reg.bingo_evlog_dropped.d = bingo_evlog_dropped_i;
  assign hw2reg.bingo_evlog_dropped.de = 1'b1;
  assign hw2reg.bingo_evlog_lo.d = bingo_evlog_head_i[31:0];
  assign hw2reg.bingo_evlog_lo.de = 1'b1;
  assign hw2reg.bingo_evlog_hi.d = bingo_evlog_head_i[63:32];
  assign hw2reg.bingo_evlog_hi.de = 1'b1;
`ifndef SYNTHESIS
  // Test-only boundary: the print helper's first read, before its enable
  // branch or any UART output. Identical for the enabled/disabled image pair.
  always @(posedge clk_i) begin
    if (rst_ni && $test$plusargs("evlog_check") && reg_req_i.valid &&
        reg_rsp_o.ready && !reg_req_i.write &&
        reg_req_i.addr[BlockAw-1:0] == OCCAMY_QUAD_PERIPH_BINGO_EVLOG_CTRL_OFFSET)
      $display("[EVLOG_BEGIN] %0t", $time);
  end
`endif
  assign bingo_hw_manager_boost_policy_o             = reg2hw.bingo_boost_policy.q;
  assign hw2reg.bingo_status.remote_done_mismatch.de = 1'b1;
  assign hw2reg.bingo_status.remote_link_error.d     = bingo_hw_manager_remote_link_error_i;
  assign hw2reg.bingo_status.remote_link_error.de    = 1'b1;
  assign hw2reg.bingo_status.bus_error.d             = bingo_hw_manager_bus_error_i;
  assign hw2reg.bingo_status.bus_error.de            = 1'b1;
  always_comb begin
    hw2reg.bingo_core_dead_suspect.d = '0;
    hw2reg.bingo_core_fenced.d       = '0;
    hw2reg.bingo_replay_blocked.d    = '0;
    for (int core = 0; core < BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER; core++) begin
      for (int cluster = 0; cluster < BINGO_HW_MANAGER_NR_CLUSTER; cluster++) begin
        if (core + cluster*BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER < REG_WIDTH) begin
          hw2reg.bingo_core_dead_suspect.d[core + cluster*BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER] =
            bingo_hw_manager_core_dead_suspect_i[core][cluster];
          hw2reg.bingo_core_fenced.d[core + cluster*BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER] =
            bingo_hw_manager_core_fenced_i[core][cluster];
          hw2reg.bingo_replay_blocked.d[core + cluster*BINGO_HW_MANAGER_NR_CORE_PER_CLUSTER] =
            bingo_hw_manager_replay_blocked_i[core][cluster];
        end
      end
    end
  end
  assign hw2reg.bingo_core_dead_suspect.de = 1'b1;
  assign hw2reg.bingo_core_fenced.de       = 1'b1;
  assign hw2reg.bingo_replay_blocked.de    = 1'b1;
  assign hw2reg.bingo_host_ready_pending.d  = bingo_hw_manager_host_ready_pending_i;
  assign hw2reg.bingo_host_ready_pending.de = 1'b1;
  for (genvar i = 0; i < NumBingoPmCounts; i++) begin : gen_bingo_pm_count
    assign hw2reg.bingo_pm_count[i].d = bingo_hw_manager_pm_count_i[i];
  end
  occamy_quad_periph_reg_top #(
    .reg_req_t ( reg_req_t ),
    .reg_rsp_t ( reg_rsp_t  )
  ) i_quad_periph (

    .clk_i           ( clk_i           ),
    .rst_ni          ( rst_ni          ),

    .reg_req_i       ( reg_req_i       ),
    .reg_rsp_o       ( reg_rsp_o       ),

    .reg2hw          ( reg2hw          ),
    .hw2reg          ( hw2reg          ),
    .devmode_i       ( 1'b0            )
  );
endmodule