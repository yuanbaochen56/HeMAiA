# Copyright 2025 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# The stacked GEMM of gemm_stacked_1cluster on both clusters, every data move on
# the cluster's DM core (iDMA) and both GEMMs on core 0. The software runtime runs
# the same kernels on the same graph
# (offload_bingo_sw/single_chip/workloads/gemm_stacked_2cluster).
#   -DBINGO_GEMM_OVERLAP=1   leave out the Gemm_D1 -> Load_B2 edge, so Load_B2
#                            overlaps Gemm_D1 (the default graph has the edge)

#   -DBINGO_GEMM_RECOVERY=copy|forward   register the cluster-0 pair for hardware recovery
#                                      and give cluster 1 a distinct data set
#   -DBINGO_GEMM_LARGE        use the 128x512x128 then 128x128x32 workload
# Usage of absolute paths is required to externally include this Makefile
MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
HOST_APP_TYPE = offload_bingo_hw
CHIP_TYPE     = single_chip
WORKLOAD      = gemm_stacked_2cluster
DEV_APP       = snax-bingo-offload
SRCS = ../../src/offload_bingo_hw.c
BINGO_HOST ?= 1 # True to include the bingo runtime
INCL_DEVICE_BINARY ?= 1 # True to include the device binary

# DATA
DATA_CFG ?= $(MK_DIR)/$(if $(filter -DBINGO_GEMM_LARGE,$(USER_FLAGS)),params_large.hjson,params.hjson)
DATA_H = $(MK_DIR)/gemm_data.h
OFFLOAD_H = $(MK_DIR)/offload_bingo_hw.h
BENDER   = bender
SNITCH_ROOT = $(shell $(BENDER) path snitch_cluster)
PLATFORM_H = $(MK_DIR)/../../../../../../../../target/sw/shared/platform/generated/occamy.h
GEMM_OVERLAP = $(or $(patsubst -DBINGO_GEMM_OVERLAP=%,%,$(filter -DBINGO_GEMM_OVERLAP=%,$(USER_FLAGS))),0)
GEMM_RECOVERY = $(or $(patsubst -DBINGO_GEMM_RECOVERY=%,%,$(filter -DBINGO_GEMM_RECOVERY=%,$(USER_FLAGS))),off)
GEMM_CONFIG = $(MK_DIR)/build/gemm_config
GEMM_COMPILER = $(MK_DIR)/../../../../../../../../target/sw/host/runtime/libbingo/mini_compiler

# Regenerate when switching between graph policies or parameter files.
$(DATA_H) $(OFFLOAD_H): $(MK_DIR)/main_bingo.py $(DATA_CFG) $(PLATFORM_H) $(GEMM_CONFIG) \
    $(MK_DIR)/../gemm_stacked_1cluster/gemm_datagen.py $(GEMM_COMPILER)/bingo_dfg.py $(GEMM_COMPILER)/bingo_gemm_recovery.py
	python3 $(MK_DIR)/main_bingo.py \
		--output_dir $(MK_DIR) \
		--data_h $(DATA_H) \
		-c $(DATA_CFG) \
		--hwcfg $(SNITCH_ROOT)/target/snitch_cluster/cfg/snax_versacore_to_cluster.hjson \
		--platformcfg $(PLATFORM_H) \
		--overlap $(GEMM_OVERLAP) --recovery $(GEMM_RECOVERY)

$(GEMM_CONFIG): FORCE_GEMM_CONFIG
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(GEMM_OVERLAP) $(GEMM_RECOVERY) $(DATA_CFG)' | cmp -s - $@ || printf '%s\n' '$(GEMM_OVERLAP) $(GEMM_RECOVERY) $(DATA_CFG)' > $@
.PHONY: FORCE_GEMM_CONFIG
FORCE_GEMM_CONFIG:

###############
# Build settings
###############
INCDIRS += $(MK_DIR)
PARTIAL_OUTPUTS += $(DATA_H)
PARTIAL_OUTPUTS += $(OFFLOAD_H)

.PHONY: clean-data clean-offload clean

clean-data:
	rm -f $(DATA_H)

clean-offload:
	rm -rf $(OFFLOAD_H)
	rm -rf *.png
	rm -rf *.csv
clean: clean-data clean-offload

gen-data: $(DATA_H)

gen-offload: $(OFFLOAD_H)

include ../../../../common.mk
