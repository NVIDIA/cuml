#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Temporary overrides for https://github.com/rapidsai/nvforest/pull/301.
NVFOREST_PR_SHA=4264437c5da733ed86c845e02993caaff4530f9b
LIBNVFOREST_CHANNEL=$(rapids-get-pr-artifact nvforest 301 cpp conda "${NVFOREST_PR_SHA}")
NVFOREST_CHANNEL=$(rapids-get-pr-artifact nvforest 301 python conda "${NVFOREST_PR_SHA}")

RAPIDS_PREPENDED_CONDA_CHANNELS=("${LIBNVFOREST_CHANNEL}" "${NVFOREST_CHANNEL}")
export RAPIDS_PREPENDED_CONDA_CHANNELS

for channel in "${RAPIDS_PREPENDED_CONDA_CHANNELS[@]}"; do
    conda config --system --add channels "${channel}"
done
