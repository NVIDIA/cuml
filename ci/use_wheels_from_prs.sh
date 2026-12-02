#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Temporary overrides for https://github.com/rapidsai/nvforest/pull/301.
NVFOREST_PR_SHA=4264437c5da733ed86c845e02993caaff4530f9b
NVFOREST_CUDA_SUFFIX=$(rapids-wheel-ctk-name-gen "${RAPIDS_CUDA_VERSION}")
LIBNVFOREST_WHEELHOUSE=$(rapids-get-pr-artifact nvforest 301 cpp wheel "${NVFOREST_PR_SHA}")
NVFOREST_WHEELHOUSE=$(rapids-get-pr-artifact nvforest 301 python wheel "${NVFOREST_PR_SHA}")

# Append to the constraints initialized by the caller.
cat >> "${PIP_CONSTRAINT}" <<EOF
libnvforest-${NVFOREST_CUDA_SUFFIX} @ file://$(echo "${LIBNVFOREST_WHEELHOUSE}"/libnvforest_*.whl)
nvforest-${NVFOREST_CUDA_SUFFIX} @ file://$(echo "${NVFOREST_WHEELHOUSE}"/nvforest_*.whl)
EOF
