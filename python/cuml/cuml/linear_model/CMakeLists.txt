# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

set(cython_sources "")
add_module_gpu_default("linear_regression.pyx" ${linearregression_algo} ${linear_model_algo})
add_module_gpu_default("ridge.pyx" ${ridge_algo} ${linear_model_algo})
add_module_gpu_default("lars.pyx" ${solvers_algo} ${linear_model_algo})

if(NOT SINGLEGPU)
  list(APPEND cython_sources linear_regression_mg.pyx logistic_regression_mg.pyx ridge_mg.pyx)

endif()

rapids_cython_create_modules(
  CXX
  SOURCE_FILES "${cython_sources}"
  LINKED_LIBRARIES "${cuml_mg_libraries}" MODULE_PREFIX linear_model_
)
