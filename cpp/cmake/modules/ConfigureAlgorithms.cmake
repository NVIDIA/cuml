# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

set(CUML_USE_RAFT_NN OFF)

if(CUML_ALGORITHMS STREQUAL "ALL")
  # Building everything is the same as selecting every group and every standalone algorithm. All
  # `<name>_algo` variables, and the linking options that depend on them, are derived below.
  set(_cuml_selected_algo_groups
      cluster
      datasets
      decomposition
      ensemble
      explainer
      knn
      linear_model
      manifold
      metrics
      svm
      treeshap
  )
else()

  # Initial configurable version only supports single GPU and no example compilation
  set(SINGLEGPU ON)
  set(BUILD_CUML_BENCH OFF)
  set(BUILD_CUML_EXAMPLES OFF)

  set(_cuml_selected_algo_groups ${CUML_ALGORITHMS})
endif()

foreach(algo ${_cuml_selected_algo_groups})
  string(TOLOWER ${algo} lower_algo)
  set(${lower_algo}_algo ON)
endforeach()

# Set groups of algorithms based on include/scikit-learn #######

if(cluster_algo)
  set(dbscan_algo ON)
  set(hdbscan_algo ON)
  set(kmeans_algo ON)
  set(hierarchicalclustering_algo ON)
  set(spectralclustering_algo ON)
endif()

if(decomposition_algo)
  set(pca_algo ON)
  set(tsvd_algo ON)
endif()

if(ensemble_algo)
  set(randomforest_algo ON)
  set(isolationforest_algo ON)
endif()

# todo: organize linear model headers better
if(linear_model_algo)
  set(linearregression_algo ON)
  set(ridge_algo ON)
  set(lasso_algo ON)
  set(logisticregression_algo ON)

  # we need solvers for ridge, lasso, logistic
  set(solvers_algo ON)
endif()

if(manifold_algo)
  set(tsne_algo ON)
  set(umap_algo ON)
endif()

if(treeshap_algo)
  set(LINK_TREELITE ON)
endif()

if(hdbscan_algo)
  set(hierarchicalclustering_algo ON)
endif()

if(hdbscan_algo
   OR tsne_algo
   OR umap_algo
)
  set(knn_algo ON)
endif()

if(tsne_algo)
  set(LINK_CUFFT ON)
endif()

if(knn_algo)
  set(CUML_USE_RAFT_NN ON)
endif()

if(randomforest_algo)
  set(decisiontree_algo ON)
  set(LINK_TREELITE ON)
  set(LINK_NVFOREST ON)
endif()

if(isolationforest_algo)
  set(decisiontree_algo ON)
  set(LINK_TREELITE ON)
endif()

if(hierarchicalclustering_algo OR kmeans_algo)
  set(metrics_algo ON)
endif()

if(dbscan_algo
   OR hdbscan_algo
   OR kmeans_algo
   OR knn_algo
   OR metrics_algo
   OR svm_algo
   OR tsne_algo
   OR umap_algo
)
  set(LINK_CUVS ON)
endif()

# Collect every enabled fine-grained algorithm, for example `pca_algo` or `kmeans_algo`, into
# `cuml_selected_algos`.
set(cuml_selected_algos "")
foreach(algo IN ITEMS
                      datasets
                      dbscan
                      decisiontree
                      explainer
                      hdbscan
                      hierarchicalclustering
                      isolationforest
                      kmeans
                      knn
                      lasso
                      linearregression
                      logisticregression
                      metrics
                      pca
                      randomforest
                      ridge
                      solvers
                      spectralclustering
                      svm
                      treeshap
                      tsne
                      tsvd
                      umap
)
  if(${algo}_algo)
    list(APPEND cuml_selected_algos ${algo}_algo)
  endif()
endforeach()
