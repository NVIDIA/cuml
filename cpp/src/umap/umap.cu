/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "umap.cuh"

#include <rmm/device_buffer.hpp>

namespace ML {
namespace UMAP {

void find_ab(const raft::handle_t& handle, UMAPParams* params)
{
  cudaStream_t stream = handle.get_stream().get();
  UMAPAlgo::find_ab(params, stream);
}

std::unique_ptr<raft::sparse::COO<float, int>> get_graph(
  const raft::handle_t& handle,
  float* X,  // input matrix
  float* y,  // labels
  int n,
  int d,
  knn_indices_dense_t* knn_indices,  // precomputed indices
  float* knn_dists,                  // precomputed distances
  UMAPParams* params)
{
  if (dispatch_to_uint64_t(n, params->n_neighbors, params->n_components))
    return _get_graph<uint64_t>(handle, X, y, n, d, knn_indices, knn_dists, params);
  else
    return _get_graph<int>(handle, X, y, n, d, knn_indices, knn_dists, params);
}

static void refine_graph(const raft::handle_t& handle,
                         int n,
                         int d,
                         raft::sparse::COO<float>* graph,
                         UMAPParams* params,
                         float* embeddings,
                         int init,
                         bool reuse_weights)
{
  RAFT_EXPECTS(graph != nullptr && graph->nnz > 0, "Expected a nonempty UMAP graph");
  RAFT_EXPECTS(graph->n_rows == n && graph->n_cols == n,
               "Expected a %d x %d UMAP graph, got %d x %d",
               n,
               n,
               graph->n_rows,
               graph->n_cols);

  // A supplied graph need not have been built with params->n_neighbors.
  if (graph->nnz > std::numeric_limits<int>::max() ||
      dispatch_to_uint64_t(n, params->n_neighbors, params->n_components)) {
    UMAPAlgo::_refine<float, uint64_t, TPB_X>(
      handle, n, d, graph, params, embeddings, init, reuse_weights);
  } else {
    UMAPAlgo::_refine<float, int, TPB_X>(
      handle, n, d, graph, params, embeddings, init, reuse_weights);
  }
}

void refine(const raft::handle_t& handle,
            float* X,
            int n,
            int d,
            raft::sparse::COO<float>* graph,
            UMAPParams* params,
            float* embeddings)
{
  refine_graph(handle, n, d, graph, params, embeddings, /*init=*/2, /*reuse_weights=*/false);
}

void init_and_refine(const raft::handle_t& handle,
                     float* X,
                     int n,
                     int d,
                     raft::sparse::COO<float>* graph,
                     UMAPParams* params,
                     float* embeddings)
{
  refine_graph(handle, n, d, graph, params, embeddings, params->init, /*reuse_weights=*/false);
}

void init_and_refine(const raft::handle_t& handle,
                     int n,
                     int d,
                     std::unique_ptr<raft::sparse::COO<float>> graph,
                     UMAPParams* params,
                     float* embeddings)
{
  refine_graph(handle, n, d, graph.get(), params, embeddings, params->init, /*reuse_weights=*/true);
}

void fit(const raft::handle_t& handle,
         float* X,
         float* y,
         int n,
         int d,
         knn_indices_dense_t* knn_indices,
         float* knn_dists,
         UMAPParams* params,
         std::unique_ptr<rmm::device_buffer>& embeddings,
         raft::host_coo_matrix<float, int, int, uint64_t>& graph,
         float* sigmas,
         float* rhos)
{
  if (dispatch_to_uint64_t(n, params->n_neighbors, params->n_components))
    _fit<uint64_t>(
      handle, X, y, n, d, knn_indices, knn_dists, params, embeddings, graph, sigmas, rhos);
  else
    _fit<int>(handle, X, y, n, d, knn_indices, knn_dists, params, embeddings, graph, sigmas, rhos);
}

void fit_sparse(const raft::handle_t& handle,
                int* indptr,
                int* indices,
                float* data,
                size_t nnz,
                float* y,
                int n,
                int d,
                int* knn_indices,
                float* knn_dists,
                UMAPParams* params,
                std::unique_ptr<rmm::device_buffer>& embeddings,
                raft::host_coo_matrix<float, int, int, uint64_t>& graph)
{
  if (dispatch_to_uint64_t(n, params->n_neighbors, params->n_components))
    _fit_sparse<uint64_t>(handle,
                          indptr,
                          indices,
                          data,
                          nnz,
                          y,
                          n,
                          d,
                          knn_indices,
                          knn_dists,
                          params,
                          embeddings,
                          graph);
  else
    _fit_sparse<int>(handle,
                     indptr,
                     indices,
                     data,
                     nnz,
                     y,
                     n,
                     d,
                     knn_indices,
                     knn_dists,
                     params,
                     embeddings,
                     graph);
}

void transform(const raft::handle_t& handle,
               float* X,
               int n,
               int d,
               float* orig_X,
               int orig_n,
               float* embedding,
               int embedding_n,
               UMAPParams* params,
               float* transformed)
{
  if (dispatch_to_uint64_t(n, params->n_neighbors, params->n_components))
    _transform<uint64_t>(
      handle, X, n, d, orig_X, orig_n, embedding, embedding_n, params, transformed);
  else
    _transform<int>(handle, X, n, d, orig_X, orig_n, embedding, embedding_n, params, transformed);
}

void transform_sparse(const raft::handle_t& handle,
                      int* indptr,
                      int* indices,
                      float* data,
                      size_t nnz,
                      int n,
                      int d,
                      int* orig_x_indptr,
                      int* orig_x_indices,
                      float* orig_x_data,
                      size_t orig_nnz,
                      int orig_n,
                      float* embedding,
                      int embedding_n,
                      UMAPParams* params,
                      float* transformed)
{
  if (dispatch_to_uint64_t(n, params->n_neighbors, params->n_components))
    _transform_sparse<uint64_t>(handle,
                                indptr,
                                indices,
                                data,
                                nnz,
                                n,
                                d,
                                orig_x_indptr,
                                orig_x_indices,
                                orig_x_data,
                                orig_nnz,
                                orig_n,
                                embedding,
                                embedding_n,
                                params,
                                transformed);
  else
    _transform_sparse<int>(handle,
                           indptr,
                           indices,
                           data,
                           nnz,
                           n,
                           d,
                           orig_x_indptr,
                           orig_x_indices,
                           orig_x_data,
                           orig_nnz,
                           orig_n,
                           embedding,
                           embedding_n,
                           params,
                           transformed);
}

void inverse_transform(const raft::handle_t& handle,
                       float* inv_transformed,
                       int n,
                       int n_features,
                       float* orig_X,
                       int orig_n,
                       int* graph_rows,
                       int* graph_cols,
                       float* graph_vals,
                       int nnz,
                       float* sigmas,
                       float* rhos,
                       UMAPParams* params,
                       int n_epochs)
{
  // For inverse transform, n_features could be large, so use int for nnz type
  _inverse_transform<int>(handle,
                          inv_transformed,
                          n,
                          n_features,
                          orig_X,
                          orig_n,
                          graph_rows,
                          graph_cols,
                          graph_vals,
                          nnz,
                          sigmas,
                          rhos,
                          params,
                          n_epochs);
}

}  // namespace UMAP
}  // namespace ML
