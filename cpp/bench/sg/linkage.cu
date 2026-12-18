/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "benchmark.cuh"

#include <cuml/cluster/linkage.hpp>
#include <cuml/common/distance_type.hpp>
#include <cuml/common/logger.hpp>

#include <utility>

namespace ML {
namespace Bench {
namespace linkage {

struct Params {
  DatasetParams data;
  BlobsParams blobs;
};

template <typename D>
class Linkage : public BlobsFixture<D> {
 public:
  Linkage(const std::string& name, const Params& p) : BlobsFixture<D>(name, p.data, p.blobs) {}

 protected:
  void runBenchmark(::benchmark::State& state) override
  {
    using MLCommon::Bench::CudaEventTimer;
    if (!this->params.rowMajor) {
      state.SkipWithError("Single-Linkage only supports row-major inputs");
    }

    this->loopOnState(state, [this]() {
      ML::linkage::single_linkage(*this->handle,
                                  this->data.X.data(),
                                  this->params.nrows,
                                  this->params.ncols,
                                  50,
                                  ML::distance::DistanceType::L2SqrtExpanded,
                                  children,
                                  labels);
    });
  }

  void allocateTempBuffers(const ::benchmark::State& state) override
  {
    this->alloc(labels, this->params.nrows);
    this->alloc(children, (this->params.nrows - 1) * 2);
  }

  void deallocateTempBuffers(const ::benchmark::State& state) override
  {
    this->dealloc(labels, this->params.nrows);
    this->dealloc(children, (this->params.nrows - 1) * 2);
  }

 private:
  int* labels;
  int* children;
};

std::vector<Params> getInputs()
{
  std::vector<Params> out;
  Params p;
  p.data.rowMajor                          = true;
  p.blobs.cluster_std                      = 5.0;
  p.blobs.shuffle                          = false;
  p.blobs.center_box_min                   = -10.0;
  p.blobs.center_box_max                   = 10.0;
  p.blobs.seed                             = 12345ULL;
  std::vector<std::pair<int, int>> rowcols = {
    {35000, 128},
    {16384, 128},
    {12288, 128},
    {8192, 128},
    {4096, 128},
  };
  for (auto& rc : rowcols) {
    p.data.nrows = rc.first;
    p.data.ncols = rc.second;
    for (auto nclass : std::vector<int>({1})) {
      p.data.nclasses = nclass;
      out.push_back(p);
    }
  }
  return out;
}

ML_BENCH_REGISTER(Params, Linkage<float>, "blobs", getInputs());

}  // namespace linkage
}  // end namespace Bench
}  // end namespace ML
