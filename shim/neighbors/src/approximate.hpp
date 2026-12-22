#pragma once

#include <cstdint>
#include <memory>
#include <raft/core/handle.hpp>

#include "cumlrkt/support.hpp"
#include "neighbors_model.hpp"
#include "raftrkt/deposit.h"

namespace cumlrkt::neighbors {

struct search_parts {
  buffer<float> distances;
  buffer<int64_t> indices;
};

struct index_options {
  int32_t algorithm;
  int32_t metric;
  double p;
  int32_t nlist;
  int32_t nprobe;
  int32_t pq_dim;
  int32_t n_bits;
};

void require_algorithm_metric(int32_t algorithm, int32_t metric);

void require_index_options(const index_options& o);

void require_index_fits(const index_options& o, int64_t n, int64_t d);

std::unique_ptr<neighbors_model> built_model(const raft::handle_t& handle,
                                             const matrix<float, int64_t>& x,
                                             const index_options& o);

struct fit_deposits {
  rr_deposit* out;
  rr_deposit* model_out;
};

// Builds the index on copy (n x d, checked), deposits copy in out region 0,
// then publishes the index in model_out; returns its opaque bytes (0, and
// model_out untouched, under brute force).
int64_t publish_fit(const raft::handle_t& handle,
                    std::unique_ptr<buffer<float>>&& copy, int64_t n, int64_t d,
                    const index_options& o, const fit_deposits& into);

void require_model_matches(const neighbors_model& m,
                           const matrix<float, int64_t>& x, int32_t metric,
                           double p);

// Sorts each row by distance, refusing first a row the probed lists could
// not fill (its padding is non-finite); name is the query's name.
void ivf_finish(search_parts& found, int64_t m, int64_t width, bool descending,
                const char* name, rmm::cuda_stream_view stream);

search_parts ivf_searched(const raft::handle_t& handle, neighbors_model& model,
                          float* query, int64_t m, int64_t width,
                          const char* name);

search_parts rbc_searched(const raft::handle_t& handle,
                          const neighbors_model& model, const float* query,
                          int64_t m, int64_t width);

}  // namespace cumlrkt::neighbors
