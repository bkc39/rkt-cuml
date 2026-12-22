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

// rbc_build_index loses its index on a throw (U-N15): refuse what it refuses
// before the call.
rbc_index built_rbc(const raft::handle_t& handle,
                    const matrix<float, int64_t>& x, int32_t metric);

std::unique_ptr<neighbors_model> built_model(const raft::handle_t& handle,
                                             const matrix<float, int64_t>& x,
                                             const index_options& o);

struct fit_deposits {
  rr_deposit* out;
  rr_deposit* model_out;
};

int64_t publish_fit(const raft::handle_t& handle,
                    std::unique_ptr<buffer<float>>&& copy, int64_t n, int64_t d,
                    const index_options& o, const fit_deposits& into);

void require_model_matches(const neighbors_model& m,
                           const matrix<float, int64_t>& x, int32_t metric,
                           double p);

// A row the probed lists could not fill is padded with non-finite distances.
void ivf_finish(search_parts& found, int64_t m, int64_t width, bool descending,
                const char* name, rmm::cuda_stream_view stream);

search_parts ivf_searched(const raft::handle_t& handle, neighbors_model& model,
                          float* query, int64_t m, int64_t width,
                          const char* name);

search_parts rbc_searched(const raft::handle_t& handle,
                          const neighbors_model& model, const float* query,
                          int64_t m, int64_t width);

}  // namespace cumlrkt::neighbors
