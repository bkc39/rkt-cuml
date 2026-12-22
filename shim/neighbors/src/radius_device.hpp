#pragma once

#include <cstdint>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <vector>

#include "cumlrkt/support.hpp"
#include "knn_device.hpp"

namespace cumlrkt::neighbors {

inline constexpr int64_t most_radius_candidates = int64_t{1} << 27;

// eps_nn's lanes past a landmark's size carry float(INT64_MAX) as their
// distance, in range once the squared radius reaches it (U-N25).
inline constexpr float padding_sentinel = 0x1p63F;

// fl32(sqrt(INT64_MAX)); the least searched radius refused is the next float.
inline constexpr float padded_radius_bound = 3037000448.0F;

float pruning_allowance(double largest_norm, int64_t d, float radius);

float searched_radius(float radius, float allowance);

bool reaches_padding(float searched);

double largest_squared_norm(const float* x, int64_t n, int64_t d,
                            rmm::cuda_stream_view stream);

std::vector<int64_t> candidate_batches(const std::vector<int64_t>& indptr,
                                       int64_t budget);

void rebased(const int64_t* indptr, int64_t count, int64_t* out,
             rmm::cuda_stream_view stream);

struct radius_pairs {
  const float* query;
  const float* x;
  int64_t d;
  int64_t first_row;
  bool self;
  float e2;
};

void kept_counts(const radius_pairs& p, const int64_t* candidate_indptr,
                 const int64_t* candidates, int64_t rows, int64_t* counts,
                 rmm::cuda_stream_view stream);

struct radius_fill {
  const int64_t* offsets;
  int64_t* keys;
  float* data;
  bool distance;
};

void kept_fill(const radius_pairs& p, const int64_t* candidate_indptr,
               const int64_t* candidates, int64_t rows, const radius_fill& into,
               rmm::cuda_stream_view stream);

int64_t kept_offsets(int64_t* counts, int64_t m, rmm::cuda_stream_view stream);

void require_graph_entries(int64_t nnz);

// keys hold row * 2^32 + column, one per entry.
graph_parts sorted_graph(const int64_t* offsets, buffer<int64_t>&& keys,
                         buffer<float>&& data, int64_t m,
                         rmm::cuda_stream_view stream);

struct radius_query {
  const float* x;
  int64_t n;
  int64_t d;
  const float* query;
  int64_t m;
  bool self;
  float searched;
  float e2;
  bool distance;
  int64_t budget;
};

// The graph of the pairs of q's candidates at q.searched kept by the exact
// float32 test; rows ascending by column.
graph_parts radius_graph_of(const raft::handle_t& handle, std::uintptr_t index,
                            const radius_query& q);

}  // namespace cumlrkt::neighbors
