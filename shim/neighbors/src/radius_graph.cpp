#include <cuda_runtime_api.h>

#include <cstdint>
#include <cuml/neighbors/knn.hpp>
#include <optional>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <utility>
#include <vector>

#include "cumlrkt/support.hpp"
#include "radius_device.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::neighbors {

namespace {

std::vector<int64_t> host_copy(const buffer<int64_t>& v,
                               const raft::handle_t& handle) {
  std::vector<int64_t> out(v.size());
  raftrkt::cuda_check(
      cudaMemcpyAsync(out.data(), v.data(), v.size() * sizeof(int64_t),
                      cudaMemcpyDeviceToHost, stream_of(handle).value()),
      "cudaMemcpyAsync");
  settle(handle);
  return out;
}

struct batch_candidates {
  buffer<int64_t> indptr;
  buffer<int64_t> candidates;
};

class candidate_source {
 public:
  candidate_source(const raft::handle_t& handle, std::uintptr_t index,
                   const radius_query& q)
      : handle_(handle),
        index_(index),
        q_(q),
        counted_(scratch<int64_t>(q.m + 1, stream_of(handle))) {
    // The counting call adds into adj_indptr, so it must start zeroed.
    raftrkt::cuda_check(
        cudaMemsetAsync(counted_.data(), 0, counted_.size() * sizeof(int64_t),
                        stream_of(handle).value()),
        "cudaMemsetAsync");
    ML::rbc_radius_neighbors_graph(handle, index, q.query, q.m, q.d, q.searched,
                                   counted_.data());
    indptr_ = host_copy(counted_, handle);
    bounds_ = candidate_batches(indptr_, q.budget);
  }

  [[nodiscard]] const std::vector<int64_t>& bounds() const {
    return bounds_;
  }

  [[nodiscard]] bool single() const {
    return bounds_.size() == 2;
  }

  [[nodiscard]] batch_candidates of(int64_t first, int64_t last) const {
    const rmm::cuda_stream_view stream = stream_of(handle_);
    const int64_t total = indptr_[last] - indptr_[first];
    batch_candidates b{scratch<int64_t>(last - first + 1, stream),
                       scratch<int64_t>(total, stream)};
    rebased(counted_.data() + first, last - first + 1, b.indptr.data(), stream);
    if (total > 0) {
      ML::rbc_radius_neighbors_graph(
          handle_, index_, q_.query + (first * q_.d), last - first, q_.d,
          q_.searched, b.indptr.data(), b.candidates.data(), total);
    }
    return b;
  }

 private:
  const raft::handle_t& handle_;
  std::uintptr_t index_;
  radius_query q_;
  buffer<int64_t> counted_;
  std::vector<int64_t> indptr_;
  std::vector<int64_t> bounds_;
};

radius_pairs pairs_of(const radius_query& q, int64_t first) {
  return {.query = q.query + (first * q.d),
          .x = q.x,
          .d = q.d,
          .first_row = first,
          .self = q.self,
          .e2 = q.e2};
}

}  // namespace

graph_parts radius_graph_of(const raft::handle_t& handle, std::uintptr_t index,
                            const radius_query& q) {
  const rmm::cuda_stream_view stream = stream_of(handle);
  const candidate_source source(handle, index, q);
  const std::vector<int64_t>& bounds = source.bounds();
  buffer<int64_t> offsets = scratch<int64_t>(q.m + 1, stream);
  std::optional<batch_candidates> kept_batch;
  for (std::size_t b = 0; b + 1 < bounds.size(); ++b) {
    const int64_t first = bounds[b];
    const int64_t last = bounds[b + 1];
    batch_candidates found = source.of(first, last);
    kept_counts(pairs_of(q, first), found.indptr.data(),
                found.candidates.data(), last - first, offsets.data() + first,
                stream);
    if (source.single()) {
      kept_batch.emplace(std::move(found));
    }
  }
  const int64_t nnz = kept_offsets(offsets.data(), q.m, stream);
  require_graph_entries(nnz);
  buffer<int64_t> keys = scratch<int64_t>(nnz, stream);
  buffer<float> data = scratch<float>(nnz, stream);
  const radius_fill into{.offsets = offsets.data(),
                         .keys = keys.data(),
                         .data = data.data(),
                         .distance = q.distance};
  for (std::size_t b = 0; b + 1 < bounds.size(); ++b) {
    const int64_t first = bounds[b];
    const int64_t last = bounds[b + 1];
    const batch_candidates found =
        kept_batch ? std::move(*kept_batch) : source.of(first, last);
    kept_fill(pairs_of(q, first), found.indptr.data(), found.candidates.data(),
              last - first, into, stream);
  }
  graph_parts g = sorted_graph(offsets.data(), std::move(keys), std::move(data),
                               q.m, stream);
  settle(handle);
  return g;
}

}  // namespace cumlrkt::neighbors
