#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cuml/neighbors/knn.hpp>
#include <memory>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/model.hpp"
#include "cumlrkt/neighbors.h"
#include "neighbors_kinds.hpp"

namespace cumlrkt::neighbors {

struct index_shape {
  int64_t n;
  int64_t d;
  int32_t metric;
  double p;
  int32_t algorithm;
  int32_t nlist;
  int32_t pq_dim;
  int32_t n_bits;
  const float* x;
};

class rbc_index {
 public:
  rbc_index() = default;
  explicit rbc_index(std::uintptr_t index) : index_(index) {}
  rbc_index(const rbc_index&) = delete;
  rbc_index& operator=(const rbc_index&) = delete;
  rbc_index(rbc_index&& other) noexcept
      : index_(std::exchange(other.index_, 0)) {}
  rbc_index& operator=(rbc_index&& other) noexcept {
    if (this != &other) {
      reset();
      index_ = std::exchange(other.index_, 0);
    }
    return *this;
  }
  ~rbc_index() {
    reset();
  }

  [[nodiscard]] std::uintptr_t get() const {
    return index_;
  }
  void reset() noexcept {
    if (index_ != 0) {
      ML::rbc_free_index(std::exchange(index_, 0));
    }
  }

 private:
  std::uintptr_t index_ = 0;
};

constexpr model_kind kind_of(int32_t algorithm) {
  switch (algorithm) {
    case CUML_NEIGHBORS_ALGORITHM_IVFFLAT:
      return ivfflat_kind;
    case CUML_NEIGHBORS_ALGORITHM_IVFPQ:
      return ivfpq_kind;
    default:
      return rbc_kind;
  }
}

constexpr int64_t isqrt(int64_t n) {
  int64_t r = 0;
  while ((r + 1) * (r + 1) <= n) {
    ++r;
  }
  return r;
}

// rbc_knn_query returns rows of index 2^63 - 1 at inf, silently, for widths
// above 1024 (plans/upstream-bugs.md U-N20).
inline constexpr int64_t most_rbc_width = 1024;

constexpr bool rbc_serves(int64_t n, int64_t width) {
  return width <= std::min(isqrt(n), most_rbc_width);
}

class neighbors_model final : public cumlrkt::model {
 public:
  neighbors_model(const raft::handle_t& handle, const index_shape& shape,
                  std::unique_ptr<ML::knnIndex>&& ivf)
      : model(handle, kind_of(shape.algorithm)),
        shape(shape),
        ivf(std::move(ivf)) {}
  neighbors_model(const raft::handle_t& handle, const index_shape& shape,
                  rbc_index&& rbc)
      : model(handle, rbc_kind), shape(shape), rbc(std::move(rbc)) {}

  // Lower bounds for collector pressure: knnIndexImpl is opaque, so these
  // count the rows, ids and centres each index must hold.
  [[nodiscard]] int64_t opaque_bytes() const {
    const int64_t n = shape.n;
    const int64_t d = shape.d;
    constexpr int64_t value_bytes = sizeof(float);
    constexpr int64_t id_bytes = sizeof(int64_t);
    constexpr int64_t bits_per_byte = 8;
    switch (shape.algorithm) {
      case CUML_NEIGHBORS_ALGORITHM_IVFFLAT:
        return (value_bytes * n * d) + (id_bytes * n) +
               (value_bytes * shape.nlist * (d + 1));
      case CUML_NEIGHBORS_ALGORITHM_IVFPQ: {
        const int64_t m = shape.pq_dim == 0 ? d : shape.pq_dim;
        const int64_t code =
            ((m * shape.n_bits) + bits_per_byte - 1) / bits_per_byte;
        return (n * code) + (id_bytes * n) + (value_bytes * shape.nlist * d) +
               (value_bytes * d * d);
      }
      default:
        return (value_bytes * n * d) + (id_bytes * n) +
               (value_bytes * isqrt(n) * (d + 1));
    }
  }

  const index_shape shape;
  std::unique_ptr<ML::knnIndex> ivf;
  rbc_index rbc;

 protected:
  void drop() noexcept override {
    ivf.reset();
    rbc.reset();
    static_cast<void>(cudaDeviceSynchronize());
  }
};

}  // namespace cumlrkt::neighbors
