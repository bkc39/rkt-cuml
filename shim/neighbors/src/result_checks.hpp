#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <type_traits>
#include <utility>

#include "approximate.hpp"
#include "cumlrkt/common.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/neighbors.h"
#include "cumlrkt/support.hpp"
#include "knn_checks.hpp"
#include "knn_device.hpp"
#include "neighbors_model.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::neighbors {

template <typename T>
struct staged {
  std::optional<buffer<T>> owned;
  matrix<T, int64_t> rows;
};

template <typename T>
staged<T> staged_rows(const rr_view* view, const char* name,
                      rmm::cuda_stream_view stream) {
  const rr_view& v = *raftrkt::require(view, name);
  if (v.rank != 2) {
    throw logic_error(
        std::format("{}: expected a matrix, got rank {}", name, v.rank));
  }
  const int64_t n = v.shape[0];
  const int64_t d = v.shape[1];
  require_index(name, n, d);
  require_some(name, "row", n);
  require_some(name, "column", d);
  if (raftrkt::has_layout(v, raftrkt::layout::row_major)) {
    return {std::nullopt, rows_of<T, int64_t>(view, name, n, d)};
  }
  raftrkt::detail::require_bound<2>(view, name, raftrkt::dtype_code<T>);
  buffer<T> owned = scratch<T>(n * d, stream);
  strided_rows<T, T>(static_cast<const T*>(v.data), n, d, v.strides[0],
                     v.strides[1], owned.data(), stream);
  T* data = owned.data();
  return {std::move(owned), {data, n, d}};
}

template <typename T>
buffer<float> narrowed(const matrix<T, int64_t>& x,
                       rmm::cuda_stream_view stream) {
  buffer<float> out = scratch<float>(x.n * x.d, stream);
  narrowed_rows(x.data, x.n, x.d, x.d, 1, out.data(), stream);
  return out;
}

template <typename T>
float* searchable(const staged<T>& q, std::optional<buffer<float>>& copy,
                  rmm::cuda_stream_view stream) {
  if constexpr (std::is_same_v<T, float>) {
    return q.rows.data;
  } else {
    return copy.emplace(narrowed(q.rows, stream)).data();
  }
}

struct indexed_result {
  const rr_view* fitted;
  const rr_view* model;
};

struct result_measure {
  int32_t algorithm;
  int32_t metric;
  double p;
};

// Checks the fitted rows' shape, then the model against them (none under
// brute force), and runs fn(x, model) holding the model's shared lock.
template <typename Fn>
void checked_result(const raft::handle_t& h, const indexed_result& result,
                    const result_measure& m, Fn&& fn) {
  const matrix<float, int64_t> x = rows_of<float, int64_t>(
      result.fitted, "result", raftrkt::any_extent, raftrkt::any_extent);
  require_index("result", x.n, x.d);
  require_some("result", "row", x.n);
  require_some("result", "column", x.d);
  require_shaped("result", m.metric, x.d);
  if (m.algorithm == CUML_NEIGHBORS_ALGORITHM_BRUTE) {
    if (result.model != nullptr) {
      throw logic_error(
          "model: expected none under brute force, got a model anchor");
    }
    std::forward<Fn>(fn)(x, static_cast<neighbors_model*>(nullptr));
    return;
  }
  const auto use = use_model<neighbors_model>(
      result.model, "model", kind_of(m.algorithm), stream_of(h));
  require_model_matches(*use, x, m.metric, m.p);
  std::forward<Fn>(fn)(x, &*use);
}

}  // namespace cumlrkt::neighbors
