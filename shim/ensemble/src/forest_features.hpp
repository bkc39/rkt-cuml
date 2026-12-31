#pragma once

#include <cstdint>
#include <format>

#include "cumlrkt/support.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

// Past 2^24 a float32 of the column count can exceed it, and then cuML samples
// more columns than X has.
inline constexpr int64_t most_forest_columns = 1 << 24;

template <typename T>
struct features {
  const T* x;
  int64_t n;
  int64_t d;
  bool row_major;
};

template <typename T>
features<T> features_of(const rr_view* view) {
  using raftrkt::layout;
  const rr_view& v = *raftrkt::require(view, "X");
  if (v.rank == 2) {
    require_some("X", "row", v.shape[0]);
    require_some("X", "column", v.shape[1]);
  }
  const bool row_major = !raftrkt::has_layout(v, layout::col_major);
  const T* x = raftrkt::matrix_data<T>(
      view, "X", row_major ? layout::row_major : layout::col_major);
  require_rows(v.shape[0]);
  if (v.shape[1] > most_forest_columns) {
    throw logic_error(std::format("X: expected at most {} columns, got {}",
                                  most_forest_columns, v.shape[1]));
  }
  return {x, v.shape[0], v.shape[1], row_major};
}

}  // namespace cumlrkt::ensemble
