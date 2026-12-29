#pragma once

#include <cstdint>
#include <raft/core/handle.hpp>

#include "cumlrkt/support.hpp"
#include "raftrkt/array.h"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

// The X that an estimator predicts.
template <typename T>
matrix<T, int64_t> finite_rows(const raft::handle_t& handle,
                               const rr_view* view, int64_t n_features) {
  const auto x =
      rows_of<T, int64_t>(view, "X", raftrkt::any_extent, n_features);
  require_some("X", "row", x.n);
  require_finite("X", x, stream_of(handle));
  return x;
}

}  // namespace cumlrkt::ensemble
