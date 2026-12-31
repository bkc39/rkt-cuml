#pragma once

#include <cstdint>
#include <cuda/stream>
#include <optional>

#include "forest_options.hpp"
#include "forest_targets.hpp"

namespace cumlrkt::ensemble {

// What the rows of one tree weigh. A bootstrap spends the weights on its draws
// and then counts each row as 1.
struct tree_weight {
  double sum;
  double least;
  int64_t rows;
};

// Refuses the targets that cuML cannot split: where its gains overflow, vanish
// or drown in rounding it leaves a node whole and says nothing. Returns what
// the targets are to be less, where only that keeps 'mse's gains or where they
// are all equal.
template <typename T>
std::optional<T> checked_centre(const target_rows<T>& rows,
                                const tree_weight& tree,
                                const forest_options& options,
                                cuda::stream_ref stream);

}  // namespace cumlrkt::ensemble
