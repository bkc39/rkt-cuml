#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <limits>
#include <nvforest/infer_kind.hpp>

#include "cumlrkt/common.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

// The most answers, or values of X, that a prediction in batches of rows holds:
// 16 MiB of float32 or 32 of float64.
inline constexpr int64_t values_at_once = int64_t{1} << 22;

inline int64_t rows_at_once(int64_t values_of_a_row,
                            int64_t at_once = values_at_once) {
  return std::max(int64_t{1}, at_once / values_of_a_row);
}

struct tree_size {
  int64_t tree;
  int64_t nodes;
};

struct row_width {
  int64_t columns;
  int64_t outputs;
};

// nvForest indexes rows x columns, and rows x outputs x threads, in uint32. It
// checks neither the first nor its own scratch, so a larger call reads the
// wrong rows in silence. 256 is the most threads that one of its blocks has.
inline int64_t most_rows(const row_width& row) {
  constexpr int64_t most_index32 = std::numeric_limits<uint32_t>::max();
  constexpr int64_t threads = 256;
  constexpr int64_t spare_rows = 3;
  const int64_t by_input = most_index32 / row.columns;
  const int64_t by_output =
      (most_index32 / (row.outputs * threads)) - spare_rows;
  return std::max(int64_t{1}, std::min(by_input, by_output));
}

// nvForest writes a leaf's number as a T, and the shim finds the leaf by it.
template <typename T>
void require_exact_ids(const char* name, const tree_size& largest) {
  constexpr int64_t exact = int64_t{1} << std::numeric_limits<T>::digits;
  if (largest.nodes - 1 > exact) {
    throw logic_error(
        std::format("{}: tree {} has {} nodes; nvForest tells a {} tree's "
                    "leaves apart only up to node {}",
                    name, largest.tree, largest.nodes,
                    sizeof(T) == sizeof(float) ? "float32" : "float64", exact));
  }
}

// How many values the shared memory of a block holds.
template <typename T>
int64_t shared_values(int device) {
  int bytes = 0;
  raftrkt::cuda_check(
      cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device),
      "cudaDeviceGetAttribute");
  return bytes / static_cast<int64_t>(sizeof(T));
}

// A block of nvForest's sums a row's outputs in shared memory, a copy for each
// thread. Outputs that do not fit go to a buffer that it neither clears nor
// makes large enough. It drops to 32 threads to make them fit, but not when a
// row of X is itself larger than shared memory: a subtraction then wraps.
inline bool fits_shared_memory(nvforest::infer_kind kind, const row_width& row,
                               int64_t shared_values) {
  constexpr int64_t most_threads = 256;
  constexpr int64_t least_threads = 32;
  int64_t copies = 1;
  if (kind == nvforest::infer_kind::default_kind) {
    copies = row.columns > shared_values ? most_threads : least_threads;
  }
  return row.outputs * copies <= shared_values;
}

}  // namespace cumlrkt::ensemble
