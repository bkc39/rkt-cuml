#pragma once

#include <cstdint>
#include <raft/core/handle.hpp>

namespace cumlrkt::ensemble {

// For each of n rows of k values, the label of its first maximum, or the
// maximum's column if classes is null.
template <typename T, typename L>
void label_rows(const raft::handle_t& handle, const T* values, int64_t n,
                int64_t k, const L* classes, L* out);

template <typename T>
void take_logarithms(const raft::handle_t& handle, T* values, int64_t count);

}  // namespace cumlrkt::ensemble
