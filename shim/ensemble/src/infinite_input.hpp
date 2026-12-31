#pragma once

#include <cstdint>
#include <raft/core/handle.hpp>

namespace cumlrkt::ensemble {

// The first +inf of count values, or -1.
template <typename T>
int64_t first_positive_infinity(const raft::handle_t& handle, const T* x,
                                int64_t count);

}  // namespace cumlrkt::ensemble
