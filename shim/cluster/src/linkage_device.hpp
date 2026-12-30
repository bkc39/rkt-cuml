#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt::cluster {

template <typename Index>
void ascending_pairs(Index* children, int64_t rows, cuda::stream_ref stream);

}  // namespace cumlrkt::cluster
