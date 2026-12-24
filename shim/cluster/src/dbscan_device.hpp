#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt::cluster {

template <typename T>
void unit_rows(T* x, int64_t n, int64_t d, cuda::stream_ref stream);

template <typename Index>
int64_t core_count(const Index* core, int64_t n, cuda::stream_ref stream);

}  // namespace cumlrkt::cluster
