#pragma once

#include <cstdint>
#include <cuda/stream>
#include <rmm/device_uvector.hpp>

namespace cumlrkt::neighbors {

template <typename From, typename To>
void strided_rows(const From* x, int64_t n, int64_t d, int64_t row_stride,
                  int64_t col_stride, To* out, cuda::stream_ref stream);

template <typename T>
void narrowed_rows(const T* x, int64_t n, int64_t d, int64_t row_stride,
                   int64_t col_stride, float* out, cuda::stream_ref stream) {
  strided_rows<T, float>(x, n, d, row_stride, col_stride, out, stream);
}

void drop_self(const float* distances, const int64_t* indices, int64_t n,
               int64_t k, float* out_distances, int64_t* out_indices,
               cuda::stream_ref stream);

void zero_nan(float* distances, int64_t count, cuda::stream_ref stream);

int64_t first_out_of_range(const int64_t* indices, int64_t count, int64_t lo,
                           int64_t hi, cuda::stream_ref stream);

void require_in_range(const int64_t* indices, int64_t count, int64_t n,
                      cuda::stream_ref stream);

struct padded_row {
  int64_t row;
  int64_t held;
};

padded_row first_padded_row(const float* distances, int64_t m, int64_t width,
                            cuda::stream_ref stream);

void sort_rows(float* distances, int64_t* indices, int64_t m, int64_t width,
               bool descending, cuda::stream_ref stream);

struct graph_parts {
  rmm::device_uvector<int32_t> indptr;
  rmm::device_uvector<int32_t> indices;
  rmm::device_uvector<float> data;
};

// m * k and n must already fit int32.
graph_parts graph_of(const float* distances, const int64_t* indices, int64_t m,
                     int64_t k, int64_t n, bool weighted,
                     cuda::stream_ref stream);

}  // namespace cumlrkt::neighbors
