#pragma once

#include <cstdint>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>

namespace cumlrkt::neighbors {

template <typename From, typename To>
void strided_rows(const From* x, int64_t n, int64_t d, int64_t row_stride,
                  int64_t col_stride, To* out, rmm::cuda_stream_view stream);

template <typename T>
void narrowed_rows(const T* x, int64_t n, int64_t d, int64_t row_stride,
                   int64_t col_stride, float* out,
                   rmm::cuda_stream_view stream) {
  strided_rows<T, float>(x, n, d, row_stride, col_stride, out, stream);
}

void drop_self(const float* distances, const int64_t* indices, int64_t n,
               int64_t k, float* out_distances, int64_t* out_indices,
               rmm::cuda_stream_view stream);

void zero_nan(float* distances, int64_t count, rmm::cuda_stream_view stream);

int64_t first_out_of_range(const int64_t* indices, int64_t count, int64_t lo,
                           int64_t hi, rmm::cuda_stream_view stream);

void require_in_range(const int64_t* indices, int64_t count, int64_t n,
                      rmm::cuda_stream_view stream);

struct padded_row {
  int64_t row;
  int64_t held;
};

// The first row of an m x width result holding a non-finite distance, and
// how many of its distances are finite; row -1 when there is none.
padded_row first_padded_row(const float* distances, int64_t m, int64_t width,
                            rmm::cuda_stream_view stream);

// Sorts each row of an m x width result by distance, ascending or
// descending, keeping the order of equal distances.
void sort_rows(float* distances, int64_t* indices, int64_t m, int64_t width,
               bool descending, rmm::cuda_stream_view stream);

struct graph_parts {
  rmm::device_uvector<int32_t> indptr;
  rmm::device_uvector<int32_t> indices;
  rmm::device_uvector<float> data;
};

// m * k and n must already fit int32.
graph_parts graph_of(const float* distances, const int64_t* indices, int64_t m,
                     int64_t k, int64_t n, bool weighted,
                     rmm::cuda_stream_view stream);

}  // namespace cumlrkt::neighbors
