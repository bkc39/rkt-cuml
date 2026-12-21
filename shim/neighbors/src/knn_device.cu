#include <thrust/count.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <cstdint>
#include <format>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include "cumlrkt/common.hpp"
#include "cumlrkt/support.hpp"
#include "knn_device.hpp"

namespace cumlrkt::neighbors {

namespace {

template <typename From, typename To>
struct strided_copy {
  const From* x;
  int64_t d;
  int64_t row_stride;
  int64_t col_stride;
  To* out;

  __device__ void operator()(int64_t e) const {
    const int64_t i = e / d;
    const int64_t j = e % d;
    out[e] = static_cast<To>(x[(i * row_stride) + (j * col_stride)]);
  }
};

struct self_position {
  const int64_t* indices;
  int64_t width;
  int64_t* positions;

  __device__ void operator()(int64_t i) const {
    const int64_t* row = indices + (i * width);
    int64_t at = width - 1;
    for (int64_t j = 0; j < width; ++j) {
      if (row[j] == i) {
        at = j;
        break;
      }
    }
    positions[i] = at;
  }
};

struct without_self {
  const float* distances;
  const int64_t* indices;
  const int64_t* positions;
  int64_t k;
  float* out_distances;
  int64_t* out_indices;

  __device__ void operator()(int64_t e) const {
    const int64_t i = e / k;
    const int64_t c = e % k;
    const int64_t from = (i * (k + 1)) + (c < positions[i] ? c : c + 1);
    out_distances[e] = distances[from];
    out_indices[e] = indices[from];
  }
};

struct nan_to_zero {
  float* distances;

  __device__ void operator()(int64_t e) const {
    if (isnan(distances[e])) {
      distances[e] = 0.0F;
    }
  }
};

struct outside {
  const int64_t* indices;
  int64_t lo;
  int64_t hi;

  __device__ bool operator()(int64_t e) const {
    return indices[e] < lo || indices[e] >= hi;
  }
};

struct non_finite {
  const float* distances;

  __device__ bool operator()(int64_t e) const {
    return !isfinite(distances[e]);
  }
};

struct finite {
  const float* distances;

  __device__ bool operator()(int64_t e) const {
    return isfinite(distances[e]);
  }
};

struct row_of {
  int64_t width;

  __device__ int64_t operator()(int64_t e) const {
    return e / width;
  }
};

struct graph_row_starts {
  int64_t k;
  int32_t* indptr;

  __device__ void operator()(int64_t i) const {
    indptr[i] = static_cast<int32_t>(i * k);
  }
};

struct graph_entry {
  const float* distances;
  const int64_t* indices;
  bool weighted;
  int32_t* out_indices;
  float* data;

  __device__ void operator()(int64_t e) const {
    out_indices[e] = static_cast<int32_t>(indices[e]);
    data[e] = weighted ? distances[e] : 1.0F;
  }
};

}  // namespace

template <typename From, typename To>
void strided_rows(const From* x, int64_t n, int64_t d, int64_t row_stride,
                  int64_t col_stride, To* out, rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + (n * d),
                   strided_copy<From, To>{x, d, row_stride, col_stride, out});
}

void drop_self(const float* distances, const int64_t* indices, int64_t n,
               int64_t k, float* out_distances, int64_t* out_indices,
               rmm::cuda_stream_view stream) {
  rmm::device_uvector<int64_t> positions(static_cast<std::size_t>(n), stream);
  const thrust::counting_iterator<int64_t> rows(0);
  thrust::for_each(rmm::exec_policy(stream), rows, rows + n,
                   self_position{indices, k + 1, positions.data()});
  thrust::for_each(rmm::exec_policy(stream), rows, rows + (n * k),
                   without_self{distances, indices, positions.data(), k,
                                out_distances, out_indices});
}

void zero_nan(float* distances, int64_t count, rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + count,
                   nan_to_zero{distances});
}

int64_t first_out_of_range(const int64_t* indices, int64_t count, int64_t lo,
                           int64_t hi, rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  const int64_t e = *thrust::find_if(rmm::exec_policy(stream), cells,
                                     cells + count, outside{indices, lo, hi});
  return e == count ? -1 : e;
}

void require_in_range(const int64_t* indices, int64_t count, int64_t n,
                      rmm::cuda_stream_view stream) {
  const int64_t e = first_out_of_range(indices, count, 0, n, stream);
  if (e >= 0) {
    throw logic_error(
        std::format("the search returned index {} outside 0 to {}",
                    read_one(indices, e, stream), n - 1));
  }
}

padded_row first_padded_row(const float* distances, int64_t m, int64_t width,
                            rmm::cuda_stream_view stream) {
  const int64_t count = m * width;
  const thrust::counting_iterator<int64_t> cells(0);
  const int64_t e = *thrust::find_if(rmm::exec_policy(stream), cells,
                                     cells + count, non_finite{distances});
  if (e == count) {
    return {-1, 0};
  }
  const int64_t row = e / width;
  const int64_t held =
      thrust::count_if(rmm::exec_policy(stream), cells + (row * width),
                       cells + ((row + 1) * width), finite{distances});
  return {row, held};
}

void sort_rows(float* distances, int64_t* indices, int64_t m, int64_t width,
               bool descending, rmm::cuda_stream_view stream) {
  const int64_t count = m * width;
  rmm::device_uvector<int64_t> rows(static_cast<std::size_t>(count), stream);
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::transform(rmm::exec_policy(stream), cells, cells + count,
                    rows.begin(), row_of{width});
  const auto carried =
      thrust::make_zip_iterator(thrust::make_tuple(indices, rows.begin()));
  if (descending) {
    thrust::stable_sort_by_key(rmm::exec_policy(stream), distances,
                               distances + count, carried,
                               thrust::greater<float>());
  } else {
    thrust::stable_sort_by_key(rmm::exec_policy(stream), distances,
                               distances + count, carried,
                               thrust::less<float>());
  }
  thrust::stable_sort_by_key(
      rmm::exec_policy(stream), rows.begin(), rows.end(),
      thrust::make_zip_iterator(thrust::make_tuple(distances, indices)));
}

graph_parts graph_of(const float* distances, const int64_t* indices, int64_t m,
                     int64_t k, int64_t n, bool weighted,
                     rmm::cuda_stream_view stream) {
  require_in_range(indices, m * k, n, stream);
  graph_parts g{scratch<int32_t>(m + 1, stream),
                scratch<int32_t>(m * k, stream), scratch<float>(m * k, stream)};
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + m + 1,
                   graph_row_starts{k, g.indptr.data()});
  thrust::for_each(rmm::exec_policy(stream), cells, cells + (m * k),
                   graph_entry{distances, indices, weighted, g.indices.data(),
                               g.data.data()});
  return g;
}

template void strided_rows<float, float>(const float*, int64_t, int64_t,
                                         int64_t, int64_t, float*,
                                         rmm::cuda_stream_view);
template void strided_rows<double, float>(const double*, int64_t, int64_t,
                                          int64_t, int64_t, float*,
                                          rmm::cuda_stream_view);
template void strided_rows<double, double>(const double*, int64_t, int64_t,
                                           int64_t, int64_t, double*,
                                           rmm::cuda_stream_view);

}  // namespace cumlrkt::neighbors
