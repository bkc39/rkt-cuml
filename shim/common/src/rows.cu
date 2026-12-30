#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>

#include <cstdint>
#include <cuda/std/functional>
#include <cuda/stream>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <utility>

#include "cumlrkt/rows.hpp"

namespace cumlrkt {

namespace {

template <typename T>
struct squared_norm {
  const T* x;
  int64_t d;

  __device__ double operator()(int64_t i) const {
    const T* row = x + i * d;
    double sum{0};
    for (int64_t j = 0; j < d; ++j) {
      sum += static_cast<double>(row[j]) * static_cast<double>(row[j]);
    }
    return sum;
  }
};

template <typename T>
struct l1_norm {
  const T* x;
  int64_t d;

  __device__ double operator()(int64_t i) const {
    const T* row = x + i * d;
    double sum{0};
    for (int64_t j = 0; j < d; ++j) {
      sum += fabs(static_cast<double>(row[j]));
    }
    return sum;
  }
};

struct column_of {
  int64_t n;

  __device__ int64_t operator()(int64_t k) const {
    return k / n;
  }
};

template <typename T>
struct by_column {
  const T* x;
  int64_t n;
  int64_t d;

  __device__ double operator()(int64_t k) const {
    const int64_t j = k / n;
    return static_cast<double>(x[((k - (j * n)) * d) + j]);
  }
};

template <typename T>
struct squared_deviation {
  const T* x;
  const double* sum;
  double n;
  int64_t d;

  __device__ double operator()(int64_t k) const {
    const double v = static_cast<double>(x[k]) - (sum[k % d] / n);
    return v * v;
  }
};

struct past {
  double most;

  __device__ bool operator()(double s) const {
    return !(s <= most);
  }
};

template <typename T>
struct zero_row {
  const T* x;
  int64_t d;

  __device__ bool operator()(int64_t i) const {
    const T* row = x + i * d;
    for (int64_t j = 0; j < d; ++j) {
      if (row[j] != 0) {
        return false;
      }
    }
    return true;
  }
};

template <typename T>
struct non_finite {
  const T* x;

  __device__ bool operator()(int64_t i) const {
    return !isfinite(x[i]);
  }
};

template <typename T>
struct negative {
  const T* x;

  __device__ bool operator()(int64_t i) const {
    return x[i] < 0;
  }
};

template <typename T>
struct large {
  const T* x;
  double most;

  __device__ bool operator()(int64_t i) const {
    return !(fabs(static_cast<double>(x[i])) <= most);
  }
};

template <typename T>
struct magnitude {
  __device__ double operator()(T v) const {
    return fabs(static_cast<double>(v));
  }
};

struct larger {
  __device__ double operator()(double a, double b) const {
    return isnan(a) || a > b ? a : b;
  }
};

template <typename T>
struct unlike_first {
  const T* x;
  int64_t d;

  __device__ bool operator()(int64_t i) const {
    const T* row = x + i * d;
    for (int64_t j = 0; j < d; ++j) {
      if (row[j] != x[j]) {
        return true;
      }
    }
    return false;
  }
};

template <typename T>
struct native_squared_norm {
  const T* x;
  int64_t d;

  __device__ T operator()(int64_t i) const {
    const T* row = x + i * d;
    T sum{0};
    for (int64_t j = 0; j < d; ++j) {
      sum += row[j] * row[j];
    }
    return sum;
  }
};

template <typename T>
struct below {
  T least;

  __device__ bool operator()(T sum) const {
    return !(sum >= least);
  }
};

template <typename Predicate>
int64_t first_index(int64_t start, int64_t end, Predicate p,
                    cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> indices(start);
  const int64_t i = *thrust::find_if(rmm::exec_policy(stream), indices,
                                     indices + (end - start), p);
  return i == end ? -1 : i;
}

template <typename Norm>
std::pair<int64_t, double> first_past(Norm norm, int64_t n, double most,
                                      cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  const auto norms = thrust::make_transform_iterator(rows, norm);
  const int64_t i =
      thrust::find_if(rmm::exec_policy(stream), norms, norms + n, past{most}) -
      norms;
  if (i == n) {
    return {-1, 0};
  }
  const double s =
      thrust::transform_reduce(rmm::exec_policy(stream), rows + i, rows + i + 1,
                               norm, 0.0, cuda::std::plus<double>{});
  return {i, s};
}

}  // namespace

template <typename T>
std::pair<int64_t, double> first_large_row(const T* x, int64_t n, int64_t d,
                                           double most,
                                           cuda::stream_ref stream) {
  return first_past(squared_norm<T>{x, d}, n, most, stream);
}

template <typename T>
std::pair<int64_t, double> first_large_l1_row(const T* x, int64_t n, int64_t d,
                                              double most,
                                              cuda::stream_ref stream) {
  return first_past(l1_norm<T>{x, d}, n, most, stream);
}

template <typename T>
double total_spread(const T* x, int64_t n, int64_t d, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  rmm::device_uvector<double> sums(d, stream);
  thrust::reduce_by_key(
      rmm::exec_policy(stream),
      thrust::make_transform_iterator(cells, column_of{n}),
      thrust::make_transform_iterator(cells + (n * d), column_of{n}),
      thrust::make_transform_iterator(cells, by_column<T>{x, n, d}),
      thrust::make_discard_iterator(), sums.begin());
  return thrust::transform_reduce(
      rmm::exec_policy(stream), cells, cells + (n * d),
      squared_deviation<T>{x, sums.data(), static_cast<double>(n), d}, 0.0,
      cuda::std::plus<double>{});
}

template <typename T>
std::pair<int64_t, T> first_normless_row(const T* x, int64_t n, int64_t d,
                                         T least, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  const native_squared_norm<T> norm{x, d};
  const auto norms = thrust::make_transform_iterator(rows, norm);
  const int64_t i = thrust::find_if(rmm::exec_policy(stream), norms, norms + n,
                                    below<T>{least}) -
                    norms;
  if (i == n) {
    return {-1, T{0}};
  }
  const T s =
      thrust::transform_reduce(rmm::exec_policy(stream), rows + i, rows + i + 1,
                               norm, T{0}, cuda::std::plus<T>{});
  return {i, s};
}

template <typename T>
int64_t first_zero_row(const T* x, int64_t n, int64_t d,
                       cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  const int64_t i = *thrust::find_if(rmm::exec_policy(stream), rows, rows + n,
                                     zero_row<T>{x, d});
  return i == n ? -1 : i;
}

template <typename T>
int64_t first_non_finite(const T* x, int64_t count, cuda::stream_ref stream) {
  return first_index(0, count, non_finite<T>{x}, stream);
}

template <typename T>
int64_t first_negative(const T* x, int64_t count, cuda::stream_ref stream) {
  return first_index(0, count, negative<T>{x}, stream);
}

template <typename T>
int64_t first_large_element(const T* x, int64_t count, double most,
                            cuda::stream_ref stream) {
  return first_index(0, count, large<T>{x, most}, stream);
}

template <typename T>
double largest_magnitude(const T* x, int64_t count, cuda::stream_ref stream) {
  return thrust::transform_reduce(rmm::exec_policy(stream), x, x + count,
                                  magnitude<T>{}, 0.0, larger{});
}

template <typename T>
int64_t first_row_unlike_first(const T* x, int64_t n, int64_t d,
                               cuda::stream_ref stream) {
  return first_index(1, n, unlike_first<T>{x, d}, stream);
}

template std::pair<int64_t, double> first_large_row<float>(const float*,
                                                           int64_t, int64_t,
                                                           double,
                                                           cuda::stream_ref);
template std::pair<int64_t, double> first_large_row<double>(const double*,
                                                            int64_t, int64_t,
                                                            double,
                                                            cuda::stream_ref);
template std::pair<int64_t, double> first_large_l1_row<float>(const float*,
                                                              int64_t, int64_t,
                                                              double,
                                                              cuda::stream_ref);
template double total_spread<float>(const float*, int64_t, int64_t,
                                    cuda::stream_ref);
template std::pair<int64_t, float> first_normless_row<float>(const float*,
                                                             int64_t, int64_t,
                                                             float,
                                                             cuda::stream_ref);
template std::pair<int64_t, double> first_normless_row<double>(
    const double*, int64_t, int64_t, double, cuda::stream_ref);
template int64_t first_zero_row<float>(const float*, int64_t, int64_t,
                                       cuda::stream_ref);
template int64_t first_zero_row<double>(const double*, int64_t, int64_t,
                                        cuda::stream_ref);
template int64_t first_non_finite<float>(const float*, int64_t,
                                         cuda::stream_ref);
template int64_t first_non_finite<double>(const double*, int64_t,
                                          cuda::stream_ref);
template int64_t first_negative<float>(const float*, int64_t, cuda::stream_ref);
template int64_t first_negative<double>(const double*, int64_t,
                                        cuda::stream_ref);
template int64_t first_large_element<float>(const float*, int64_t, double,
                                            cuda::stream_ref);
template int64_t first_large_element<double>(const double*, int64_t, double,
                                             cuda::stream_ref);
template double largest_magnitude<float>(const float*, int64_t,
                                         cuda::stream_ref);
template double largest_magnitude<double>(const double*, int64_t,
                                          cuda::stream_ref);
template int64_t first_row_unlike_first<float>(const float*, int64_t, int64_t,
                                               cuda::stream_ref);
template int64_t first_row_unlike_first<double>(const double*, int64_t, int64_t,
                                                cuda::stream_ref);

}  // namespace cumlrkt
