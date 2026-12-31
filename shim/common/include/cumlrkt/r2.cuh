#pragma once

#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>
#include <thrust/transform_reduce.h>

#include <cmath>
#include <cstdint>
#include <cuda/functional>
#include <cuda/std/functional>
#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include "cumlrkt/r2.hpp"

namespace cumlrkt {

namespace scores {

struct weight_at {
  const float* single;
  const double* wide;
  int exponent;

  __device__ double raw(int64_t i) const {
    if (single != nullptr) {
      return static_cast<double>(single[i]);
    }
    return wide != nullptr ? wide[i] : 1.0;
  }

  __device__ double operator()(int64_t i) const {
    return scalbn(raw(i), -exponent);
  }

  __device__ bool positive(int64_t i) const {
    return (*this)(i) > 0;
  }
};

template <typename T>
struct value_at {
  const T* x;
  int exponent;

  __device__ double operator()(int64_t i) const {
    return scalbn(static_cast<double>(x[i]), -exponent);
  }
};

inline __device__ double squared(double v) {
  return __dmul_rn(v, v);
}

template <typename T, typename P>
struct pair_magnitude {
  weight_at w;
  const T* y;
  const P* p;
  int64_t d;

  __device__ double operator()(int64_t k) const {
    return w.positive(k / d) ? fmax(fabs(static_cast<double>(y[k])),
                                    fabs(static_cast<double>(p[k])))
                             : 0.0;
  }
};

template <typename T, typename P>
struct residual_magnitude {
  weight_at w;
  value_at<T> y;
  value_at<P> p;
  int64_t d;

  __device__ double operator()(int64_t k) const {
    return w.positive(k / d) ? fabs(__dsub_rn(y(k), p(k))) : 0.0;
  }
};

template <typename T>
struct offset_at {
  value_at<T> y;
  int64_t anchor;

  __device__ double operator()(int64_t i) const {
    return __dsub_rn(y(i), y(anchor));
  }
};

template <typename T>
struct deviation_magnitude {
  weight_at w;
  offset_at<T> y;
  double mean;

  __device__ double operator()(int64_t i) const {
    return w.positive(i) ? fabs(__dsub_rn(y(i), mean)) : 0.0;
  }
};

template <typename T>
struct weighted_value {
  weight_at w;
  offset_at<T> y;

  __device__ double operator()(int64_t i) const {
    return w.positive(i) ? __dmul_rn(w(i), y(i)) : 0.0;
  }
};

template <typename T>
struct weighted_deviation {
  weight_at w;
  offset_at<T> y;
  double mean;
  int exponent;

  __device__ double operator()(int64_t i) const {
    return w.positive(i)
               ? __dmul_rn(w(i),
                           squared(scalbn(__dsub_rn(y(i), mean), -exponent)))
               : 0.0;
  }
};

template <typename T, typename P>
struct weighted_residual {
  weight_at w;
  value_at<T> y;
  value_at<P> p;
  int64_t d;
  int exponent;

  __device__ double operator()(int64_t k) const {
    return w.positive(k / d)
               ? __dmul_rn(w(k / d),
                           squared(scalbn(__dsub_rn(y(k), p(k)), -exponent)))
               : 0.0;
  }
};

template <typename T>
struct unlike_first {
  weight_at w;
  const T* y;
  int64_t first;

  __device__ bool operator()(int64_t i) const {
    return w.positive(i) && y[i] != y[first];
  }
};

template <typename T, typename P>
struct missed {
  weight_at w;
  const T* y;
  const P* p;

  __device__ bool operator()(int64_t i) const {
    return w.positive(i) &&
           static_cast<double>(y[i]) != static_cast<double>(p[i]);
  }
};

struct positive_weight {
  weight_at w;

  __device__ bool operator()(int64_t i) const {
    return w.positive(i);
  }
};

inline weight_at weight_of(sample_weights w) {
  return {w.single, w.wide, w.exponent};
}

template <typename F>
double total(F f, int64_t count, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> indices(0);
  return thrust::transform_reduce(rmm::exec_policy(stream), indices,
                                  indices + count, f, 0.0,
                                  cuda::std::plus<double>{});
}

template <typename F>
int largest_exponent(F f, int64_t count, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> indices(0);
  const double largest = thrust::transform_reduce(rmm::exec_policy(stream),
                                                  indices, indices + count, f,
                                                  0.0, cuda::maximum<double>{});
  return largest > 0 ? std::ilogb(largest) : 0;
}

template <typename Predicate>
int64_t first_where(Predicate p, int64_t n, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> indices(0);
  const int64_t i =
      *thrust::find_if(rmm::exec_policy(stream), indices, indices + n, p);
  return i == n ? -1 : i;
}

inline double scaled_ratio(double numerator, double denominator, int shift) {
  int numerator_exponent = 0;
  int denominator_exponent = 0;
  const double quotient = std::frexp(numerator, &numerator_exponent) /
                          std::frexp(denominator, &denominator_exponent);
  return std::ldexp(quotient,
                    numerator_exponent - denominator_exponent + shift);
}

template <typename Predicate>
bool any_where(Predicate p, int64_t n, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> indices(0);
  return thrust::any_of(rmm::exec_policy(stream), indices, indices + n, p);
}

}  // namespace scores

template <typename T, typename P>
double r2_of(const T* y, const P* p, int64_t n, sample_weights w,
             cuda::stream_ref stream) {
  using namespace scores;
  const weight_at weight = weight_of(w);
  const int64_t first = first_where(positive_weight{weight}, n, stream);
  if (!any_where(unlike_first<T>{weight, y, first}, n, stream)) {
    return any_where(missed<T, P>{weight, y, p}, n, stream) ? 0.0 : 1.0;
  }
  const int value =
      largest_exponent(pair_magnitude<T, P>{weight, y, p, 1}, n, stream);
  const value_at<T> truth{y, value};
  const value_at<P> pred{p, value};
  const offset_at<T> offset{truth, first};
  const double mean = total(weighted_value<T>{weight, offset}, n, stream) /
                      total(weight, n, stream);
  const int residual_exponent = largest_exponent(
      residual_magnitude<T, P>{weight, truth, pred, 1}, n, stream);
  const int spread_exponent =
      largest_exponent(deviation_magnitude<T>{weight, offset, mean}, n, stream);
  const double residual =
      total(weighted_residual<T, P>{weight, truth, pred, 1, residual_exponent},
            n, stream);
  const double spread = total(
      weighted_deviation<T>{weight, offset, mean, spread_exponent}, n, stream);
  return 1.0 - scaled_ratio(residual, spread,
                            2 * (residual_exponent - spread_exponent));
}

}  // namespace cumlrkt
