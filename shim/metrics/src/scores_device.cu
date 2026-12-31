#include <algorithm>
#include <cstdint>
#include <cuda/stream>

#include "cumlrkt/r2.cuh"
#include "scores_device.hpp"

namespace cumlrkt {

template double r2_of<float, float>(const float*, const float*, int64_t,
                                    sample_weights, cuda::stream_ref);
template double r2_of<float, double>(const float*, const double*, int64_t,
                                     sample_weights, cuda::stream_ref);
template double r2_of<double, float>(const double*, const float*, int64_t,
                                     sample_weights, cuda::stream_ref);
template double r2_of<double, double>(const double*, const double*, int64_t,
                                      sample_weights, cuda::stream_ref);

}  // namespace cumlrkt

namespace cumlrkt::metrics {

using namespace scores;

namespace {

constexpr int largest_unscaled = 1021;

template <typename A, typename B>
struct matched_weight {
  weight_at w;
  const A* a;
  const B* b;

  __device__ double operator()(int64_t i) const {
    return static_cast<int64_t>(a[i]) == static_cast<int64_t>(b[i]) ? w(i)
                                                                    : 0.0;
  }
};

}  // namespace

template <typename T, typename P>
double squared_error_of(const T* y, const P* p, int64_t n, int64_t d,
                        sample_weights w, cuda::stream_ref stream) {
  const weight_at weight = weight_of(w);
  const int value = std::max(
      0,
      largest_exponent(pair_magnitude<T, P>{weight, y, p, d}, n * d, stream) -
          largest_unscaled);
  const value_at<T> truth{y, value};
  const value_at<P> pred{p, value};
  const int residual_exponent = largest_exponent(
      residual_magnitude<T, P>{weight, truth, pred, d}, n * d, stream);
  const double residual =
      total(weighted_residual<T, P>{weight, truth, pred, d, residual_exponent},
            n * d, stream);
  const double sum = total(weight, n, stream);
  return scaled_ratio(residual, static_cast<double>(d) * sum,
                      2 * (value + residual_exponent));
}

template <typename A, typename B>
matched matches_of(const A* a, const B* b, int64_t n, sample_weights w,
                   cuda::stream_ref stream) {
  const weight_at weight = weight_of(w);
  return {total(matched_weight<A, B>{weight, a, b}, n, stream),
          total(weight, n, stream)};
}

template double squared_error_of<float, float>(const float*, const float*,
                                               int64_t, int64_t, sample_weights,
                                               cuda::stream_ref);
template double squared_error_of<float, double>(const float*, const double*,
                                                int64_t, int64_t,
                                                sample_weights,
                                                cuda::stream_ref);
template double squared_error_of<double, float>(const double*, const float*,
                                                int64_t, int64_t,
                                                sample_weights,
                                                cuda::stream_ref);
template double squared_error_of<double, double>(const double*, const double*,
                                                 int64_t, int64_t,
                                                 sample_weights,
                                                 cuda::stream_ref);
template matched matches_of<int32_t, int32_t>(const int32_t*, const int32_t*,
                                              int64_t, sample_weights,
                                              cuda::stream_ref);
template matched matches_of<int32_t, int64_t>(const int32_t*, const int64_t*,
                                              int64_t, sample_weights,
                                              cuda::stream_ref);
template matched matches_of<int64_t, int32_t>(const int64_t*, const int32_t*,
                                              int64_t, sample_weights,
                                              cuda::stream_ref);
template matched matches_of<int64_t, int64_t>(const int64_t*, const int64_t*,
                                              int64_t, sample_weights,
                                              cuda::stream_ref);

}  // namespace cumlrkt::metrics
