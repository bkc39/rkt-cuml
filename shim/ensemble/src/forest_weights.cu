#include <cuda_runtime_api.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/stream>
#include <limits>
#include <rmm/exec_policy.hpp>
#include <vector>

#include "forest_weights.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

namespace {

struct outside {
  const int32_t* codes;
  int64_t k;

  __device__ bool operator()(int64_t i) const {
    return codes[i] < 0 || codes[i] >= k;
  }
};

template <typename T>
struct folded {
  const T* w;
  const int32_t* codes;
  const double* class_weight;

  __device__ double operator()(int64_t i) const {
    const double own = w == nullptr ? 1.0 : static_cast<double>(w[i]);
    return class_weight == nullptr ? own : own * class_weight[codes[i]];
  }
};

template <typename T>
struct vanished {
  const T* w;
  const double* folded;

  __device__ bool operator()(int64_t i) const {
    return folded[i] == 0 && (w == nullptr || w[i] > 0);
  }
};

struct profiled {
  __device__ weight_profile operator()(double w) const {
    return w > 0
               ? weight_profile{w, w, 1}
               : weight_profile{0, std::numeric_limits<double>::infinity(), 0};
  }
};

struct merged {
  __device__ weight_profile operator()(const weight_profile& a,
                                       const weight_profile& b) const {
    return {a.sum + b.sum,
            a.least_positive < b.least_positive ? a.least_positive
                                                : b.least_positive,
            a.positive + b.positive};
  }
};

template <typename Predicate>
int64_t first_row(int64_t n, const Predicate& is, cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  const auto found =
      thrust::find_if(rmm::exec_policy(stream), first, first + n, is);
  return found == first + n ? -1 : *found;
}

template <typename T>
void to_host(std::vector<T>& into, const T* from, int64_t count,
             cuda::stream_ref stream) {
  raftrkt::cuda_check(
      cudaMemcpyAsync(into.data(), from,
                      static_cast<std::size_t>(count) * sizeof(T),
                      cudaMemcpyDeviceToHost, stream.get()),
      "cudaMemcpyAsync");
}

}  // namespace

int64_t first_code_outside(const int32_t* codes, int64_t n, int64_t k,
                           cuda::stream_ref stream) {
  return first_row(n, outside{codes, k}, stream);
}

template <typename T>
int64_t first_vanished(const T* w, const double* folded_weights, int64_t n,
                       cuda::stream_ref stream) {
  return first_row(n, vanished<T>{w, folded_weights}, stream);
}

template <typename T>
void fold_weights(const T* w, const int32_t* codes, const double* class_weight,
                  int64_t n, double* out, cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  thrust::transform(rmm::exec_policy(stream), first, first + n, out,
                    folded<T>{w, codes, class_weight});
}

weight_profile profile_of(const double* w, int64_t n, cuda::stream_ref stream) {
  return thrust::transform_reduce(
      rmm::exec_policy(stream), w, w + n, profiled{},
      weight_profile{0, std::numeric_limits<double>::infinity(), 0}, merged{});
}

template <typename T>
std::vector<double> class_totals(const T* w, const int32_t* codes, int64_t n,
                                 int64_t k, cuda::stream_ref stream) {
  constexpr int64_t chunk = 1 << 20;
  std::vector<double> totals(static_cast<std::size_t>(k), 0.0);
  const auto room = static_cast<std::size_t>(std::min(n, chunk));
  std::vector<int32_t> some_codes(room);
  std::vector<T> some_weights(w == nullptr ? 0 : room);
  for (int64_t at = 0; at < n; at += chunk) {
    const int64_t count = std::min(chunk, n - at);
    to_host(some_codes, codes + at, count, stream);
    if (w != nullptr) {
      to_host(some_weights, w + at, count, stream);
    }
    raftrkt::cuda_check(cudaStreamSynchronize(stream.get()),
                        "cudaStreamSynchronize");
    for (std::size_t i = 0; i < static_cast<std::size_t>(count); ++i) {
      totals[static_cast<std::size_t>(some_codes[i])] +=
          w == nullptr ? 1.0 : static_cast<double>(some_weights[i]);
    }
  }
  return totals;
}

template void fold_weights<float>(const float*, const int32_t*, const double*,
                                  int64_t, double*, cuda::stream_ref);
template void fold_weights<double>(const double*, const int32_t*, const double*,
                                   int64_t, double*, cuda::stream_ref);
template int64_t first_vanished<float>(const float*, const double*, int64_t,
                                       cuda::stream_ref);
template int64_t first_vanished<double>(const double*, const double*, int64_t,
                                        cuda::stream_ref);
template std::vector<double> class_totals<float>(const float*, const int32_t*,
                                                 int64_t, int64_t,
                                                 cuda::stream_ref);
template std::vector<double> class_totals<double>(const double*, const int32_t*,
                                                  int64_t, int64_t,
                                                  cuda::stream_ref);

}  // namespace cumlrkt::ensemble
