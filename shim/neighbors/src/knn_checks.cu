#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>

#include <cstdint>
#include <cuda/stream>
#include <rmm/exec_policy.hpp>
#include <utility>
#include <vector>

#include "cumlrkt/support.hpp"
#include "knn_checks.hpp"

namespace cumlrkt::neighbors {

namespace {

struct spread_and_norm {
  double spread;
  double squared;
};

template <typename T>
struct centred {
  const T* x;
  int64_t d;

  __host__ __device__ spread_and_norm operator()(int64_t i) const {
    const T* row = x + (i * d);
    double sum = 0.0;
    double squared = 0.0;
    for (int64_t j = 0; j < d; ++j) {
      const auto v = static_cast<double>(row[j]);
      sum += v;
      squared += v * v;
    }
    const double mean = sum / static_cast<double>(d);
    double spread = 0.0;
    for (int64_t j = 0; j < d; ++j) {
      const double v = static_cast<double>(row[j]) - mean;
      spread += v * v;
    }
    return {spread, squared};
  }
};

template <typename T>
struct flat {
  centred<T> norms;
  double threshold;

  __device__ bool operator()(int64_t i) const {
    const spread_and_norm s = norms(i);
    return s.squared == 0.0 || s.spread < threshold * s.squared;
  }
};

}  // namespace

template <typename T>
std::pair<int64_t, double> first_flat_row(const T* x, int64_t n, int64_t d,
                                          double threshold,
                                          cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  const flat<T> test{{x, d}, threshold};
  const int64_t i =
      *thrust::find_if(rmm::exec_policy(stream), rows, rows + n, test);
  if (i == n) {
    return {-1, 0.0};
  }
  std::vector<T> host(static_cast<std::size_t>(d));
  raftrkt::cuda_check(cudaMemcpyAsync(host.data(), x + (i * d), sizeof(T) * d,
                                      cudaMemcpyDeviceToHost, stream.get()),
                      "cudaMemcpyAsync");
  raftrkt::cuda_check(cudaStreamSynchronize(stream.get()),
                      "cudaStreamSynchronize");
  const spread_and_norm s = centred<T>{host.data(), d}(0);
  return {i, s.squared == 0.0 ? 0.0 : s.spread / s.squared};
}

template std::pair<int64_t, double> first_flat_row<float>(const float*, int64_t,
                                                          int64_t, double,
                                                          cuda::stream_ref);
template std::pair<int64_t, double> first_flat_row<double>(const double*,
                                                           int64_t, int64_t,
                                                           double,
                                                           cuda::stream_ref);

}  // namespace cumlrkt::neighbors
