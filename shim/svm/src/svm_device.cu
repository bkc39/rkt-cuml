#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/tuple.h>

#include <cmath>
#include <cstdint>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/exec_policy.hpp>
#include <utility>

#include "svm_device.hpp"

namespace cumlrkt::svm {

namespace {

struct bad_code {
  const int32_t* codes;
  int32_t n_classes;

  __device__ bool operator()(int64_t i) const {
    return codes[i] < 0 || codes[i] >= n_classes;
  }
};

struct in_problem {
  const int32_t* codes;
  int32_t negative;
  int32_t positive;

  __device__ bool operator()(int64_t i) const {
    return negative < 0 || codes[i] == negative || codes[i] == positive;
  }
};

__device__ inline int64_t row_at(const int32_t* rows, int64_t i) {
  return rows == nullptr ? i : static_cast<int64_t>(rows[i]);
}

struct mapped_index {
  int32_t* indices;
  const int32_t* rows;

  __device__ void operator()(int64_t i) const {
    indices[i] = rows[indices[i]];
  }
};

template <typename T>
struct label_value {
  const int32_t* codes;
  const int32_t* rows;
  int32_t positive;
  T* out;

  __device__ void operator()(int64_t i) const {
    out[i] = codes[row_at(rows, i)] == positive ? T{1} : T{0};
  }
};

template <typename T>
struct gathered_weight {
  const T* w;
  const int32_t* rows;
  T* out;

  __device__ void operator()(int64_t i) const {
    out[i] = w == nullptr ? T{1} : w[row_at(rows, i)];
  }
};

template <typename T>
struct folded_weight {
  T* w;
  const int32_t* codes;
  const int32_t* rows;
  const double* class_weight;

  __device__ void operator()(int64_t i) const {
    w[i] = static_cast<T>(static_cast<double>(w[i]) *
                          class_weight[codes[row_at(rows, i)]]);
  }
};

template <typename T>
struct gathered_element {
  const T* x;
  int64_t d;
  const int32_t* rows;
  int64_t n;
  bool column_major;
  T* out;

  __device__ void operator()(int64_t k) const {
    const int64_t i = k / d;
    const int64_t j = k % d;
    out[column_major ? (j * n) + i : k] = x[(rows[i] * d) + j];
  }
};

template <typename T>
struct gathered_gram_element {
  const T* x;
  int64_t side;
  const int32_t* rows;
  int64_t n;
  T* out;

  __device__ void operator()(int64_t k) const {
    const int64_t i = k / n;
    const int64_t j = k % n;
    out[k] = x[(static_cast<int64_t>(rows[i]) * side) + rows[j]];
  }
};

template <typename T>
struct side_penalty_at {
  const int32_t* codes;
  const int32_t* rows;
  const T* w;
  T C;
  int32_t code;
  bool rest;

  __device__ double operator()(int64_t i) const {
    const int32_t at = codes[row_at(rows, i)];
    const T c = C * w[i];
    return (rest ? at != code : at == code) && c > T{0} ? static_cast<double>(c)
                                                        : 0.0;
  }
};

template <typename T>
struct penalty {
  const T* w;
  T C;

  __device__ double operator()(int64_t i) const {
    const T c = C * w[i];
    return static_cast<double>(c);
  }
};

template <typename T>
struct infinite_penalty {
  const T* w;
  T C;

  __device__ bool operator()(int64_t i) const {
    return !isfinite(C * w[i]);
  }
};

template <typename T>
struct weighted_target {
  const T* y;
  const T* w;
  T C;
  double absent;

  __device__ double operator()(int64_t i) const {
    return w == nullptr || C * w[i] > T{0} ? static_cast<double>(y[i]) : absent;
  }
};

template <typename T>
struct asymmetric_at {
  const T* x;
  int64_t n;

  __device__ bool operator()(int64_t k) const {
    const int64_t i = k / n;
    const int64_t j = k % n;
    return i < j && x[k] != x[(j * n) + i];
  }
};

struct outside {
  const int32_t* idx;
  int64_t bound;

  __device__ bool operator()(int64_t k) const {
    return idx[k] < 0 || idx[k] >= bound;
  }
};

template <typename T>
struct squared_norm {
  const T* x;
  int64_t d;

  __device__ double operator()(int64_t i) const {
    double s = 0.0;
    for (int64_t j = 0; j < d; ++j) {
      const double v = static_cast<double>(x[(i * d) + j]);
      s += v * v;
    }
    return s;
  }
};

template <typename T>
struct magnitude {
  const T* x;

  __device__ double operator()(int64_t i) const {
    return fabs(static_cast<double>(x[i]));
  }
};

template <typename T>
struct negative_at {
  const T* x;

  __device__ bool operator()(int64_t i) const {
    return x[i] < T{0};
  }
};

template <typename T>
struct positive_at {
  const T* x;

  __device__ bool operator()(int64_t i) const {
    return x[i] > T{0};
  }
};

template <typename T, typename L>
struct thresholded {
  const T* decision;
  const L* classes;
  L* out;

  __device__ void operator()(int64_t i) const {
    const int32_t at = decision[i] >= T{0} ? 1 : 0;
    out[i] = classes == nullptr ? static_cast<L>(at) : classes[at];
  }
};

template <typename F>
double total(int64_t n, F f, rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  return thrust::transform_reduce(rmm::exec_policy(stream), begin, begin + n, f,
                                  0.0, thrust::plus<double>());
}

}  // namespace

int64_t first_bad_code(const int32_t* codes, int64_t n, int32_t n_classes,
                       rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const auto found = thrust::find_if(rmm::exec_policy(stream), begin, begin + n,
                                     bad_code{codes, n_classes});
  const int64_t i = *found;
  return i < n ? i : -1;
}

int64_t count_selected(const int32_t* codes, int64_t n, int32_t negative,
                       int32_t positive, rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  return thrust::count_if(rmm::exec_policy(stream), begin, begin + n,
                          in_problem{codes, negative, positive});
}

void select_rows(const int32_t* codes, int64_t n, int32_t negative,
                 int32_t positive, int32_t* rows,
                 rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int32_t>(0);
  thrust::copy_if(rmm::exec_policy(stream), begin,
                  begin + static_cast<int32_t>(n), rows,
                  in_problem{codes, negative, positive});
}

void map_through(int32_t* indices, int64_t n, const int32_t* rows,
                 rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n,
                     mapped_index{indices, rows});
}

template <typename T>
void labels_to(const int32_t* codes, const int32_t* rows, int64_t n,
               int32_t positive, T* out, rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n,
                     label_value<T>{codes, rows, positive, out});
}

template <typename T>
void gather_weights(const T* w, const int32_t* rows, int64_t n, T* out,
                    rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n,
                     gathered_weight<T>{w, rows, out});
}

template <typename T>
void fold_weights(T* w, const int32_t* codes, const int32_t* rows, int64_t n,
                  const double* class_weight, rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n,
                     folded_weight<T>{w, codes, rows, class_weight});
}

template <typename T>
void gather_rows(const T* x, int64_t d, const int32_t* rows, int64_t n,
                 bool column_major, T* out, rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n * d,
                     gathered_element<T>{x, d, rows, n, column_major, out});
}

template <typename T>
void gather_gram(const T* x, int64_t side, const int32_t* rows, int64_t n,
                 T* out, rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n * n,
                     gathered_gram_element<T>{x, side, rows, n, out});
}

template <typename T>
double side_penalty(const int32_t* codes, const int32_t* rows, const T* w,
                    int64_t n, double C, int32_t code, bool rest,
                    rmm::cuda_stream_view stream) {
  return total(
      n,
      side_penalty_at<T>{codes, rows, w, static_cast<T>(C), code, rest},
      stream);
}

template <typename T>
int64_t first_infinite_penalty(const T* w, int64_t n, double C,
                               rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const auto found = thrust::find_if(rmm::exec_policy(stream), begin, begin + n,
                                     infinite_penalty<T>{w, static_cast<T>(C)});
  const int64_t i = *found;
  return i < n ? i : -1;
}

template <typename T>
double penalty_total(const T* w, int64_t n, double C,
                     rmm::cuda_stream_view stream) {
  return total(n, penalty<T>{w, static_cast<T>(C)}, stream);
}

template <typename T>
std::pair<double, double> target_extremes(const T* y, const T* w, int64_t n,
                                          double C,
                                          rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const auto policy = rmm::exec_policy(stream);
  const T c = static_cast<T>(C);
  const double lowest = thrust::transform_reduce(
      policy, begin, begin + n, weighted_target<T>{y, w, c, INFINITY}, INFINITY,
      thrust::minimum<double>());
  const double highest = thrust::transform_reduce(
      policy, begin, begin + n, weighted_target<T>{y, w, c, -INFINITY},
      -INFINITY, thrust::maximum<double>());
  return {lowest, highest};
}

template <typename T>
int64_t first_asymmetric(const T* x, int64_t n, rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const int64_t count = n * n;
  const auto found = thrust::find_if(rmm::exec_policy(stream), begin,
                                     begin + count, asymmetric_at<T>{x, n});
  const int64_t k = *found;
  return k < count ? k : -1;
}

int64_t first_outside(const int32_t* idx, int64_t n, int64_t bound,
                      rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const auto found = thrust::find_if(rmm::exec_policy(stream), begin, begin + n,
                                     outside{idx, bound});
  const int64_t k = *found;
  return k < n ? k : -1;
}

template <typename T>
double largest_squared_norm(const T* x, int64_t n, int64_t d,
                            rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  return thrust::transform_reduce(rmm::exec_policy(stream), begin, begin + n,
                                  squared_norm<T>{x, d}, 0.0,
                                  thrust::maximum<double>());
}

template <typename T>
double absolute_total(const T* x, int64_t n, rmm::cuda_stream_view stream) {
  return total(n, magnitude<T>{x}, stream);
}

template <typename T>
std::pair<int64_t, int64_t> sign_counts(const T* dual, int64_t n,
                                        rmm::cuda_stream_view stream) {
  const auto begin = thrust::counting_iterator<int64_t>(0);
  const auto policy = rmm::exec_policy(stream);
  return {thrust::count_if(policy, begin, begin + n, negative_at<T>{dual}),
          thrust::count_if(policy, begin, begin + n, positive_at<T>{dual})};
}

template <typename T, typename L>
void threshold_labels(const T* decision, int64_t n, const L* classes, L* out,
                      rmm::cuda_stream_view stream) {
  thrust::for_each_n(rmm::exec_policy(stream),
                     thrust::counting_iterator<int64_t>(0), n,
                     thresholded<T, L>{decision, classes, out});
}

#define CUMLRKT_SVM_LABELS(T, L)                                        \
  template void threshold_labels<T, L>(const T*, int64_t, const L*, L*, \
                                       rmm::cuda_stream_view);

#define CUMLRKT_SVM_FLOAT(T)                                                   \
  template void labels_to<T>(const int32_t*, const int32_t*, int64_t,         \
                             int32_t, T*, rmm::cuda_stream_view);              \
  template void gather_weights<T>(const T*, const int32_t*, int64_t, T*,       \
                                  rmm::cuda_stream_view);                      \
  template void fold_weights<T>(T*, const int32_t*, const int32_t*, int64_t,   \
                                const double*, rmm::cuda_stream_view);         \
  template void gather_rows<T>(const T*, int64_t, const int32_t*, int64_t,     \
                               bool, T*, rmm::cuda_stream_view);               \
  template void gather_gram<T>(const T*, int64_t, const int32_t*, int64_t, T*, \
                               rmm::cuda_stream_view);                         \
  template double side_penalty<T>(const int32_t*, const int32_t*, const T*,    \
                                   int64_t, double, int32_t, bool,             \
                                   rmm::cuda_stream_view);                     \
  template int64_t first_infinite_penalty<T>(const T*, int64_t, double,        \
                                             rmm::cuda_stream_view);           \
  template double penalty_total<T>(const T*, int64_t, double,                  \
                                   rmm::cuda_stream_view);                     \
  template std::pair<double, double> target_extremes<T>(                       \
      const T*, const T*, int64_t, double, rmm::cuda_stream_view);             \
  template int64_t first_asymmetric<T>(const T*, int64_t,                      \
                                       rmm::cuda_stream_view);                 \
  template double largest_squared_norm<T>(const T*, int64_t, int64_t,          \
                                          rmm::cuda_stream_view);              \
  template double absolute_total<T>(const T*, int64_t, rmm::cuda_stream_view); \
  template std::pair<int64_t, int64_t> sign_counts<T>(const T*, int64_t,       \
                                                      rmm::cuda_stream_view);  \
  CUMLRKT_SVM_LABELS(T, int32_t)                                               \
  CUMLRKT_SVM_LABELS(T, int64_t)                                               \
  CUMLRKT_SVM_LABELS(T, float)                                                 \
  CUMLRKT_SVM_LABELS(T, double)

CUMLRKT_SVM_FLOAT(float)
CUMLRKT_SVM_FLOAT(double)

}  // namespace cumlrkt::svm
