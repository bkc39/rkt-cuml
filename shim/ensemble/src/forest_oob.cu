#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <cstdint>
#include <cuda/std/functional>
#include <cuda/stream>
#include <limits>
#include <raft/core/handle.hpp>
#include <rmm/exec_policy.hpp>

#include "cumlrkt/device.cuh"
#include "cumlrkt/r2.cuh"
#include "cumlrkt/support.hpp"
#include "forest_maximum.cuh"
#include "forest_oob.hpp"

namespace cumlrkt::ensemble {

namespace {

template <typename T>
struct mean_undrawn {
  tree_answers<T> of;
  double* out;

  __device__ void operator()(int64_t i) const {
    const int64_t row = i / of.outputs;
    const T* answers = of.values + (row * of.trees * of.outputs);
    double sum = 0;
    int64_t left_out = 0;
    for (int64_t tree = 0; tree < of.trees; ++tree) {
      if (!of.drawn[(tree * of.stride) + row]) {
        sum += static_cast<double>(
            answers[(tree * of.outputs) + (i % of.outputs)]);
        ++left_out;
      }
    }
    out[i] = left_out == 0 ? std::numeric_limits<double>::quiet_NaN()
                           : over(sum, static_cast<double>(left_out));
  }
};

template <typename T>
struct copy_value {
  const T* first;
  int64_t stride;
  matrix<T, int64_t> into;

  __device__ void operator()(int64_t i) const {
    into.data[i] = first[((i % into.d) * stride) + (i / into.d)];
  }
};

// A row without an answer has none for any output.
struct answered {
  const double* answers;
  int64_t outputs;

  __device__ bool operator()(int64_t row) const {
    return !isnan(answers[row * outputs]);
  }
};

struct is_right {
  answered has_answer;
  const int32_t* codes;

  __device__ bool operator()(int64_t row) const {
    const int64_t k = has_answer.outputs;
    return has_answer(row) &&
           first_maximum(has_answer.answers + (row * k), k) == codes[row];
  }
};

template <typename Predicate>
struct one_where {
  Predicate holds;

  __device__ int64_t operator()(int64_t row) const {
    return holds(row) ? 1 : 0;
  }
};

template <typename Predicate>
int64_t count_where(Predicate p, int64_t n, cuda::stream_ref stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  return thrust::transform_reduce(rmm::exec_policy(stream), rows, rows + n,
                                  one_where<Predicate>{p}, int64_t{0},
                                  cuda::std::plus<int64_t>{});
}

int64_t require_answers(const answered& has_answer, int64_t n,
                        cuda::stream_ref stream) {
  const int64_t count = count_where(has_answer, n, stream);
  if (count == 0) {
    throw logic_error(
        "oob-score: every tree drew every row; raise #:n-estimators or lower "
        "#:max-samples");
  }
  return count;
}

template <typename V>
buffer<V> kept(const V* values, const answered& has_answer, int64_t n,
               int64_t count, cuda::stream_ref stream) {
  buffer<V> out = scratch<V>(count, stream);
  thrust::copy_if(rmm::exec_policy(stream), values, values + n,
                  thrust::counting_iterator<int64_t>(0), out.begin(),
                  has_answer);
  return out;
}

}  // namespace

template <typename T>
void average_undrawn(const raft::handle_t& handle, const tree_answers<T>& trees,
                     int64_t rows, double* out) {
  each(handle, rows * trees.outputs, mean_undrawn<T>{trees, out});
}

template <typename T>
void copy_rows(const raft::handle_t& handle, const features<T>& from,
               int64_t first, const matrix<T, int64_t>& into) {
  each(handle, into.n * into.d, copy_value<T>{from.x + first, from.n, into});
}

double answers_score(const raft::handle_t& handle, const double* answers,
                     const int32_t* codes, int64_t n, int64_t outputs) {
  const cuda::stream_ref stream = stream_of(handle);
  const answered has_answer{answers, outputs};
  const int64_t count = require_answers(has_answer, n, stream);
  const int64_t right = count_where(is_right{has_answer, codes}, n, stream);
  return static_cast<double>(right) / static_cast<double>(count);
}

// Without the other rows, so that the sums round as r2-score's of those left.
template <typename T>
double answers_score(const raft::handle_t& handle, const double* answers,
                     const T* targets, int64_t n, int64_t outputs) {
  const cuda::stream_ref stream = stream_of(handle);
  constexpr sample_weights none{nullptr, nullptr, 0};
  const answered has_answer{answers, outputs};
  const int64_t count = require_answers(has_answer, n, stream);
  if (count == n) {
    return r2_of(targets, answers, n, none, stream);
  }
  const buffer<T> y = kept(targets, has_answer, n, count, stream);
  const buffer<double> p = kept(answers, has_answer, n, count, stream);
  return r2_of(y.data(), p.data(), count, none, stream);
}

#define CUMLRKT_OUT_OF_BAG(T)                                                 \
  template void average_undrawn<T>(const raft::handle_t&,                     \
                                   const tree_answers<T>&, int64_t, double*); \
  template void copy_rows<T>(const raft::handle_t&, const features<T>&,       \
                             int64_t, const matrix<T, int64_t>&);             \
  template double answers_score<T>(const raft::handle_t&, const double*,      \
                                   const T*, int64_t, int64_t);

CUMLRKT_OUT_OF_BAG(float)
CUMLRKT_OUT_OF_BAG(double)

}  // namespace cumlrkt::ensemble
