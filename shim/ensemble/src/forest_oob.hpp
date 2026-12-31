#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda/stream>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/support.hpp"
#include "forest_features.hpp"
#include "forest_limits.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"

namespace cumlrkt::ensemble {

// Of consecutive rows, a row's trees one after another.
template <typename T>
struct tree_answers {
  const T* values;
  // The first row's mark by the first tree; the next tree's is stride further.
  const bool* drawn;
  int64_t stride;
  int64_t trees;
  int64_t outputs;
};

// For each row and output the mean of the trees that did not draw the row,
// added up in float64 and in the trees' order as cuML's Python does, or NaN
// where every tree drew it.
template <typename T>
void average_undrawn(const raft::handle_t& handle, const tree_answers<T>& trees,
                     int64_t rows, double* out);

// Rows first and on of a column-major matrix.
template <typename T>
void copy_rows(const raft::handle_t& handle, const features<T>& from,
               int64_t first, const matrix<T, int64_t>& into);

// The share of the rows with an answer whose first maximum is their code.
double answers_score(const raft::handle_t& handle, const double* answers,
                     const int32_t* codes, int64_t n, int64_t outputs);

// The R2 of the rows with an answer.
template <typename T>
double answers_score(const raft::handle_t& handle, const double* answers,
                     const T* targets, int64_t n, int64_t outputs);

template <typename T>
buffer<double> undrawn_means(const raft::handle_t& handle, forest& f,
                             const features<T>& x, const buffer<bool>& drawn,
                             int64_t at_once) {
  const cuda::stream_ref stream = stream_of(handle);
  const forest_shape& shape = f.shape();
  const int64_t most = std::min(
      x.n,
      rows_at_once(std::max(shape.per_tree_outputs(), x.row_major ? 1 : x.d),
                   at_once));
  buffer<double> means = scratch<double>(x.n * shape.n_outputs, stream);
  buffer<T> copy = scratch<T>(x.row_major ? 0 : most * x.d, stream);
  for (int64_t first = 0; first < x.n; first += most) {
    const int64_t n = std::min(most, x.n - first);
    // A prediction only reads its rows.
    const matrix<T, int64_t> rows{
        x.row_major ? const_cast<T*>(x.x) + (first * x.d) : copy.data(), n,
        x.d};
    if (!x.row_major) {
      copy_rows(handle, x, first, rows);
    }
    const buffer<T> answers = predictor<T>(handle, f, rows).per_tree();
    average_undrawn<T>(handle,
                       {.values = answers.data(),
                        .drawn = drawn.data() + first,
                        .stride = x.n,
                        .trees = shape.n_trees,
                        .outputs = shape.n_outputs},
                       n, means.data() + (first * shape.n_outputs));
  }
  return means;
}

// What the trees that did not draw a row say of it, n x outputs and row-major.
struct oob_result {
  buffer<double> answers;
  double score;
};

// Frees the marks once they are read.
template <typename T, typename L>
oob_result out_of_bag(const raft::handle_t& handle, forest& f,
                      const features<T>& x, const L* targets,
                      buffer<bool>&& drawn, int64_t at_once = values_at_once) {
  buffer<double> answers = [&] {
    const buffer<bool> read_once = std::move(drawn);
    return undrawn_means(handle, f, x, read_once, at_once);
  }();
  const double score =
      answers_score(handle, answers.data(), targets, x.n, f.shape().n_outputs);
  return {std::move(answers), score};
}

}  // namespace cumlrkt::ensemble
