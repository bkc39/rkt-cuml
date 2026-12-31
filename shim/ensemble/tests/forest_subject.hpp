#pragma once

#include <gtest/gtest.h>
#include <treelite/enum/operator.h>
#include <treelite/enum/task_type.h>
#include <treelite/gtil.h>
#include <treelite/tree.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <raft/core/handle.hpp>
#include <random>
#include <rmm/device_uvector.hpp>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "forest_reader.hpp"
#include "forest_writer.hpp"

namespace cumlrkt::test {

struct tree_shape {
  int depth;
  int32_t leaf_size;
};

// Values that are multiples of 1/8 add up without a rounding.
class grower {
 public:
  explicit grower(int32_t features = 3) : features_(features) {}

  [[nodiscard]] int32_t features() const {
    return features_;
  }

  template <typename T>
  std::vector<node_spec<T>> tree(const tree_shape& shape) {
    const int32_t splits = (1 << shape.depth) - 1;
    std::vector<node_spec<T>> nodes;
    nodes.reserve(std::size_t{2} << shape.depth);
    for (int32_t i = 0; i < splits; ++i) {
      nodes.push_back(split<T>(below(features_), treelite::Operator::kLT,
                               eighth<T>(), (2 * i) + 1, (2 * i) + 2));
      nodes.back().default_left = below(2) == 0;
    }
    for (int32_t i = 0; i <= splits; ++i) {
      nodes.push_back(shape.leaf_size == 1 ? leaf(eighth<T>())
                                           : leaf(eighths<T>(shape.leaf_size)));
    }
    return nodes;
  }

  template <typename T>
  std::vector<T> rows(int n) {
    constexpr int one_in = 10;
    std::vector<T> x = eighths<T>(n * features_);
    for (T& v : x) {
      v = below(one_in) == 0 ? std::numeric_limits<T>::quiet_NaN() : v;
    }
    return x;
  }

 private:
  int32_t below(int32_t n) {
    return static_cast<int32_t>(random_() % static_cast<uint32_t>(n));
  }
  template <typename T>
  T eighth() {
    constexpr int32_t half = 32;
    constexpr T eighths = 8;
    return static_cast<T>(below(2 * half) - half) / eighths;
  }

  template <typename T>
  std::vector<T> eighths(int32_t n) {
    std::vector<T> values(static_cast<std::size_t>(n));
    std::ranges::generate(values, [&] { return eighth<T>(); });
    return values;
  }

  int32_t features_;
  std::mt19937 random_;
};

inline std::vector<double> distinct_eighths(int32_t n) {
  constexpr int32_t distinct = 101;
  constexpr double eighths = 8;
  std::vector<double> values;
  for (int32_t i = 0; i < n; ++i) {
    values.push_back((1 + (i % distinct)) / eighths);
  }
  return values;
}

struct outline {
  int trees;
  int depth;
  int32_t outputs = 1;
  bool vector_leaves = false;
};

template <typename T>
forest_spec<T> grown(grower& random, const outline& o) {
  forest_spec<T> spec;
  spec.n_features = random.features();
  if (o.outputs > 1) {
    spec.task = treelite::TaskType::kMultiClf;
    spec.num_class = {o.outputs};
    spec.postprocessor = "identity_multiclass";
    spec.base_scores = distinct_eighths(o.outputs);
  }
  const int32_t leaf_size = o.vector_leaves ? o.outputs : 1;
  spec.leaf_shape = {1, leaf_size};
  if (o.vector_leaves) {
    spec.output_ids = {-1};
  } else {
    spec.output_ids.resize(static_cast<std::size_t>(o.outputs));
    std::iota(spec.output_ids.begin(), spec.output_ids.end(), 0);
  }
  for (int t = 0; t < o.trees; ++t) {
    spec.trees.push_back(random.tree<T>(
        {.depth = t % 3 == 1 ? 0 : o.depth, .leaf_size = leaf_size}));
  }
  return spec;
}

template <typename T>
class subject {
 public:
  subject(const raft::handle_t& handle, const forest_spec<T>& spec,
          std::vector<T> x)
      : handle_(handle),
        features_(spec.n_features),
        host_(read(spec)),
        forest_(handle, read(spec)),
        x_(std::move(x)),
        in_(on_device(handle, x_)) {}

  [[nodiscard]] ensemble::predictor<T> by(
      int64_t row_limit = ensemble::every_row) {
    return {handle_, forest_, {in_.data(), rows(), features_}, row_limit};
  }
  [[nodiscard]] ensemble::predictor<T> on(const raft::handle_t& handle) {
    return {handle, forest_, {in_.data(), rows(), features_}};
  }
  [[nodiscard]] ensemble::forest& model() {
    return forest_;
  }
  [[nodiscard]] std::vector<T> by_treelite(treelite::gtil::PredictKind kind,
                                           int64_t columns) const {
    std::vector<T> out(static_cast<std::size_t>(rows() * columns));
    treelite::gtil::Configuration config;
    config.nthread = 1;
    config.pred_kind = kind;
    treelite::gtil::Predict(*host_, x_.data(), static_cast<uint64_t>(rows()),
                            out.data(), config);
    return out;
  }
  [[nodiscard]] std::vector<int32_t> leaves_by_treelite(int64_t trees) const {
    const std::vector<T> ids =
        by_treelite(treelite::gtil::PredictKind::kPredictLeafID, trees);
    return {ids.begin(), ids.end()};
  }

 private:
  static std::unique_ptr<treelite::Model> read(const forest_spec<T>& spec) {
    return ensemble::read_scanned_forest(write_forest(spec).bytes);
  }
  [[nodiscard]] int64_t rows() const {
    return static_cast<int64_t>(x_.size()) / features_;
  }

  const raft::handle_t& handle_;
  int64_t features_;
  std::unique_ptr<treelite::Model> host_;
  ensemble::forest forest_;
  std::vector<T> x_;
  rmm::device_uvector<T> in_;
};

// nvForest sums a row into memory that it does not clear, so a zeroed pool
// would hide the fault.
inline void dirty_default_pool(const raft::handle_t& handle) {
  constexpr std::size_t bytes = std::size_t{1} << 28;
  constexpr int filler = 0x41;
  const cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  void* block = nullptr;
  ASSERT_EQ(cudaMallocAsync(&block, bytes, stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(block, filler, bytes, stream), cudaSuccess);
  ASSERT_EQ(cudaFreeAsync(block, stream), cudaSuccess);
}

}  // namespace cumlrkt::test
