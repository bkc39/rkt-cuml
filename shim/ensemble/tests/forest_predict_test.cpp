#include "forest_predict.hpp"

#include <gtest/gtest.h>
#include <treelite/gtil.h>
#include <treelite/tree.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_model.hpp"
#include "forest_reader.hpp"
#include "forest_writer.hpp"

namespace cumlrkt::test {
namespace {

using ensemble::predictor;
using treelite::Operator;
using treelite::gtil::PredictKind;

constexpr int few_trees = 32;
constexpr int more_trees = 256;
constexpr int few_rows = 100;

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
      nodes.push_back(split<T>(below(features_), Operator::kLT, eighth<T>(),
                               (2 * i) + 1, (2 * i) + 2));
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
    spec.base_scores.assign(static_cast<std::size_t>(o.outputs), 1);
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

  [[nodiscard]] predictor<T> by(int64_t row_limit = ensemble::every_row) {
    return {handle_, forest_, {in_.data(), rows(), features_}, row_limit};
  }
  [[nodiscard]] std::vector<T> by_treelite(PredictKind kind,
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
    const std::vector<T> ids = by_treelite(PredictKind::kPredictLeafID, trees);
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
void dirty_default_pool(const raft::handle_t& handle) {
  constexpr std::size_t bytes = std::size_t{1} << 28;
  constexpr int filler = 0x41;
  const cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  void* block = nullptr;
  ASSERT_EQ(cudaMallocAsync(&block, bytes, stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(block, filler, bytes, stream), cudaSuccess);
  ASSERT_EQ(cudaFreeAsync(block, stream), cudaSuccess);
}

template <typename T>
class ForestPredict : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestPredict, floats);

template <typename T>
void expect_treelites_answers(const raft::handle_t& handle, subject<T>& f,
                              const outline& o, int64_t row_limit) {
  const predictor<T> by = f.by(row_limit);
  EXPECT_EQ(on_host(handle, by.values()),
            f.by_treelite(PredictKind::kPredictDefault, o.outputs));
  EXPECT_EQ(on_host(handle, by.per_tree()),
            f.by_treelite(PredictKind::kPredictPerTree, by.per_tree_columns()));
  EXPECT_EQ(on_host(handle, by.leaf_ids()), f.leaves_by_treelite(o.trees));
}

TYPED_TEST(ForestPredict, EveryOutputIsTreelitesOwnHoweverTheRowsAreCut) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  for (const outline& o :
       {outline{.trees = few_trees, .depth = 4},
        outline{.trees = few_trees, .depth = 3, .outputs = 4},
        outline{.trees = few_trees,
                .depth = 3,
                .outputs = 5,
                .vector_leaves = true}}) {
    subject<T> f(handle, grown<T>(random, o), random.rows<T>(few_rows));
    for (const int64_t limit : {int64_t{1}, int64_t{7}, int64_t{32},
                                int64_t{33}, ensemble::every_row}) {
      const testing::ScopedTrace trace(__FILE__, __LINE__,
                                       std::to_string(o.outputs) +
                                           " outputs, batches of " +
                                           std::to_string(limit));
      expect_treelites_answers(handle, f, o, limit);
    }
  }
}

TYPED_TEST(ForestPredict, ATreeOfOneNodeHasLeafZero) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  subject<T> f(handle, grown<T>(random, {.trees = 1, .depth = 0}),
               random.rows<T>(4));
  EXPECT_EQ(on_host(handle, f.by().leaf_ids()), std::vector<int32_t>(4, 0));
}

TYPED_TEST(ForestPredict, OutputsTooWideForSharedMemoryAreStillRight) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int32_t classes = 1000;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  for (const bool vector_leaves : {true, false}) {
    const int trees = vector_leaves ? few_trees : 2 * classes;
    subject<T> f(handle,
                 grown<T>(random, {.trees = trees,
                                   .depth = 2,
                                   .outputs = classes,
                                   .vector_leaves = vector_leaves}),
                 random.rows<T>(few_rows));
    dirty_default_pool(handle);
    EXPECT_EQ(on_host(handle, f.by().values()),
              f.by_treelite(PredictKind::kPredictDefault, classes))
        << vector_leaves;
  }
}

TYPED_TEST(ForestPredict, ARowOfXWiderThanSharedMemoryIsStillRight) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int32_t features = 30000;
  constexpr int32_t classes = 128;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random(features);
  subject<T> f(handle,
               grown<T>(random, {.trees = more_trees,
                                 .depth = 3,
                                 .outputs = classes,
                                 .vector_leaves = true}),
               random.rows<T>(few_rows));
  dirty_default_pool(handle);
  EXPECT_EQ(on_host(handle, f.by().values()),
            f.by_treelite(PredictKind::kPredictDefault, classes));
}

// Treelite divides a softmax by its sum as a float, too coarse for float64.
template <typename T>
std::vector<long double> transformed(const std::string& name,
                                     std::span<const T> sums) {
  std::vector<long double> out(sums.begin(), sums.end());
  if (name == "softmax") {
    long double total = 0;
    for (long double& v : out) {
      v = std::exp(v);
      total += v;
    }
    for (long double& v : out) {
      v /= total;
    }
  } else {
    for (long double& v : out) {
      v = 1 / (1 + std::exp(-v));
    }
  }
  return out;
}

template <typename T>
void expect_near(std::span<const T> got, const std::vector<long double>& want) {
  constexpr long double ulps = 64;
  constexpr long double unit = std::numeric_limits<T>::epsilon();
  for (std::size_t i = 0; i < want.size(); ++i) {
    ASSERT_LE(std::abs(got[i] - want[i]), want[i] * ulps * unit) << i;
  }
}

TYPED_TEST(ForestPredict, ATransformOfWideOutputsIsThatOfTheirSums) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int32_t classes = 1000;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  auto spec = grown<T>(random, {.trees = few_trees,
                                .depth = 2,
                                .outputs = classes,
                                .vector_leaves = true});
  const std::vector<T> x = random.rows<T>(few_rows);
  const std::vector<T> sums =
      subject<T>(handle, spec, x)
          .by_treelite(PredictKind::kPredictDefault, classes);
  for (const std::string name : {"softmax", "multiclass_ova"}) {
    spec.postprocessor = name;
    dirty_default_pool(handle);
    const std::vector<T> got =
        on_host(handle, subject<T>(handle, spec, x).by().values());
    for (std::size_t row = 0; row < few_rows; ++row) {
      const auto of = [&](const std::vector<T>& all) {
        return std::span(all).subspan(row * classes, classes);
      };
      expect_near<T>(of(got), transformed<T>(name, of(sums)));
    }
  }
}

TYPED_TEST(ForestPredict, MoreTreesThanSharedMemoryHoldsAreStillRight) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int trees = 25600;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  subject<T> f(handle, grown<T>(random, {.trees = trees, .depth = 1}),
               random.rows<T>(few_rows));
  dirty_default_pool(handle);
  EXPECT_EQ(on_host(handle, f.by().per_tree()),
            f.by_treelite(PredictKind::kPredictPerTree, trees));
  dirty_default_pool(handle);
  EXPECT_EQ(on_host(handle, f.by().leaf_ids()), f.leaves_by_treelite(trees));
}

TYPED_TEST(ForestPredict, AWideVectorLeafIsGatheredWhole) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int32_t classes = 900;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  subject<T> f(handle,
               grown<T>(random, {.trees = few_trees,
                                 .depth = 2,
                                 .outputs = classes,
                                 .vector_leaves = true}),
               random.rows<T>(few_rows));
  dirty_default_pool(handle);
  EXPECT_EQ(on_host(handle, f.by().per_tree()),
            f.by_treelite(PredictKind::kPredictPerTree,
                          int64_t{few_trees} * classes));
}

}  // namespace
}  // namespace cumlrkt::test
