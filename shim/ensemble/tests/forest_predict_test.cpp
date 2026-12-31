#include "forest_predict.hpp"

#include <gtest/gtest.h>
#include <treelite/gtil.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_subject.hpp"

namespace cumlrkt::test {
namespace {

using ensemble::predictor;
using treelite::gtil::PredictKind;

constexpr int few_trees = 32;
constexpr int more_trees = 256;
constexpr int few_rows = 100;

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

TYPED_TEST(ForestPredict, BaseScoresPastTheOutputsAreNotRead) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  grower random;
  for (const int32_t classes : {4, 1000}) {
    auto spec = grown<T>(random, {.trees = few_trees,
                                  .depth = 2,
                                  .outputs = classes,
                                  .vector_leaves = true});
    const std::vector<T> x = random.rows<T>(few_rows);
    const std::vector<T> expected =
        subject<T>(handle, spec, x)
            .by_treelite(PredictKind::kPredictDefault, classes);
    spec.base_scores.insert(spec.base_scores.end(), {2, 3, 4});
    subject<T> f(handle, spec, x);
    dirty_default_pool(handle);
    EXPECT_EQ(on_host(handle, f.by().values()), expected) << classes;
    EXPECT_EQ(
        on_host(handle, f.by().per_tree()),
        f.by_treelite(PredictKind::kPredictPerTree, f.by().per_tree_columns()))
        << classes;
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

// The widest outputs that nvForest sums, and one more.
template <typename T>
void expect_sums_right_about(const raft::handle_t& handle, grower& random,
                             int64_t widest) {
  for (const int64_t classes : {widest, widest + 1}) {
    subject<T> f(handle,
                 grown<T>(random, {.trees = more_trees,
                                   .depth = 2,
                                   .outputs = static_cast<int32_t>(classes),
                                   .vector_leaves = true}),
                 random.rows<T>(few_rows));
    dirty_default_pool(handle);
    EXPECT_EQ(on_host(handle, f.by().values()),
              f.by_treelite(PredictKind::kPredictDefault, classes))
        << classes;
  }
}

TYPED_TEST(ForestPredict, SumsAreRightOnBothSidesOfWhatSharedMemoryHolds) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int64_t least_threads = 32;
  constexpr int64_t most_threads = 256;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const int64_t shared = ensemble::shared_values<T>(0);
  grower narrow;
  expect_sums_right_about<T>(handle, narrow, shared / least_threads);
  grower wide(static_cast<int32_t>(shared) + 1);
  expect_sums_right_about<T>(handle, wide, shared / most_threads);
}

TYPED_TEST(ForestPredict, TreesAreRightOnBothSidesOfWhatSharedMemoryHolds) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const auto shared = static_cast<int>(ensemble::shared_values<T>(0));
  grower random;
  for (const int trees : {shared, shared + 1}) {
    subject<T> f(handle, grown<T>(random, {.trees = trees, .depth = 1}),
                 random.rows<T>(few_rows));
    dirty_default_pool(handle);
    EXPECT_EQ(on_host(handle, f.by().per_tree()),
              f.by_treelite(PredictKind::kPredictPerTree, trees))
        << trees;
    dirty_default_pool(handle);
    EXPECT_EQ(on_host(handle, f.by().leaf_ids()), f.leaves_by_treelite(trees))
        << trees;
  }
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
