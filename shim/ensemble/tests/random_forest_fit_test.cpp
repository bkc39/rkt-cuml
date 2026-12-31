#include <gtest/gtest.h>
#include <treelite/enum/task_type.h>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_model.hpp"
#include "forest_options.hpp"

namespace cumlrkt::test {
namespace {

using ensemble::forest_options;

template <typename T>
class RandomForestFit : public ::testing::Test {};
using value_types = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RandomForestFit, value_types);

TYPED_TEST(RandomForestFit, ItReportsTheForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> call(res, {});
  ASSERT_EQ(call.run(), "accepted");
  const std::vector<int64_t> facts{call.dtype,     call.task,
                                   call.n_trees,   call.n_features,
                                   call.n_outputs, call.leaf_size};
  const std::vector<int64_t> expected{
      raftrkt::dtype_code<TypeParam>,
      static_cast<int64_t>(treelite::TaskType::kMultiClf),
      4,
      4,
      3,
      3};
  EXPECT_EQ(facts, expected);
  EXPECT_EQ(call.empty_class, -1);
  EXPECT_GT(call.opaque_bytes, 0);
}

TYPED_TEST(RandomForestFit, ItsImportancesAreSharesByColumn) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> call(res, {});
  ASSERT_EQ(call.run(), "accepted");
  ASSERT_EQ(call.importances.count, 1);
  const rr_view& region = call.importances.regions[0];
  const std::vector<int64_t> layout{region.dtype, region.rank, region.shape[0]};
  const std::vector<int64_t> expected{raftrkt::dtype_code<TypeParam>, 1, 4};
  ASSERT_EQ(layout, expected);
  const std::vector<TypeParam> shares = call.importance_values();
  EXPECT_NEAR(std::accumulate(shares.begin(), shares.end(), 0.0), 1.0, 1e-6);
  EXPECT_GT(shares[0], 0.5);
}

TYPED_TEST(RandomForestFit, EitherLayoutOfXGivesOneForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> rows(res, {});
  fit_call<TypeParam> columns(res, {});
  columns.features_like(std::vector<TypeParam>(columns.features), true);
  const std::string by_rows = rows.bytes();
  EXPECT_EQ(columns.bytes(), by_rows);
  fit_call<TypeParam> other(res, {});
  other.options.seed = 1;
  EXPECT_NE(other.bytes(), by_rows);
}

template <typename T>
void expect_no_splits(fit_call<T>& call) {
  EXPECT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.importance_values(),
            std::vector<T>(static_cast<std::size_t>(call.shape.d), 0));
}

// Stumps: one row; one class; leaves too large for any split.
TYPED_TEST(RandomForestFit, AForestOfStumpsIsAForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> one_row(res, {.n = 1});
  expect_no_splits(one_row);
  fit_call<TypeParam> pure(res, {});
  pure.codes_like(every_row<int32_t>(1));
  expect_no_splits(pure);
  fit_call<TypeParam> large_leaves(res, {});
  large_leaves.options.min_samples_leaf = default_rows + 1;
  expect_no_splits(large_leaves);
}

TYPED_TEST(RandomForestFit, AThousandClassesFit) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr fit_shape many_classes{.n = 1024, .k = 1000};
  fit_call<TypeParam> call(res, many_classes);
  call.options.n_estimators = 2;
  call.options.max_batch_size = 4;
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.n_outputs, 1000);
}

TEST(RandomForestFitOptions, MoreBinsThanRowsAreAsManyAsTheRows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr fit_shape few{.n = 40};
  constexpr int32_t more_bins = 1024;
  fit_call<float> asked(res, few);
  asked.options.n_bins = more_bins;
  fit_call<float> given(res, few);
  given.options.n_bins = static_cast<int32_t>(few.n);
  EXPECT_EQ(asked.bytes(), given.bytes());
}

TEST(RandomForestFitOptions, ACountOfColumnsIsTheFractionJustPastIt) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape wide{.n = 256, .d = 22, .learnable = false};
  const resources res;
  const auto ratio = [&](double sampled) {
    fit_call<float> call(res, wide);
    call.options.max_features = sampled / static_cast<double>(wide.d);
    return call.bytes();
  };
  constexpr double columns = 13;
  fit_call<float> thirteen(res, wide);
  thirteen.options.max_features_mode = CUML_ENSEMBLE_MAX_FEATURES_COUNT;
  thirteen.options.max_features = columns;
  const std::string forest = thirteen.bytes();
  EXPECT_EQ(forest, ratio(columns + 0.5));
  EXPECT_NE(forest, ratio(columns - 0.5));
}

TEST(RandomForestFitWeights, ClassWeightsAreTheirProductsWithTheRows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<double> by_class{0.5, 2, 4};
  for (const bool bootstrap : {true, false}) {
    fit_call<float> folded(res, {});
    folded.options.bootstrap = bootstrap;
    folded.weigh(dyadic_weights<float>(default_rows));
    folded.weigh_classes(by_class);
    fit_call<float> products(res, {});
    products.options.bootstrap = bootstrap;
    std::vector<float> w = dyadic_weights<float>(default_rows);
    for (std::size_t i = 0; i < w.size(); ++i) {
      w[i] *= static_cast<float>(
          by_class[static_cast<std::size_t>(products.labels[i])]);
    }
    products.weigh(w);
    EXPECT_EQ(folded.bytes(), products.bytes()) << bootstrap;
  }
}

TEST(RandomForestFitWeights, BalancedWeighsAClassByAllOverItsOwn) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const bool weighted : {true, false}) {
    std::vector<float> w =
        weighted ? dyadic_weights<float>(default_rows) : every_row<float>(1);
    fit_call<float> balanced(res, {});
    balanced.balanced = true;
    fit_call<float> given(res, {});
    std::vector<double> totals(3, 0);
    for (std::size_t i = 0; i < w.size(); ++i) {
      totals.at(static_cast<std::size_t>(given.labels[i])) += w[i];
    }
    const double all = std::accumulate(totals.begin(), totals.end(), 0.0);
    for (double& total : totals) {
      total = all / (3 * total);
    }
    given.weigh_classes(totals);
    if (weighted) {
      balanced.weigh(w);
      given.weigh(w);
    }
    EXPECT_EQ(balanced.bytes(), given.bytes()) << weighted;
  }
}

TEST(RandomForestFitWeights, ClassWeightsOf1AreNoWeights) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_shape noise{.learnable = false};
  fit_call<float> none(res, noise);
  fit_call<float> ones(res, noise);
  ones.weigh_classes({1, 1, 1});
  EXPECT_TRUE(ones.checked().weights.is_empty());
  EXPECT_EQ(ones.bytes(), none.bytes());
}

TYPED_TEST(RandomForestFit, WeightsOf1GrowTheForestOfNoWeights) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr fit_shape noise{.n = 777, .learnable = false};
  for (const bool bootstrap : {false, true}) {
    fit_call<TypeParam> none(res, noise);
    fit_call<TypeParam> ones(res, noise);
    none.options.bootstrap = bootstrap;
    ones.options.bootstrap = bootstrap;
    ones.weigh(std::vector<TypeParam>(noise.n, 1));
    EXPECT_FALSE(ones.checked().weights.is_empty());
    EXPECT_EQ(ones.bytes(), none.bytes());
  }
}

TEST(RandomForestFitWeights, RowsOfWeight0AreLeftOut) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<float> call(res, {});
  constexpr std::size_t kept = 200;
  std::vector<float> w = every_row<float>(1);
  for (std::size_t i = kept; i < w.size(); ++i) {
    w[i] = 0;
  }
  call.weigh(w);
  call.options.bootstrap = false;
  EXPECT_EQ(call.checked().size.rows, kept);
  EXPECT_EQ(call.run(), "accepted");
}

// #199 grows its forests through the same template.
TYPED_TEST(RandomForestFit, ARegressionGrowsThroughTheSameTemplate) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<TypeParam> call(res, {});
  auto checked = call.checked();
  const std::vector<TypeParam> y(call.labels.begin(), call.labels.end());
  const auto targets = on_device(call.handle(), y);
  checked.params.tree_params.split_criterion = ML::MSE;
  checked.size.outputs = 1;
  checked.size.bin_bytes = ensemble::count_and_weight_bytes;
  const ensemble::training<TypeParam, TypeParam> regression{
      checked.x,         targets.data(),
      checked.row_major, std::move(checked.weights),
      checked.params,    checked.size};
  ensemble::fitted<TypeParam> grown = ensemble::grow(call.handle(), regression);
  const ensemble::forest held(call.handle(), std::move(grown.model));
  EXPECT_EQ(held.shape().task,
            static_cast<int32_t>(treelite::TaskType::kRegressor));
  EXPECT_EQ(held.shape().n_outputs, 1);
}

}  // namespace
}  // namespace cumlrkt::test
