#include <cuda_runtime_api.h>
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

TYPED_TEST(RandomForestFit, ItReportsTheForestAndItsImportances) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> call(res, {});
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.dtype, raftrkt::dtype_code<TypeParam>);
  EXPECT_EQ(call.task, static_cast<int32_t>(treelite::TaskType::kMultiClf));
  EXPECT_EQ(call.n_trees, 4);
  EXPECT_EQ(call.n_features, 4);
  EXPECT_EQ(call.n_outputs, 3);
  EXPECT_EQ(call.leaf_size, 3);
  EXPECT_GT(call.opaque_bytes, 0);
  ASSERT_EQ(call.importances.count, 1);
  EXPECT_EQ(call.importances.regions[0].dtype, raftrkt::dtype_code<TypeParam>);
  EXPECT_EQ(call.importances.regions[0].rank, 1);
  ASSERT_EQ(call.importances.regions[0].shape[0], 4);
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

// Stumps: one row; one class; a depth that no split reaches.
TYPED_TEST(RandomForestFit, AForestOfStumpsIsAForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> one_row(res, {.n = 1});
  EXPECT_EQ(one_row.run(), "accepted");
  EXPECT_EQ(one_row.importance_values(), std::vector<TypeParam>(4, 0));
  fit_call<TypeParam> pure(res, {});
  pure.codes_like(std::vector<int32_t>(256, 1));
  EXPECT_EQ(pure.run(), "accepted");
  fit_call<TypeParam> large_leaves(res, {});
  large_leaves.options.min_samples_leaf = 1000;
  EXPECT_EQ(large_leaves.run(), "accepted");
}

TYPED_TEST(RandomForestFit, AThousandClassesFit) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> call(res, {.n = 1024, .k = 1000});
  call.options.n_estimators = 2;
  call.options.max_batch_size = 8;
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.n_outputs, 1000);
}

TEST(RandomForestFitOptions, MoreBinsThanRowsAreAsManyAsTheRows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<float> asked(res, {.n = 40});
  asked.options.n_bins = 1024;
  fit_call<float> given(res, {.n = 40});
  given.options.n_bins = 40;
  EXPECT_EQ(asked.bytes(), given.bytes());
}

TEST(RandomForestFitOptions, ACountOfColumnsIsTheFractionJustPastIt) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape wide{.n = 256, .d = 22, .learnable = false};
  const resources res;
  const auto ratio = [&](double columns) {
    fit_call<float> call(res, wide);
    call.options.max_features = columns / static_cast<double>(wide.d);
    return call.bytes();
  };
  fit_call<float> thirteen(res, wide);
  thirteen.options.max_features_mode = CUML_ENSEMBLE_MAX_FEATURES_COUNT;
  thirteen.options.max_features = 13;
  const std::string forest = thirteen.bytes();
  EXPECT_EQ(forest, ratio(13.5));
  EXPECT_NE(forest, ratio(12.5));
}

TEST(RandomForestFitWeights, ClassWeightsAreTheirProductsWithTheRows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<double> by_class{0.5, 2, 4};
  for (const bool bootstrap : {true, false}) {
    fit_call<float> folded(res, {});
    folded.options.bootstrap = bootstrap;
    folded.weigh(dyadic_weights<float>(256));
    folded.weigh_classes(by_class);
    fit_call<float> products(res, {});
    products.options.bootstrap = bootstrap;
    std::vector<float> w = dyadic_weights<float>(256);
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
        weighted ? dyadic_weights<float>(256) : std::vector<float>(256, 1);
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
  EXPECT_EQ(ones.bytes(), none.bytes());
}

TEST(RandomForestFitWeights, RowsOfWeight0AreLeftOut) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<float> call(res, {});
  std::vector<float> w(256, 1);
  for (std::size_t i = 200; i < w.size(); ++i) {
    w[i] = 0;
  }
  call.weigh(w);
  call.options.bootstrap = false;
  EXPECT_EQ(call.checked().size.rows, 200);
  EXPECT_EQ(call.run(), "accepted");
}

TEST(RandomForestFitRegion, ACudaErrorThatAnotherCallLeftDoesNotEnterIt) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<float> call(res, {});
  const auto checked = call.checked();
  const raft::handle_t handle =
      ensemble::with_streams(call.handle(), checked.size.streams);
  forest model;
  std::vector<float> importances(4);
  constexpr int no_such_device = 4096;
  ASSERT_NE(cudaSetDevice(no_such_device), cudaSuccess);
  ASSERT_NE(cudaPeekAtLastError(), cudaSuccess);
  EXPECT_NO_THROW(
      ensemble::run_region(handle, checked, model.out(), importances.data()));
  EXPECT_NE(model.get(), nullptr);
  static_cast<void>(cudaGetLastError());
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
