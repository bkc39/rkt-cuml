#include "forest_options.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/support.hpp"

namespace cumlrkt::ensemble {
namespace {

constexpr int64_t most_columns = int64_t{1} << 24;

float plain_ratio(int64_t m, int64_t d) {
  return static_cast<float>(static_cast<double>(m) / static_cast<double>(d));
}

TEST(ForestOptions, ACountOfColumnsIsSampledExactly) {
  constexpr int64_t every = 600;
  for (int64_t d = 1; d <= every; ++d) {
    for (int64_t m = 1; m <= d; ++m) {
      const float ratio = max_features_ratio(m, d);
      ASSERT_EQ(sampled_columns(ratio, d), m) << m << " of " << d;
      ASSERT_TRUE(ratio > 0 && ratio <= 1) << m << " of " << d;
    }
  }
}

TEST(ForestOptions, ACountOfManyColumnsIsSampledExactly) {
  constexpr int64_t step = 104729;
  for (int64_t d : {most_columns, most_columns - 1, int64_t{3721000}}) {
    for (int64_t m = 1; m <= d; m = std::min(m + step, m == d ? d + 1 : d)) {
      const float ratio = max_features_ratio(m, d);
      ASSERT_EQ(sampled_columns(ratio, d), m) << m << " of " << d;
      ASSERT_LE(ratio, 1) << m << " of " << d;
    }
  }
}

TEST(ForestOptions, PythonsRatioSamplesOneColumnFewerFor13Of22) {
  EXPECT_EQ(sampled_columns(plain_ratio(13, 22), 22), 12);
  EXPECT_EQ(sampled_columns(max_features_ratio(13, 22), 22), 13);
}

TEST(ForestOptions, AtLeastOneColumnIsSampled) {
  EXPECT_EQ(sampled_columns(1e-6F, 4), 1);
}

TEST(ForestOptions, RowsAreDrawnAsFloat32Rounds) {
  constexpr int64_t past_float = (int64_t{1} << 24) + 1;
  EXPECT_EQ(drawn_rows(1, 10), 10);
  EXPECT_EQ(drawn_rows(0.25F, 10), 3);
  EXPECT_EQ(drawn_rows(0.04F, 10), 0);
  EXPECT_EQ(drawn_rows(1, past_float), past_float - 1);
}

// The float32 above 2^31 - 128 is 2^31, which cuML's int cannot hold.
TEST(ForestOptions, NoMoreRowsAreDrawnThanAnIntCounts) {
  constexpr int64_t most_rows = (int64_t{1} << 31) - 1;
  constexpr int64_t most_drawn = (int64_t{1} << 31) - 128;
  EXPECT_EQ(drawn_rows(1, most_rows), most_rows + 1);
  EXPECT_EQ(drawn_rows(rows_ratio(1, most_rows), most_rows), most_drawn);
  EXPECT_EQ(rows_ratio(1, most_drawn), 1);
  EXPECT_EQ(rows_ratio(0.3F, most_rows), 0.3F);
}

TEST(ForestOptions, OnlyDevice0TakesMoreThanOneStream) {
  EXPECT_EQ(streams_on(0, 4), 4);
  EXPECT_EQ(streams_on(1, 4), 1);
  EXPECT_EQ(streams_on(1, 1), 1);
}

constexpr int32_t many = 1'000'000;

constexpr forest_options one_tree{
    .criterion = CUML_ENSEMBLE_CRITERION_ENTROPY,
    .n_estimators = 1,
    .max_depth = no_limit,
    .max_leaf_nodes = no_limit,
    .max_features_mode = CUML_ENSEMBLE_MAX_FEATURES_RATIO,
    .max_features = 1,
    .n_bins = 128,
    .min_samples_leaf = 3,
    .min_samples_split = 5,
    .min_impurity_decrease = 0.5,
    .bootstrap = true,
    .max_samples = 0.5,
    .seed = 7,
    .n_streams = many,
    .max_batch_size = 4096};

TEST(ForestOptions, TheStreamsThatRunAreAtMostTheTrees) {
  const tree_grid grid{
      .bins = 32, .batch = 9, .columns_ratio = 0.25F, .rows_ratio = 0.5F};
  const ML::RF_params p =
      forest_params(one_tree, forest_task::classification, grid, 0);
  EXPECT_EQ(p.n_streams, 1);
  EXPECT_EQ(p.tree_params.max_depth, 2147483647);
  EXPECT_EQ(p.tree_params.max_leaves, -1);
  EXPECT_EQ(p.tree_params.max_n_bins, 32);
  EXPECT_EQ(p.tree_params.max_batch_size, 9);
  EXPECT_EQ(p.tree_params.max_features, 0.25F);
  EXPECT_EQ(p.tree_params.min_samples_leaf, 3);
  EXPECT_EQ(p.tree_params.min_samples_split, 5);
  EXPECT_EQ(p.tree_params.min_impurity_decrease, 0.5F);
  EXPECT_EQ(p.tree_params.split_criterion, ML::ENTROPY);
  EXPECT_EQ(p.max_samples, 0.5F);
  EXPECT_EQ(p.seed, 7U);
  forest_options many_trees = one_tree;
  many_trees.n_estimators = many;
  EXPECT_LE(
      forest_params(many_trees, forest_task::classification, grid, 0).n_streams,
      4096);
}

TEST(ForestOptions, OutOfBagAnswersNeedABootstrap) {
  forest_options options = one_tree;
  options.max_samples = 1;
  options.oob_score = true;
  EXPECT_NO_THROW(require_options(options, forest_task::classification));
  options.bootstrap = false;
  EXPECT_THROW(require_options(options, forest_task::classification),
               logic_error);
}

struct known {
  int32_t code;
  ML::CRITERION criterion;
};

void expect_taken(const std::vector<known>& criteria, forest_task task) {
  constexpr tree_grid grid{
      .bins = 1, .batch = 1, .columns_ratio = 1, .rows_ratio = 1};
  forest_options options = one_tree;
  for (const known& k : criteria) {
    options.criterion = k.code;
    EXPECT_EQ(forest_params(options, task, grid, 0).tree_params.split_criterion,
              k.criterion);
  }
}

void expect_refused(int32_t code, forest_task task) {
  forest_options options = one_tree;
  options.criterion = code;
  EXPECT_THROW(require_options(options, task), logic_error) << code;
}

void expect_refused(const std::vector<known>& criteria, forest_task task) {
  for (const known& k : criteria) {
    expect_refused(k.code, task);
  }
}

// A criterion of the other task would end the process in cuML's region.
TEST(ForestOptions, EachTaskTakesItsOwnCriteria) {
  const std::vector<known> classifiers{
      {CUML_ENSEMBLE_CRITERION_GINI, ML::GINI},
      {CUML_ENSEMBLE_CRITERION_ENTROPY, ML::ENTROPY}};
  const std::vector<known> regressors{
      {CUML_ENSEMBLE_CRITERION_MSE, ML::MSE},
      {CUML_ENSEMBLE_CRITERION_POISSON, ML::POISSON},
      {CUML_ENSEMBLE_CRITERION_GAMMA, ML::GAMMA},
      {CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN, ML::INVERSE_GAUSSIAN}};
  expect_taken(classifiers, forest_task::classification);
  expect_refused(regressors, forest_task::classification);
  expect_taken(regressors, forest_task::regression);
  expect_refused(classifiers, forest_task::regression);
}

}  // namespace
}  // namespace cumlrkt::ensemble
