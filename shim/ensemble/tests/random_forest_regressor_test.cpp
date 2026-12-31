#include <gtest/gtest.h>
#include <treelite/enum/task_type.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_regress_fixture.hpp"
#include "forest_subject.hpp"

namespace cumlrkt::test {
namespace {

template <typename T>
class RandomForestRegressor : public ::testing::Test {};
using value_types = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RandomForestRegressor, value_types);

constexpr fit_shape many_targets{.k = 64, .learnable = false};

template <typename T>
void expect_a_report(const resources& res, int32_t criterion) {
  regression_call<T> call(res, {});
  call.options.criterion = criterion;
  ASSERT_EQ(call.run(), "accepted");
  const std::vector<int64_t> facts{call.dtype,     call.task,
                                   call.n_trees,   call.n_features,
                                   call.n_outputs, call.leaf_size};
  const std::vector<int64_t> expected{
      raftrkt::dtype_code<T>,
      static_cast<int64_t>(treelite::TaskType::kRegressor),
      4,
      4,
      1,
      1};
  EXPECT_EQ(facts, expected);
  EXPECT_GT(call.opaque_bytes, 0);
  const std::vector<T> shares = call.importance_values();
  EXPECT_NEAR(std::accumulate(shares.begin(), shares.end(), 0.0), 1.0, 1e-6);
  EXPECT_GT(shares[0], 0.5);
}

TYPED_TEST(RandomForestRegressor, ItReportsTheForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const int32_t criterion : every_regression) {
    SCOPED_TRACE(criterion);
    expect_a_report<TypeParam>(res, criterion);
  }
}

TYPED_TEST(RandomForestRegressor, ATreeWithoutLimitsPredictsItsTargets) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const int32_t criterion : every_regression) {
    SCOPED_TRACE(criterion);
    whole_tree<TypeParam> call(res, criterion);
    ASSERT_EQ(call.run(), "accepted");
    EXPECT_EQ(regressed(res, call), call.labels);
  }
}

TYPED_TEST(RandomForestRegressor, EachCriterionGrowsItsOwnForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  std::vector<std::string> forests;
  for (const int32_t criterion : every_regression) {
    regression_call<TypeParam> call(res, many_targets);
    call.options.criterion = criterion;
    call.options.max_depth = 4;
    forests.push_back(call.bytes());
  }
  std::ranges::sort(forests);
  EXPECT_EQ(std::ranges::adjacent_find(forests), forests.end());
}

// Whole targets, whose sums are exact in any order.
TYPED_TEST(RandomForestRegressor, LayoutStreamsAndBatchesGiveOneForest) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  regression_call<TypeParam> once(res, many_targets);
  const std::string forest = once.bytes();
  regression_call<TypeParam> columns(res, many_targets);
  columns.features_like(std::vector<TypeParam>(columns.features), true);
  EXPECT_EQ(columns.bytes(), forest);
  for (const int32_t streams : {1, 4}) {
    for (const int32_t batch : {1, 7}) {
      regression_call<TypeParam> call(res, many_targets);
      call.options.n_streams = streams;
      call.options.max_batch_size = batch;
      EXPECT_EQ(call.bytes(), forest) << streams << ", " << batch;
    }
  }
  regression_call<TypeParam> other(res, many_targets);
  other.options.seed = 1;
  EXPECT_NE(other.bytes(), forest);
}

template <typename T>
void expect_everywhere(const resources& res, regression_call<T>& call,
                       T value) {
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(regressed(res, call),
            std::vector<T>(static_cast<std::size_t>(call.shape.n), value));
}

TYPED_TEST(RandomForestRegressor, AForestOfStumpsPredictsTheMean) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr TypeParam some_target = 7.5;
  for (const int32_t criterion : every_regression) {
    SCOPED_TRACE(criterion);
    regression_call<TypeParam> one_row(res, {.n = 1, .k = 1});
    one_row.options.criterion = criterion;
    expect_everywhere<TypeParam>(res, one_row, 1);
    regression_call<TypeParam> constant(res, {});
    constant.options.criterion = criterion;
    constant.codes_like(every_row(some_target));
    expect_everywhere(res, constant, some_target);
  }
  regression_call<TypeParam> zeros(res, {});
  zeros.options.criterion = CUML_ENSEMBLE_CRITERION_POISSON;
  zeros.codes_like(every_row<TypeParam>(0));
  expect_everywhere<TypeParam>(res, zeros, 0);
  regression_call<TypeParam> large_leaves(res, {.k = 1});
  large_leaves.options.min_samples_leaf = default_rows + 1;
  large_leaves.options.bootstrap = false;
  std::vector<TypeParam> halves = every_row<TypeParam>(1);
  std::fill_n(halves.begin(), default_rows / 2, 2);
  large_leaves.codes_like(halves);
  constexpr TypeParam between = 1.5;
  expect_everywhere(res, large_leaves, between);
}

// Spoils the targets of rows of weight 0, which may hold what no other could.
template <typename T>
void leave_out_from(whole_tree<T>& call, std::size_t kept) {
  constexpr T most = std::numeric_limits<T>::max();
  std::vector<T> w = every_row<T>(1);
  std::vector<T> y = call.labels;
  for (std::size_t i = kept; i < w.size(); ++i) {
    w[i] = 0;
    y[i] = i % 2 == 0 ? -most : most;
  }
  call.weigh(w);
  call.codes_like(y);
}

TYPED_TEST(RandomForestRegressor, RowsOfWeight0AreLeftOut) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t kept = 200;
  const resources res;
  for (const bool bootstrap : {false, true}) {
    for (const int32_t criterion : every_regression) {
      SCOPED_TRACE(criterion);
      whole_tree<TypeParam> call(res, criterion);
      const auto [least, most] = std::ranges::minmax(call.labels);
      call.options.bootstrap = bootstrap;
      leave_out_from(call, kept);
      ASSERT_EQ(call.run(), "accepted");
      EXPECT_TRUE(std::ranges::all_of(regressed(res, call), [&](TypeParam v) {
        return v >= least && v <= most;
      }));
    }
  }
}

TYPED_TEST(RandomForestRegressor, ATreeTrainsOnTheRowsOfPositiveWeight) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t kept = 200;
  const resources res;
  whole_tree<TypeParam> call(res, CUML_ENSEMBLE_CRITERION_MSE);
  leave_out_from(call, kept);
  EXPECT_EQ(call.checked().size.rows, kept);
}

TYPED_TEST(RandomForestRegressor, ALeafIsTheWeightedMean) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const int32_t criterion : every_regression) {
    SCOPED_TRACE(criterion);
    whole_tree<TypeParam> call(res, criterion);
    call.options.min_samples_leaf = default_rows;
    const std::vector<TypeParam> w = dyadic_weights<TypeParam>(default_rows);
    call.weigh(w);
    const double sum =
        std::inner_product(w.begin(), w.end(), call.labels.begin(), 0.0);
    const double weight = std::accumulate(w.begin(), w.end(), 0.0);
    expect_everywhere(res, call, static_cast<TypeParam>(sum / weight));
  }
}

template <typename T>
class ForestRegress : public ::testing::Test {};
TYPED_TEST_SUITE(ForestRegress, value_types);

template <typename T>
std::vector<T> only_column(const resources& res, regression_call<T>& call) {
  answer column(res);
  EXPECT_EQ(outcome(cuml_ensemble_forest_predict(res.handle, call.model.regions,
                                                 &call.x, column.out(),
                                                 CUML_ENSEMBLE_OUTPUT_VALUE)),
            "accepted");
  EXPECT_EQ(column.shape(), (std::vector<int64_t>{default_rows, 1}));
  return column.values<T>();
}

TYPED_TEST(ForestRegress, ItIsThePredictionsOnlyColumnBitForBit) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  regression_call<TypeParam> call(res, many_targets);
  call.options.max_depth = 3;
  ASSERT_EQ(call.run(), "accepted");
  answer values(res);
  dirty_default_pool(call.handle());
  ASSERT_EQ(regress(res, call.model, call.x, values), "accepted");
  EXPECT_EQ(values.shape(), std::vector<int64_t>{default_rows});
  EXPECT_EQ(values.template values<TypeParam>(), only_column(res, call));
}

TYPED_TEST(ForestRegress, AForestOfClassesIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<TypeParam> classes(res, {});
  ASSERT_EQ(classes.run(), "accepted");
  answer into(res);
  EXPECT_EQ(regress(res, classes.model, classes.x, into),
            "model: expected a forest of 1 output, got 3");
}

TYPED_TEST(ForestRegress, AnXUnlikeTheForestsIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  regression_call<TypeParam> call(res, {});
  ASSERT_EQ(call.run(), "accepted");
  answer into(res);
  rr_view integers = call.x;
  integers.dtype = RR_DTYPE_INT32;
  const std::string own =
      sizeof(TypeParam) == sizeof(float) ? "float32" : "float64";
  EXPECT_EQ(regress(res, call.model, integers, into),
            "X: expected " + own + ", got int32");
  rr_view three_columns = call.x;
  three_columns.shape[1] = 3;
  EXPECT_EQ(regress(res, call.model, three_columns, into),
            "X: expected 4 columns, got 3");
}

TYPED_TEST(ForestRegress, AnXThatItCannotReadIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  using limits = std::numeric_limits<T>;
  const resources res;
  regression_call<T> call(res, {});
  ASSERT_EQ(call.run(), "accepted");
  answer into(res);
  rr_view no_rows = call.x;
  no_rows.shape[0] = 0;
  EXPECT_EQ(regress(res, call.model, no_rows, into),
            "X: expected at least 1 row, got 0");
  EXPECT_EQ(outcome(cuml_ensemble_forest_regress(res.handle, call.model.regions,
                                                 &call.x, nullptr)),
            "out is NULL");
  for (const T bad : {limits::quiet_NaN(), limits::infinity()}) {
    std::vector<T> x = call.features;
    x.at((3 * 4) + 2) = bad;
    auto spoiled = on_device(call.handle(), x);
    EXPECT_TRUE(
        regress(res, call.model, device_view(spoiled, {default_rows, 4}), into)
            .starts_with("X: row 3, column 2: expected a finite value, got "))
        << cuml_ensemble_last_error();
  }
}

}  // namespace
}  // namespace cumlrkt::test
