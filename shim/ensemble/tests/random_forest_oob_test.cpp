#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <nvforest/infer_kind.hpp>
#include <raft/core/resource/device_id.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_features.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_limits.hpp"
#include "forest_model.hpp"
#include "forest_oob.hpp"
#include "forest_oob_fixture.hpp"
#include "forest_refusal_fixture.hpp"
#include "forest_regress_fixture.hpp"

namespace cumlrkt::test {
namespace {

// X's type and that of the targets.
template <typename T, typename L>
struct task {
  using value = T;
  using target = L;
  using call = fit_call<T, L>;
};

template <typename Task>
class RandomForestOob : public ::testing::Test {};
using tasks = ::testing::Types<task<float, int32_t>, task<double, int32_t>,
                               task<float, float>, task<double, double>>;
TYPED_TEST_SUITE(RandomForestOob, tasks);

constexpr fit_shape noisy{.n = 60, .k = 3, .learnable = false};
constexpr int32_t few_trees = 5;

std::vector<bag_shape> every_bag() {
  std::vector<bag_shape> all;
  for (const int32_t trees : {3, 25}) {
    for (const double share : {1.0, 0.4}) {
      for (const bool weighted : {false, true}) {
        for (const bool by_columns : {false, true}) {
          all.push_back({trees, share, weighted, by_columns});
        }
      }
    }
  }
  return all;
}

// The score of the rows that some tree left out.
template <typename T, typename L>
double expected_score(const fit_call<T, L>& call,
                      const std::vector<double>& answers) {
  const std::size_t k = answers.size() / call.labels.size();
  std::vector<double> kept;
  std::vector<double> targets;
  for (std::size_t i = 0; i < call.labels.size(); ++i) {
    if (!std::isnan(answers[i * k])) {
      kept.insert(kept.end(), &answers[i * k], &answers[i * k] + k);
      targets.push_back(static_cast<double>(call.labels[i]));
    }
  }
  if constexpr (std::is_same_v<T, L>) {
    return r2(targets, kept);
  } else {
    const std::vector<int32_t> best =
        first_maxima(kept, static_cast<int32_t>(k));
    const auto right =
        std::ranges::count_if(best, [&, i = std::size_t{0}](int32_t c) mutable {
          return static_cast<double>(c) == targets[i++];
        });
    return static_cast<double>(right) / static_cast<double>(best.size());
  }
}

template <typename Call>
void expect_pythons_answers(const resources& res, Call& call) {
  ASSERT_EQ(call.run(), "accepted");
  const std::vector<double> answers = call.oob_answers();
  EXPECT_TRUE(same_answers(answers, expected_answers(res, call)));
  if constexpr (Call::regresses) {
    EXPECT_NEAR(call.oob_value, expected_score(call, answers), 1e-12);
  } else {
    EXPECT_EQ(call.oob_value, expected_score(call, answers));
  }
}

TYPED_TEST(RandomForestOob, AnAnswerIsTheMeanOfTheTreesThatDidNotDrawTheRow) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  int64_t without = 0;
  for (const bag_shape& s : every_bag()) {
    SCOPED_TRACE(::testing::Message()
                 << s.trees << " trees of " << s.max_samples
                 << (s.weighted ? ", weighted" : "")
                 << (s.by_columns ? ", by columns" : ""));
    typename TypeParam::call call(res, noisy);
    bag(call, s);
    expect_pythons_answers(res, call);
    without += std::ranges::count_if(call.oob_answers(),
                                     [](double v) { return std::isnan(v); });
  }
  EXPECT_GT(without, 0);
}

TYPED_TEST(RandomForestOob, ItsShapeIsThePredictions) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call call(res, noisy);
  bag(call, {.trees = few_trees});
  ASSERT_EQ(call.run(), "accepted");
  const rr_view& region = call.oob.regions[0];
  EXPECT_EQ(region.rank, (std::is_same_v<TypeParam, task<float, int32_t>> ||
                          std::is_same_v<TypeParam, task<double, int32_t>>)
                             ? 2
                             : 1);
  EXPECT_EQ(region.shape[0], noisy.n);
  EXPECT_EQ(static_cast<int64_t>(call.oob_answers().size()),
            noisy.n * call.n_outputs);
}

TYPED_TEST(RandomForestOob, ItLeavesTheForestAsItIs) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call without(res, noisy);
  bag(without, {.trees = few_trees});
  without.options.oob_score = false;
  constexpr double untouched = -7;
  without.oob_value = untouched;
  const std::string bytes = without.bytes();
  EXPECT_EQ(without.oob.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(without.oob_value, untouched);
  typename TypeParam::call with(res, noisy);
  bag(with, {.trees = few_trees});
  EXPECT_EQ(with.bytes(), bytes);
  EXPECT_EQ(with.importance_values(), without.importance_values());
  EXPECT_NE(with.oob_value, 0);
}

TYPED_TEST(RandomForestOob, ARowOfWeight0HasAnAnswer) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call call(res, noisy);
  bag(call, {.trees = 1, .max_samples = 1, .weighted = true});
  ASSERT_EQ(call.run(), "accepted");
  const std::vector<double> answers = call.oob_answers();
  for (int64_t i = 0; i < noisy.n; i += zero_weight_every) {
    EXPECT_FALSE(
        std::isnan(answers[static_cast<std::size_t>(i * call.n_outputs)]))
        << i;
  }
}

// Of one fit's marks, read in batches of rows of any size.
TYPED_TEST(RandomForestOob, BatchesOfRowsChangeNothing) {
  CUMLRKT_REQUIRE_GPU();
  using T = typename TypeParam::value;
  using L = typename TypeParam::target;
  const resources res;
  for (const bool by_columns : {false, true}) {
    typename TypeParam::call call(res, noisy);
    bag(call, {.trees = few_trees, .max_samples = 1, .by_columns = by_columns});
    auto grown = ensemble::grow(call.handle(), call.checked());
    ensemble::forest f(call.handle(), std::move(grown.model));
    const auto x = ensemble::features_of<T>(&call.x);
    const int64_t row = std::max(f.shape().per_tree_outputs(), noisy.d);
    const auto in_batches_of = [&](int64_t values) {
      buffer<bool> drawn(grown.drawn, stream_of(call.handle()));
      auto found = ensemble::out_of_bag<T, L>(
          call.handle(), f, x, static_cast<const L*>(call.codes.data),
          std::move(drawn), values);
      return std::pair{on_host(call.handle(), found.answers), found.score};
    };
    const auto [all, score] = in_batches_of(ensemble::values_at_once);
    for (const int64_t values : {int64_t{1}, 7 * row, 59 * row}) {
      const auto [answers, own] = in_batches_of(values);
      EXPECT_TRUE(same_answers(answers, all)) << values;
      EXPECT_EQ(own, score) << values;
    }
  }
}

constexpr auto no_row_left_out =
    "oob-score: every tree drew every row; raise #:n-estimators or lower "
    "#:max-samples";

TYPED_TEST(RandomForestOob, OneRowIsRefusedAndTheNextFitWorks) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call one_row(res, {.n = 1, .k = 1});
  one_row.n_classes = 2;
  bag(one_row, {.trees = few_trees});
  expect_a_logic_error(one_row, no_row_left_out);
  one_row.options.oob_score = false;
  EXPECT_EQ(one_row.run(), "accepted");
}

// A tree draws both of two rows half the time.
TYPED_TEST(RandomForestOob, OnlySamplesOfEveryRowAreRefused) {
  CUMLRKT_REQUIRE_GPU();
  constexpr uint64_t seeds = 12;
  const resources res;
  uint64_t refused = 0;
  for (uint64_t seed = 0; seed < seeds; ++seed) {
    SCOPED_TRACE(seed);
    typename TypeParam::call call(res, {.n = 2, .k = 2});
    bag(call, {.trees = 1});
    call.options.seed = seed;
    if (std::ranges::all_of(bags_of(call), std::identity{})) {
      expect_a_logic_error(call, no_row_left_out);
      ++refused;
    } else {
      EXPECT_EQ(call.run(), "accepted");
    }
  }
  EXPECT_GT(refused, 0);
  EXPECT_LT(refused, seeds);
}

// The trees grow at once and the marks are each tree's own.
TYPED_TEST(RandomForestOob, TwoStreamsAnswerAsOne) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const auto run_in = [&](typename TypeParam::call& call, int32_t streams) {
    constexpr int32_t trees = 25;
    bag(call, {.trees = trees, .weighted = true, .streams = streams});
    expect_pythons_answers(res, call);
  };
  typename TypeParam::call one(res, noisy);
  run_in(one, 1);
  typename TypeParam::call two(res, noisy);
  run_in(two, 2);
  EXPECT_TRUE(same_answers(two.oob_answers(), one.oob_answers()));
  EXPECT_EQ(two.oob_value, one.oob_value);
}

TYPED_TEST(RandomForestOob, DrawsAreMarkedOnlyForIt) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call call(res, noisy);
  bag(call, {.trees = few_trees});
  call.options.oob_score = false;
  EXPECT_EQ(call.checked().size.marked_trees, 0);
  EXPECT_TRUE(ensemble::grow(call.handle(), call.checked()).drawn.is_empty());
  call.options.oob_score = true;
  EXPECT_EQ(call.checked().size.marked_trees, few_trees);
}

TYPED_TEST(RandomForestOob, ItNeedsABootstrap) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  typename TypeParam::call call(res, noisy);
  bag(call, {.trees = few_trees});
  call.options.bootstrap = false;
  expect_a_logic_error(call, "oob-score: given without bootstrap");
  call.options.bootstrap = true;
  EXPECT_EQ(call.run(), "accepted");
}

template <typename T>
class RandomForestOobRegression : public ::testing::Test {};
using value_types = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RandomForestOobRegression, value_types);

// float32 fits these targets less their median.
TYPED_TEST(RandomForestOobRegression, CentredTargetsAnswerInTheirOwnUnits) {
  CUMLRKT_REQUIRE_GPU();
  constexpr TypeParam far =
      sizeof(TypeParam) == sizeof(float) ? 4096 : 1U << 30U;
  const resources res;
  regression_call<TypeParam> call(res, {});
  std::vector<TypeParam> y = call.labels;
  std::ranges::transform(y, y.begin(), [&](TypeParam v) { return v + far; });
  call.codes_like(y);
  constexpr int32_t trees = 25;
  bag(call, {.trees = trees, .max_samples = 1});
  ASSERT_TRUE(call.checked().centre.has_value());
  expect_pythons_answers(res, call);
  EXPECT_GT(call.oob_value, 0.9);
  EXPECT_TRUE(std::ranges::all_of(call.oob_answers(), [&](double v) {
    return std::isnan(v) || (v >= far && v <= far + 4);
  }));
}

TYPED_TEST(RandomForestOobRegression, EqualTargetsAreExplained) {
  CUMLRKT_REQUIRE_GPU();
  constexpr TypeParam the_target = 7.5;
  const resources res;
  regression_call<TypeParam> call(res, {});
  call.codes_like(every_row<TypeParam>(the_target));
  bag(call, {.trees = few_trees});
  for (const int32_t criterion : every_regression) {
    call.options.criterion = criterion;
    ASSERT_EQ(call.run(), "accepted");
    EXPECT_EQ(call.oob_value, 1);
  }
}

// It takes no part in the bags, and the answers stay the undrawn trees'.
TYPED_TEST(RandomForestOobRegression, EachCriterionHasItsOwn) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_targets{.k = 64, .learnable = false};
  const resources res;
  for (const int32_t criterion : every_regression) {
    SCOPED_TRACE(criterion);
    regression_call<TypeParam> call(res, many_targets);
    bag(call, {.trees = few_trees, .max_samples = 1});
    call.options.criterion = criterion;
    expect_pythons_answers(res, call);
  }
}

// A row's outputs are too many for nvForest, so they come from the leaves.
TEST(RandomForestOobWide, MoreClassesThanItsSharedMemoryHolds) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_classes{.n = 1024, .d = 2, .k = 700};
  constexpr int32_t trees = 20;
  constexpr int32_t few_bins = 8;
  const resources res;
  fit_call<double> call(res, many_classes);
  bag(call, {.trees = trees});
  call.options.max_batch_size = 4;
  call.options.n_bins = few_bins;
  ASSERT_FALSE(ensemble::fits_shared_memory(
      nvforest::infer_kind::per_tree,
      {.columns = many_classes.d, .outputs = int64_t{many_classes.k} * trees},
      ensemble::shared_values<double>(
          raft::resource::get_device_id(call.handle()))));
  expect_pythons_answers(res, call);
}

}  // namespace
}  // namespace cumlrkt::test
