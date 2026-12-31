#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_regress_fixture.hpp"

namespace cumlrkt::test {
namespace {

template <typename T>
class RandomForestCentre : public ::testing::Test {};
using value_types = ::testing::Types<float, double>;
TYPED_TEST_SUITE(RandomForestCentre, value_types);

constexpr int32_t mse = CUML_ENSEMBLE_CRITERION_MSE;

// So far from 0 that the targets of the fixtures are centred, and few enough
// digits that their sums are exact.
template <typename T>
constexpr T far = sizeof(T) == sizeof(float) ? T{0x1p12} : T{0x1p30};

constexpr fit_shape two_columns{.d = 2, .k = 64};
// So that no two splits tie.
constexpr fit_shape one_column{.d = 1, .k = 64};

template <typename T>
std::vector<T> moved(std::vector<T> y, T by) {
  for (T& v : y) {
    v += by;
  }
  return y;
}

template <typename T>
void expect_near(const std::vector<T>& got, const std::vector<T>& want,
                 double within) {
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], within) << i;
  }
}

// The least that is no less than half of the weight.
template <typename T>
struct weighed {
  std::vector<T> y;
  std::vector<T> weights;
};

template <typename T>
T lower_median(const weighed<T>& of) {
  const auto& [y, weights] = of;
  std::vector<std::size_t> order(y.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::sort(order, {}, [&](std::size_t i) { return y[i]; });
  const double half = std::accumulate(weights.begin(), weights.end(), 0.0) / 2;
  double sum = 0;
  return y[*std::ranges::find_if(order, [&](std::size_t i) {
    sum += weights[i];
    return sum >= half;
  })];
}

TYPED_TEST(RandomForestCentre, ItIsTheMiddleTargetByWeight) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const bool bootstrap : {false, true}) {
    regression_call<TypeParam> call(res, two_columns);
    call.options.bootstrap = bootstrap;
    for (const TypeParam by : {far<TypeParam>, -far<TypeParam>}) {
      const std::vector<TypeParam> w = call.labels;
      const std::vector<TypeParam> y = moved(call.labels, by);
      regression_call<TypeParam> shifted(res, two_columns);
      shifted.options.bootstrap = bootstrap;
      shifted.codes_like(y);
      EXPECT_EQ(
          shifted.checked().centre,
          std::optional(lower_median<TypeParam>({y, every_row<TypeParam>(1)})));
      shifted.weigh(w);
      EXPECT_EQ(shifted.checked().centre,
                std::optional(lower_median<TypeParam>({y, w})));
    }
  }
}

// Not a value between them, which might not be whole.
TYPED_TEST(RandomForestCentre, ItIsTheLowerOfTwoMiddleTargets) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  regression_call<TypeParam> call(res, {});
  std::vector<TypeParam> y = every_row(far<TypeParam>);
  for (std::size_t i = 0; i < y.size(); i += 2) {
    y[i] += 1;
  }
  call.codes_like(y);
  EXPECT_EQ(call.checked().centre, std::optional(far<TypeParam>));
}

// Of 1 and as many on either side of it, so that the spread is known.
struct spread {
  double share;
  double off;
};

template <typename T>
std::vector<T> about_1(const spread& s) {
  std::vector<T> y = every_row<T>(1);
  const auto apart = static_cast<std::size_t>(s.share * default_rows);
  for (std::size_t i = 0; i < apart; ++i) {
    y[i] = static_cast<T>(1 + (i % 2 == 0 ? s.off : -s.off));
  }
  return y;
}

// A variance of 65,536 roundings of the squared mean.
TYPED_TEST(RandomForestCentre, ItIsTakenBelowALeastSpread) {
  CUMLRKT_REQUIRE_GPU();
  constexpr bool narrow = sizeof(TypeParam) == sizeof(float);
  constexpr double share = narrow ? 1 : 0.5;
  constexpr double off = narrow ? 0x1p-4 : 0x1p-18;
  constexpr double a_little = 1 - 0x1p-10;
  const resources res;
  regression_call<TypeParam> call(res, {});
  call.codes_like(about_1<TypeParam>({share, off}));
  EXPECT_EQ(call.checked().centre, std::nullopt);
  call.codes_like(about_1<TypeParam>({share, off * a_little}));
  EXPECT_NE(call.checked().centre, std::nullopt);
}

// A share of 0s among 1s and as many on either side of them.
template <typename T>
std::vector<T> about_1_with_zeros(const spread& s) {
  constexpr std::size_t kinds = 3;
  std::vector<T> y = every_row<T>(0);
  for (auto i = static_cast<std::size_t>(s.share * default_rows); i < y.size();
       ++i) {
    y[i] = static_cast<T>(1 + (s.off * (static_cast<double>(i % kinds) - 1)));
  }
  return y;
}

// However far a few are, it is taken where most are within a sixteenth of it in
// float32.
TYPED_TEST(RandomForestCentre, NoFewFarTargetsHideHowCloseTheOthersAre) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double most_apart =
      0.6745 *
      (sizeof(TypeParam) == sizeof(float) ? 0x1p-4 : 0x1p-18 * M_SQRT1_2);
  constexpr double few = 0.05;
  constexpr double a_little = 0.01;
  const resources res;
  regression_call<TypeParam> call(res, {});
  const auto centre = [&](double share, double off) {
    call.codes_like(about_1_with_zeros<TypeParam>({share, off}));
    return call.checked().centre;
  };
  EXPECT_EQ(centre(few, most_apart * (1 + a_little)), std::nullopt);
  EXPECT_NE(centre(few, most_apart * (1 - a_little)), std::nullopt);
  EXPECT_NE(centre(0.3, most_apart / 4), std::nullopt);
  EXPECT_NE(centre(0.45, most_apart / 4), std::nullopt);
  EXPECT_EQ(centre(0.55, most_apart / 4), std::nullopt);
}

// Most of these are equal, and nothing says that the others are close.
TYPED_TEST(RandomForestCentre, ItIsNotTakenOfTwoDistantValues) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double few = 0.05;
  const resources res;
  regression_call<TypeParam> call(res, {});
  call.codes_like(about_1_with_zeros<TypeParam>({few, 0}));
  EXPECT_EQ(call.checked().centre, std::nullopt);
}

template <typename T>
std::vector<T> rounded(std::vector<T> y) {
  std::ranges::transform(y, y.begin(), [](T v) { return std::round(v); });
  return y;
}

template <typename T>
void expect_one_forest(regression_call<T>& call) {
  const std::string once = call.bytes();
  for (const int32_t streams : {1, 2, 4}) {
    call.options.n_streams = streams;
    EXPECT_EQ(call.bytes(), once) << streams;
  }
}

// Which their mean is not.
TYPED_TEST(RandomForestCentre, WholeTargetsStayWhole) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr fit_shape noise{.k = 64, .learnable = false};
  const resources res;
  regression_call<T> call(res, noise);
  call.options.n_estimators = 1;
  const std::vector<T> y = moved(rounded(call.labels), far<T>);
  const T centre = lower_median<T>({y, every_row<T>(1)});
  call.codes_like(y);
  ASSERT_EQ(call.checked().centre, std::optional(centre));
  expect_one_forest(call);
  const std::vector<T> got = regressed(res, call);
  call.codes_like(moved(y, -centre));
  ASSERT_EQ(call.checked().centre, std::nullopt);
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(got, moved(regressed(res, call), centre));
}

TYPED_TEST(RandomForestCentre, EveryLeafIsInTheTargetsUnits) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  for (const bool bootstrap : {false, true}) {
    regression_call<T> call(res, one_column);
    call.options.bootstrap = bootstrap;
    ASSERT_EQ(call.run(), "accepted");
    const std::vector<T> plain = regressed(res, call);
    call.codes_like(moved(call.labels, far<T>));
    ASSERT_TRUE(call.checked().centre.has_value());
    ASSERT_EQ(call.run(), "accepted");
    const double rounding = far<T> * std::numeric_limits<T>::epsilon();
    expect_near(regressed(res, call), moved(plain, far<T>), 4 * rounding);
  }
}

template <typename T>
std::vector<T> of_each_tree(const resources& res,
                            const regression_call<T>& call) {
  answer into(res);
  EXPECT_EQ(outcome(cuml_ensemble_forest_predict(
                res.handle, call.model.regions, &call.x, into.out(),
                CUML_ENSEMBLE_OUTPUT_PER_TREE)),
            "accepted");
  return into.values<T>();
}

TYPED_TEST(RandomForestCentre, SoAreTheBytesAndEachTree) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  regression_call<T> call(res, one_column);
  call.codes_like(moved(call.labels, far<T>));
  const host_bytes stored(call.bytes());
  regression_call<T> loaded(res, one_column);
  loaded.reset();
  ASSERT_EQ(outcome(cuml_ensemble_forest_load(
                res.handle, stored.ticket(), &loaded.model, &loaded.dtype,
                &loaded.task, &loaded.n_trees, &loaded.n_features,
                &loaded.n_outputs, &loaded.leaf_size, &loaded.opaque_bytes)),
            "accepted");
  const auto [least, most] = std::ranges::minmax(call.labels);
  const std::vector<T> values = of_each_tree(res, loaded);
  EXPECT_EQ(values.size(), default_rows * call.n_trees);
  EXPECT_TRUE(std::ranges::all_of(
      values, [&](T v) { return v >= least && v <= most; }));
}

TYPED_TEST(RandomForestCentre, StreamsBatchesAndLayoutGiveOneForest) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr fit_shape noise{.k = 64, .learnable = false};
  const resources res;
  const auto forest = [&](const auto& change) {
    regression_call<T> call(res, noise);
    call.codes_like(moved(call.labels, far<T>));
    change(call);
    EXPECT_TRUE(call.checked().centre.has_value());
    return call.bytes();
  };
  const std::string once = forest([](auto&) {});
  EXPECT_EQ(forest([](auto& call) {
              call.features_like(std::vector<T>(call.features), true);
            }),
            once);
  for (const int32_t streams : {1, 4}) {
    for (const int32_t batch : {1, 7}) {
      EXPECT_EQ(forest([&](auto& call) {
                  call.options.n_streams = streams;
                  call.options.max_batch_size = batch;
                }),
                once)
          << streams << ", " << batch;
    }
  }
}

// nvForest adds up every eighth tree, then the eight sums in pairs, and
// divides: each step rounds by half an epsilon at the most, and a tree's own
// value by nothing.
template <typename T>
double rounding_of_a_sum(int32_t trees) {
  constexpr int32_t groups = 8;
  constexpr int32_t pairs = 3;
  const int32_t steps =
      trees == 1 ? 0 : ((trees + groups - 1) / groups) + pairs;
  return steps * std::numeric_limits<T>::epsilon() / 2;
}

template <typename T>
void expect_the_constant(const resources& res, int32_t trees, T y) {
  constexpr fit_shape three_columns{.d = 3};
  SCOPED_TRACE(::testing::Message() << y << ", " << trees);
  regression_call<T> call(res, three_columns);
  call.options.n_estimators = trees;
  call.codes_like(every_row<T>(y));
  EXPECT_EQ(call.checked().centre, std::optional(y));
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.importance_values(), std::vector<T>(three_columns.d, 0));
  EXPECT_EQ(of_each_tree(res, call), std::vector<T>(default_rows * trees, y));
  expect_near(regressed(res, call), every_row<T>(y),
              rounding_of_a_sum<T>(trees) * std::fabs(y));
}

TYPED_TEST(RandomForestCentre, EveryTreeSaysAConstant) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const double y : {293.15, 0.1, -1.77e9}) {
    for (const int32_t trees : {1, 100, 1000}) {
      expect_the_constant(res, trees, static_cast<TypeParam>(y));
    }
  }
}

// Impurity is a variance, which no shift changes.
TYPED_TEST(RandomForestCentre, MinImpurityDecreaseMeansTheSame) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr double some_decrease = 8;
  const resources res;
  regression_call<T> call(res, one_column);
  ASSERT_EQ(call.run(), "accepted");
  const int64_t whole = call.opaque_bytes;
  call.options.min_impurity_decrease = some_decrease;
  ASSERT_EQ(call.run(), "accepted");
  const int64_t pruned = call.opaque_bytes;
  EXPECT_LT(pruned, whole);
  call.codes_like(moved(call.labels, far<T>));
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.opaque_bytes, pruned);
}

// Whose own deviation from the centre may overflow.
template <typename T>
void expect_the_others_alone(const resources& res, bool bootstrap) {
  constexpr T most = std::numeric_limits<T>::max();
  constexpr std::size_t kept = 200;
  regression_call<T> call(res, one_column);
  call.options.bootstrap = bootstrap;
  std::vector<T> y = moved(call.labels, far<T>);
  std::vector<T> w = every_row<T>(1);
  const auto [least, largest] = std::ranges::minmax(y);
  for (std::size_t i = kept; i < y.size(); ++i) {
    y[i] = i % 2 == 0 ? most : -most;
    w[i] = 0;
  }
  call.codes_like(y);
  call.weigh(w);
  EXPECT_TRUE(call.checked().centre.has_value());
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_TRUE(std::ranges::all_of(
      regressed(res, call), [&](T v) { return v >= least && v <= largest; }));
}

TYPED_TEST(RandomForestCentre, RowsOfWeight0AreLeftOut) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const bool bootstrap : {false, true}) {
    expect_the_others_alone<TypeParam>(res, bootstrap);
  }
}

// Their squares overflow, and those of their deviations do not.
TYPED_TEST(RandomForestCentre, LargeTargetsNeedOnlySmallDeviations) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr double nearly_all = 0.94;
  const resources res;
  whole_tree<T> call(res, mse);
  const T unit = std::sqrt(std::numeric_limits<T>::max()) / 0x1p16;
  std::vector<T> y = moved(call.labels, far<T>);
  for (T& v : y) {
    v *= unit;
  }
  call.codes_like(y);
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_GE(r2(call.labels, regressed(res, call)), nearly_all);
}

}  // namespace
}  // namespace cumlrkt::test
