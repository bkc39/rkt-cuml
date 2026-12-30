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

TYPED_TEST(RandomForestCentre, ItIsTheWeightedMean) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const bool bootstrap : {false, true}) {
    regression_call<TypeParam> call(res, two_columns);
    call.options.bootstrap = bootstrap;
    const std::vector<TypeParam> w = call.labels;
    const double sum = std::accumulate(w.begin(), w.end(), 0.0);
    const double squares =
        std::inner_product(w.begin(), w.end(), w.begin(), 0.0);
    call.codes_like(moved(call.labels, far<TypeParam>));
    call.weigh(w);
    const double mean = far<TypeParam> + (squares / sum);
    EXPECT_NEAR(call.checked().centre.value_or(0), mean,
                mean * std::numeric_limits<TypeParam>::epsilon());
  }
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
  EXPECT_EQ(call.checked().centre, std::optional(TypeParam{1}));
  call.codes_like(every_row<TypeParam>(far<TypeParam>));
  EXPECT_EQ(call.checked().centre, std::nullopt);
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
  answer each_tree(res);
  ASSERT_EQ(outcome(cuml_ensemble_forest_predict(
                res.handle, loaded.model.regions, &loaded.x, each_tree.out(),
                CUML_ENSEMBLE_OUTPUT_PER_TREE)),
            "accepted");
  const auto [least, most] = std::ranges::minmax(call.labels);
  const std::vector<T> values = each_tree.values<T>();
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
