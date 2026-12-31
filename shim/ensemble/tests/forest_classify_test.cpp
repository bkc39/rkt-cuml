#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_subject.hpp"

namespace cumlrkt::test {
namespace {

template <typename T>
class ForestClassify : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestClassify, floats);

template <typename T>
void expect_shares(int32_t k) {
  const resources res;
  fit_call<T> call(res, {.k = k, .learnable = false});
  call.options.max_depth = 3;
  classified<T> forest(res, call);
  answer shares(res);
  dirty_default_pool(call.handle());
  ASSERT_EQ(forest.ask(CUML_ENSEMBLE_CLASSIFY_PROBA, nullptr, shares),
            "accepted");
  EXPECT_EQ(shares.shape(), (std::vector<int64_t>{default_rows, k}));
  const std::vector<T> got = shares.values<T>();
  EXPECT_EQ(got, forest.predicted());
  EXPECT_EQ(forest.template answered<int32_t>(CUML_ENSEMBLE_CLASSIFY_LABELS),
            first_maxima(got, k));
}

TYPED_TEST(ForestClassify, SharesAreThePredictionBitForBit) {
  CUMLRKT_REQUIRE_GPU();
  for (const int32_t k : {2, 3, 1000}) {
    SCOPED_TRACE(k);
    expect_shares<TypeParam>(k);
  }
}

TYPED_TEST(ForestClassify, LogarithmsAreThoseOfTheShares) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {.learnable = false});
  call.options.max_depth = 2;
  classified<T> forest(res, call);
  const std::vector<T> shares =
      forest.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA);
  const std::vector<T> logs =
      forest.template answered<T>(CUML_ENSEMBLE_CLASSIFY_LOG_PROBA);
  constexpr T units = 2 * std::numeric_limits<T>::epsilon();
  EXPECT_TRUE(std::ranges::equal(logs, shares, [](T got, T share) {
    const T want = std::log(share);
    return got == want || std::abs(got - want) <= units * std::abs(want);
  }));
}

TYPED_TEST(ForestClassify, ATieGoesToTheFirstClass) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {.k = 4});
  call.features_like(std::vector<T>(call.features.size(), 1));
  std::vector<int32_t> codes(default_rows, 2);
  std::fill_n(codes.begin(), default_rows / 2, 3);
  call.codes_like(codes);
  call.options.bootstrap = false;
  classified<T> forest(res, call);
  const std::vector<T> shares =
      forest.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA);
  ASSERT_EQ(shares.at(2), shares.at(3));
  EXPECT_EQ(forest.template answered<int32_t>(CUML_ENSEMBLE_CLASSIFY_LABELS),
            std::vector<int32_t>(default_rows, 2));
}

template <typename T, typename L>
void expect_labels(classified<T>& forest, const raft::handle_t& handle,
                   const std::vector<int32_t>& codes) {
  const std::vector<L> classes{static_cast<L>(-7), 0, 1 << 24};
  auto on_gpu = on_device(handle, classes);
  const rr_view view = device_view(on_gpu, {3});
  std::vector<L> wanted;
  wanted.reserve(codes.size());
  for (const int32_t c : codes) {
    wanted.push_back(classes.at(static_cast<std::size_t>(c)));
  }
  EXPECT_EQ(forest.template answered<L>(CUML_ENSEMBLE_CLASSIFY_LABELS, &view),
            wanted);
}

TYPED_TEST(ForestClassify, LabelsHaveTheClassesOwnDtype) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {});
  classified<T> forest(res, call);
  const std::vector<int32_t> codes =
      forest.template answered<int32_t>(CUML_ENSEMBLE_CLASSIFY_LABELS);
  expect_labels<T, int32_t>(forest, call.handle(), codes);
  expect_labels<T, int64_t>(forest, call.handle(), codes);
  expect_labels<T, float>(forest, call.handle(), codes);
  expect_labels<T, double>(forest, call.handle(), codes);
}

TYPED_TEST(ForestClassify, AModeOrShapeThatItDoesNotKnowIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {});
  classified<T> forest(res, call);
  answer into(res);
  EXPECT_EQ(forest.ask(-1, nullptr, into), "mode: expected 0 to 2, got -1");
  EXPECT_EQ(forest.ask(3, nullptr, into), "mode: expected 0 to 2, got 3");
  EXPECT_EQ(forest.ask(call.x, 0, nullptr, nullptr), "out is NULL");
  rr_view no_rows = call.x;
  no_rows.shape[0] = 0;
  EXPECT_EQ(forest.ask(no_rows, 0, nullptr, into.out()),
            "X: expected at least 1 row, got 0");
  auto two = on_device(call.handle(), std::vector<int64_t>{1, 2});
  const rr_view short_classes = device_view(two, {2});
  EXPECT_EQ(forest.ask(0, &short_classes, into),
            "classes: expected 3 elements, got 2");
}

template <typename T>
void expect_refused(T bad) {
  const resources res;
  fit_call<T> call(res, {});
  classified<T> forest(res, call);
  answer into(res);
  std::vector<T> x = call.features;
  x.at((3 * 4) + 2) = bad;
  auto spoiled = on_device(call.handle(), x);
  const rr_view view = device_view(spoiled, {default_rows, 4});
  for (const int32_t mode : {0, 1, 2}) {
    EXPECT_TRUE(
        forest.ask(view, mode, nullptr, into.out())
            .starts_with("X: row 3, column 2: expected a finite value, got "))
        << cuml_ensemble_last_error();
  }
}

TYPED_TEST(ForestClassify, ANumberThatIsNotFiniteIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using limits = std::numeric_limits<TypeParam>;
  expect_refused(limits::quiet_NaN());
  expect_refused(limits::infinity());
  expect_refused(-limits::infinity());
}

}  // namespace
}  // namespace cumlrkt::test
