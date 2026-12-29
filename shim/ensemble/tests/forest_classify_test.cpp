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
#include "forest_fit_fixture.hpp"
#include "forest_subject.hpp"

namespace cumlrkt::test {
namespace {

template <typename T>
class ForestClassify : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestClassify, floats);

class answer {
 public:
  explicit answer(const resources& res) {
    out_.handle = res.handle;
    out_.state = RR_DEPOSIT_OPEN;
  }
  ~answer() {
    if (out_.state == RR_DEPOSIT_FILLED) {
      out_.release(out_.owner);
    }
  }
  answer(const answer&) = delete;
  answer& operator=(const answer&) = delete;
  answer(answer&&) = delete;
  answer& operator=(answer&&) = delete;

  rr_deposit* out() {
    return &out_;
  }
  [[nodiscard]] std::vector<int64_t> shape() const {
    const rr_view& region = out_.regions[0];
    return {region.shape, region.shape + region.rank};
  }
  template <typename V>
  [[nodiscard]] std::vector<V> values() const {
    const rr_view& region = out_.regions[0];
    EXPECT_EQ(region.dtype, raftrkt::dtype_code<V>);
    int64_t count = 1;
    for (const int64_t extent : shape()) {
      count *= extent;
    }
    std::vector<V> host(static_cast<std::size_t>(count));
    EXPECT_EQ(cudaMemcpy(host.data(), region.data, host.size() * sizeof(V),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

 private:
  rr_deposit out_{};
};

// A fitted forest and what it says of rows.
template <typename T>
class classified {
 public:
  classified(const resources& res, fit_call<T>& call) : res_(res), call_(call) {
    EXPECT_EQ(call.run(), "accepted");
  }

  std::string ask(int32_t mode, const rr_view* classes, answer& into) {
    return ask(call_.x, mode, classes, into.out());
  }
  std::string ask(const rr_view& x, int32_t mode, const rr_view* classes,
                  rr_deposit* into) {
    return outcome(cuml_ensemble_forest_classify(
        res_.handle, call_.model.regions, &x, classes, mode, into));
  }
  template <typename V>
  std::vector<V> answered(int32_t mode, const rr_view* classes = nullptr) {
    answer into(res_);
    EXPECT_EQ(ask(mode, classes, into), "accepted");
    return into.values<V>();
  }
  std::vector<T> predicted() {
    answer into(res_);
    EXPECT_EQ(outcome(cuml_ensemble_forest_predict(
                  res_.handle, call_.model.regions, &call_.x, into.out(),
                  CUML_ENSEMBLE_OUTPUT_VALUE)),
              "accepted");
    return into.values<T>();
  }

 private:
  const resources& res_;
  fit_call<T>& call_;
};

template <typename T>
std::vector<int32_t> first_maxima(const std::vector<T>& shares, int32_t k) {
  std::vector<int32_t> codes;
  codes.reserve(shares.size() / static_cast<std::size_t>(k));
  for (auto row = shares.begin(); row != shares.end(); row += k) {
    codes.push_back(static_cast<int32_t>(std::max_element(row, row + k) - row));
  }
  return codes;
}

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
