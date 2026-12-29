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
  for (auto row = shares.begin(); row != shares.end(); row += k) {
    codes.push_back(static_cast<int32_t>(std::max_element(row, row + k) - row));
  }
  return codes;
}

TYPED_TEST(ForestClassify, SharesAreThePredictionBitForBit) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  for (const int32_t k : {2, 3, 1000}) {
    fit_call<T> call(res, {.n = 1500, .k = k, .learnable = false});
    call.options.max_depth = 3;
    classified<T> forest(res, call);
    answer shares(res);
    dirty_default_pool(call.handle());
    ASSERT_EQ(forest.ask(CUML_ENSEMBLE_CLASSIFY_PROBA, nullptr, shares),
              "accepted");
    EXPECT_EQ(shares.shape(), (std::vector<int64_t>{1500, k}));
    const std::vector<T> got = shares.values<T>();
    EXPECT_EQ(got, forest.predicted()) << k;
    EXPECT_EQ(forest.template answered<int32_t>(CUML_ENSEMBLE_CLASSIFY_LABELS),
              first_maxima(got, k))
        << k;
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
  ASSERT_EQ(logs.size(), shares.size());
  for (std::size_t i = 0; i < logs.size(); ++i) {
    const T want = std::log(shares[i]);
    if (std::isinf(want)) {
      EXPECT_EQ(logs[i], want) << i;
    } else {
      EXPECT_NEAR(logs[i], want,
                  2 * std::numeric_limits<T>::epsilon() * std::abs(want))
          << i;
    }
  }
}

TYPED_TEST(ForestClassify, ATieGoesToTheFirstClass) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {.k = 4});
  call.features_like(std::vector<T>(256 * 4, 1));
  std::vector<int32_t> codes;
  for (int32_t i = 0; i < 256; ++i) {
    codes.push_back(1 + (i % 3 == 0 ? 0 : i % 3));
  }
  codes.back() = 2;
  codes.front() = 3;
  call.codes_like(codes);
  call.options.bootstrap = false;
  classified<T> forest(res, call);
  const std::vector<T> shares =
      forest.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA);
  const T most = *std::max_element(shares.begin(), shares.begin() + 4);
  ASSERT_GE(std::count(shares.begin(), shares.begin() + 4, most), 2);
  EXPECT_EQ(forest.template answered<int32_t>(CUML_ENSEMBLE_CLASSIFY_LABELS),
            std::vector<int32_t>(256, 2));
}

template <typename T, typename L>
void expect_labels(classified<T>& forest, const raft::handle_t& handle,
                   const std::vector<int32_t>& codes) {
  const std::vector<L> classes{static_cast<L>(-7), 0, 1 << 24};
  auto on_gpu = on_device(handle, classes);
  const rr_view view = device_view(on_gpu, {3});
  std::vector<L> wanted;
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

TYPED_TEST(ForestClassify, WhatItCannotAnswerIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  fit_call<T> call(res, {});
  classified<T> forest(res, call);
  answer into(res);
  const auto ask = [&](const rr_view& x, int32_t mode,
                       const rr_view* classes = nullptr) {
    return forest.ask(x, mode, classes, into.out());
  };
  EXPECT_EQ(ask(call.x, -1), "mode: expected 0 to 2, got -1");
  EXPECT_EQ(ask(call.x, 3), "mode: expected 0 to 2, got 3");
  EXPECT_EQ(forest.ask(call.x, 0, nullptr, nullptr), "out is NULL");
  rr_view no_rows = call.x;
  no_rows.shape[0] = 0;
  EXPECT_EQ(ask(no_rows, 0), "X: expected at least 1 row, got 0");

  auto two = on_device(call.handle(), std::vector<int64_t>{1, 2});
  const rr_view short_classes = device_view(two, {2});
  EXPECT_EQ(ask(call.x, 0, &short_classes),
            "classes: expected 3 elements, got 2");

  const std::vector<T> sound = call.features;
  for (const T bad :
       {std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
        -std::numeric_limits<T>::infinity()}) {
    std::vector<T> x = sound;
    x[(5 * 4) + 2] = bad;
    auto spoiled = on_device(call.handle(), x);
    const rr_view view = device_view(spoiled, {256, 4});
    for (const int32_t mode : {0, 1, 2}) {
      EXPECT_TRUE(
          ask(view, mode)
              .starts_with("X: row 5, column 2: expected a finite value, got "))
          << cuml_ensemble_last_error();
    }
  }
}

}  // namespace
}  // namespace cumlrkt::test
