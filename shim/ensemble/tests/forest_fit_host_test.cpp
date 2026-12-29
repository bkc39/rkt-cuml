#include "forest_fit_host.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_trial.hpp"
#include "raftrkt/core.h"

namespace cumlrkt::test {
namespace {

constexpr int32_t most_trees = std::numeric_limits<int32_t>::max();

TEST(ForestFitHost, ATreeIsAtLeastItsRecordsANodeAndItsValues) {
  constexpr int64_t trees = 1000;
  constexpr int64_t classes = 50;
  const int64_t narrow = ensemble::least_host_bytes<float, int32_t>({1, 0});
  const int64_t wide = ensemble::least_host_bytes<double, int32_t>({1, 0});
  // A pointer, a node of three int64 and two values, and two vectors.
  EXPECT_GT(narrow, 16 + 32 + 48);
  EXPECT_GT(wide, narrow);
  EXPECT_EQ((ensemble::least_host_bytes<float, int32_t>({trees, classes})),
            trees * (narrow + (4 * classes)));
  EXPECT_EQ((ensemble::least_host_bytes<double, int32_t>({trees, classes})),
            trees * (wide + (8 * classes)));
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  EXPECT_EQ((ensemble::least_host_bytes<float, int32_t>({most_trees, most})),
            most);
}

TEST(ForestFitHost, WhatTheHostCannotHoldIsRefused) {
  constexpr ensemble::host_forest large{.trees = 1'000'000, .outputs = 1000};
  const int64_t bytes = ensemble::least_host_bytes<float, int32_t>(large);
  const auto within = [&](int64_t available) -> std::string {
    try {
      ensemble::require_host_room<float, int32_t>(large, available);
      return "accepted";
    } catch (const ensemble::no_room& e) {
      return e.what();
    }
  };
  EXPECT_EQ(within(bytes), "accepted");
  EXPECT_EQ(within(bytes - 1),
            "needs at least 4.5 GiB of host memory for 1000000 trees; lower "
            "#:n-estimators");
  EXPECT_GT(ensemble::host_memory(), int64_t{1} << 30);
}

// X is not finite, so that this fit is refused without its forest even where
// the check is lost or the host is large enough.
TEST(ForestFitHost, MoreTreesThanTheHostHoldsAreRefusedBeforeTheData) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int32_t many_classes = 1000;
  const resources res;
  fit_call<float> call(res, {});
  call.features_like(std::vector<float>(
      call.features.size(), std::numeric_limits<float>::quiet_NaN()));
  call.n_classes = many_classes;
  call.options.n_estimators = most_trees;
  const std::string refusal = call.run();
  EXPECT_EQ(call.kind, RR_ERROR_OOM);
  EXPECT_NE(refusal.find("of host memory for 2147483647 trees; lower "
                         "#:n-estimators"),
            std::string::npos)
      << refusal;
}

}  // namespace
}  // namespace cumlrkt::test
