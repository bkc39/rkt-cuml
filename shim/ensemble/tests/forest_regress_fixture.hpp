#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"

namespace cumlrkt::test {

inline constexpr std::array every_regression{
    CUML_ENSEMBLE_CRITERION_MSE, CUML_ENSEMBLE_CRITERION_POISSON,
    CUML_ENSEMBLE_CRITERION_GAMMA, CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN};

// 64 distinct targets, all in one tree.
template <typename T>
class whole_tree : public regression_call<T> {
 public:
  whole_tree(const resources& res, int32_t criterion)
      : regression_call<T>(res, {.k = 64}) {
    this->options.criterion = criterion;
    this->options.n_estimators = 1;
    this->options.bootstrap = false;
  }
};

inline std::string regress(const resources& res, const rr_deposit& model,
                           const rr_view& x, answer& into) {
  return outcome(
      cuml_ensemble_forest_regress(res.handle, model.regions, &x, into.out()));
}

// What a fitted forest predicts of its own rows.
template <typename T>
std::vector<T> regressed(const resources& res, const regression_call<T>& call) {
  answer into(res);
  EXPECT_EQ(regress(res, call.model, call.x, into), "accepted");
  return into.values<T>();
}

// The share of the targets' variance that the predictions explain.
template <typename T>
double r2(const std::vector<T>& y, const std::vector<T>& predicted) {
  const double unit = std::fabs(static_cast<double>(
      *std::ranges::max_element(y, {}, [](T v) { return std::fabs(v); })));
  const auto n = static_cast<double>(y.size());
  const double mean =
      std::accumulate(y.begin(), y.end(), 0.0, [&](double all, T v) {
        return all + (static_cast<double>(v) / unit / n);
      });
  double off = 0;
  double apart = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double v = static_cast<double>(y[i]) / unit;
    off += std::pow(v - (static_cast<double>(predicted[i]) / unit), 2);
    apart += std::pow(v - mean, 2);
  }
  return 1 - (off / apart);
}

}  // namespace cumlrkt::test
