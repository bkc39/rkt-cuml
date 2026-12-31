#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"

namespace cumlrkt::test {

struct bag_shape {
  int32_t trees;
  double max_samples = 1;
  bool weighted = false;
  bool by_columns = false;
  // NVIDIA's memcheck sometimes crashes where two threads grow trees, so only
  // the tests of TwoStreams, which scripts/gpu-suite.sh keeps from it, have 2.
  int32_t streams = 1;
};

constexpr int64_t zero_weight_every = 7;

// Weights of 1/8 to 13/8, and 0 for every seventh row.
template <typename T>
std::vector<T> weights_with_zeros(int64_t n) {
  std::vector<T> w = dyadic_weights<T>(n);
  for (std::size_t i = 0; i < w.size(); i += zero_weight_every) {
    w[i] = 0;
  }
  return w;
}

template <typename T, typename L>
void bag(fit_call<T, L>& call, const bag_shape& s) {
  call.options.oob_score = true;
  call.options.n_estimators = s.trees;
  call.options.max_samples = s.max_samples;
  call.options.n_streams = s.streams;
  if (s.weighted) {
    call.weigh(weights_with_zeros<T>(call.shape.n));
  }
  if (s.by_columns) {
    call.features_like(std::vector<T>(call.features), true);
  }
}

// Which rows each tree drew, from a fit of its own.
template <typename T, typename L>
std::vector<bool> bags_of(const fit_call<T, L>& call) {
  const auto grown = ensemble::grow(call.handle(), call.checked());
  const std::vector<uint8_t> marks = [&] {
    call.handle().sync_stream();
    std::vector<uint8_t> host(grown.drawn.size());
    EXPECT_EQ(cudaMemcpy(host.data(), grown.drawn.data(), host.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }();
  return {marks.begin(), marks.end()};
}

// Every tree's answers, rows x trees x outputs.
template <typename T, typename L>
std::vector<T> tree_answers_of(const resources& res,
                               const fit_call<T, L>& call) {
  answer into(res);
  auto rows = on_device(call.handle(), call.features);
  const rr_view x = device_view(rows, {call.shape.n, call.shape.d});
  EXPECT_EQ(outcome(cuml_ensemble_forest_predict(
                res.handle, call.model.regions, &x, into.out(),
                CUML_ENSEMBLE_OUTPUT_PER_TREE)),
            "accepted");
  return into.values<T>();
}

// What cuML's Python makes of them, with a NaN for its 0.
template <typename T, typename L>
std::vector<double> expected_answers(const resources& res,
                                     const fit_call<T, L>& call) {
  const std::vector<bool> drawn = bags_of(call);
  const std::vector<T> each = tree_answers_of(res, call);
  const auto n = static_cast<std::size_t>(call.shape.n);
  const auto trees = static_cast<std::size_t>(call.n_trees);
  const auto k = static_cast<std::size_t>(call.n_outputs);
  std::vector<double> means;
  for (std::size_t i = 0; i < n * k; ++i) {
    double sum = 0;
    int out = 0;
    for (std::size_t t = 0; t < trees; ++t) {
      if (!drawn[(t * n) + (i / k)]) {
        sum += static_cast<double>(each[(((i / k) * trees + t) * k) + (i % k)]);
        ++out;
      }
    }
    means.push_back(out == 0 ? std::numeric_limits<double>::quiet_NaN()
                             : sum / out);
  }
  return means;
}

// Bit for bit, but that every NaN is one value.
inline bool same_answers(const std::vector<double>& a,
                         const std::vector<double>& b) {
  return std::ranges::equal(a, b, [](double x, double y) {
    return x == y || (std::isnan(x) && std::isnan(y));
  });
}

}  // namespace cumlrkt::test
