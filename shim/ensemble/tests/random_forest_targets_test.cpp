#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_refusal_fixture.hpp"
#include "forest_regress_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int32_t mse = CUML_ENSEMBLE_CRITERION_MSE;
constexpr int32_t poisson = CUML_ENSEMBLE_CRITERION_POISSON;
constexpr int32_t gamma_deviance = CUML_ENSEMBLE_CRITERION_GAMMA;
constexpr int32_t inverse_gaussian = CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN;

constexpr double nearly_all = 0.94;

// Whether a tree without limits is refused its targets. One that is not must
// predict them, or its splits are lost in silence.
template <typename T>
bool is_grown_or_refused(const resources& res, whole_tree<T>& call) {
  const std::string said = call.run();
  if (said != "accepted") {
    return false;
  }
  EXPECT_GE(r2(call.labels, regressed(res, call)), nearly_all);
  return true;
}

template <typename T>
std::vector<T> scaled(std::vector<T> values, int exponent) {
  for (T& v : values) {
    v = std::ldexp(v, exponent);
  }
  return values;
}

// The powers of two that the targets, or weights of 1, may be scaled by.
struct reach {
  int32_t criterion;
  int least;
  int most;
};

template <typename T>
void expect_reach(const reach& r,
                  const std::function<void(whole_tree<T>&, int)>& scale) {
  const resources res;
  const auto grows = [&](int exponent) {
    SCOPED_TRACE(::testing::Message()
                 << "criterion " << r.criterion << ", 2^" << exponent);
    whole_tree<T> call(res, r.criterion);
    scale(call, exponent);
    return is_grown_or_refused(res, call);
  };
  EXPECT_FALSE(grows(r.least - 1));
  EXPECT_TRUE(grows(r.least));
  EXPECT_TRUE(grows(r.most));
  EXPECT_FALSE(grows(r.most + 1));
}

template <typename T>
void scale_targets(whole_tree<T>& call, int exponent) {
  call.codes_like(scaled(call.labels, exponent));
}

template <typename T>
void scale_weights(whole_tree<T>& call, int exponent) {
  call.weigh(every_row(std::ldexp(T{1}, exponent)));
}

TEST(RandomForestTargets, TheirScaleIsAnyThatKeepsTheSplits) {
  CUMLRKT_REQUIRE_GPU();
  for (const reach& r :
       {reach{mse, -67, 48}, reach{poisson, -24, 105},
        reach{gamma_deviance, -24, 111}, reach{inverse_gaussian, -24, 111}}) {
    expect_reach<float>(r, scale_targets<float>);
  }
  for (const reach& r :
       {reach{mse, -515, 496}, reach{poisson, -53, 998},
        reach{gamma_deviance, -53, 1007}, reach{inverse_gaussian, -53, 1007}}) {
    expect_reach<double>(r, scale_targets<double>);
  }
}

TEST(RandomForestTargets, TheWeightsScaleIsAnyThatKeepsTheSplits) {
  CUMLRKT_REQUIRE_GPU();
  for (const reach& r :
       {reach{mse, -75, 48}, reach{poisson, -24, 108},
        reach{gamma_deviance, -24, 111}, reach{inverse_gaussian, -24, 54}}) {
    expect_reach<float>(r, scale_weights<float>);
  }
  for (const reach& r :
       {reach{mse, -523, 496}, reach{poisson, -53, 1004},
        reach{gamma_deviance, -53, 1007}, reach{inverse_gaussian, -53, 502}}) {
    expect_reach<double>(r, scale_weights<double>);
  }
}

// Added to the targets: the largest power of two that is taken, and one whose
// spread is still a rounding of the terms, where a tree loses most of its
// splits in silence.
struct offset {
  int32_t criterion;
  int kept;
  int ruined;
};

template <typename T>
void expect_offsets(const std::array<offset, 4>& table) {
  const resources res;
  for (const offset& o : table) {
    const auto grows = [&](int exponent) {
      SCOPED_TRACE(::testing::Message()
                   << "criterion " << o.criterion << ", 2^" << exponent);
      whole_tree<T> call(res, o.criterion);
      std::vector<T> y = call.labels;
      for (T& v : y) {
        v += std::ldexp(T{1}, exponent);
      }
      call.codes_like(y);
      return is_grown_or_refused(res, call);
    };
    EXPECT_TRUE(grows(o.kept));
    EXPECT_FALSE(grows(o.kept + 1));
    EXPECT_FALSE(grows(o.ruined));
  }
}

TEST(RandomForestTargets, AMeanTooLargeForTheirSpreadIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::array in_float32{offset{mse, 13, 16}, offset{poisson, 11, 14},
                                  offset{gamma_deviance, 11, 14},
                                  offset{inverse_gaussian, 13, 16}};
  constexpr std::array in_float64{offset{mse, 27, 30}, offset{poisson, 25, 28},
                                  offset{gamma_deviance, 25, 28},
                                  offset{inverse_gaussian, 27, 30}};
  expect_offsets<float>(in_float32);
  expect_offsets<double>(in_float64);
}

// Unix times over ten minutes: near the least spread that float64 takes.
template <typename T>
bool grows_from_times() {
  constexpr double start = 1.77e9;
  constexpr double seconds = 600;
  const resources res;
  whole_tree<T> call(res, mse);
  const auto [first, last] = std::ranges::minmax(call.labels);
  std::vector<T> y = call.labels;
  for (T& v : y) {
    v = static_cast<T>(start +
                       std::floor(seconds * (v - first) / (last - first)));
  }
  call.codes_like(y);
  return is_grown_or_refused(res, call);
}

TEST(RandomForestTargets, TimesOfTenMinutesNeedFloat64) {
  CUMLRKT_REQUIRE_GPU();
  EXPECT_TRUE(grows_from_times<double>());
  EXPECT_FALSE(grows_from_times<float>());
}

// The targets of the plain fixture, 1 to 3, changed.
template <typename T>
std::function<void(regression_call<T>&)> targets(
    int32_t criterion, const std::function<double(std::size_t, double)>& to,
    const std::function<double(std::size_t)>& weight = nullptr) {
  return [=](regression_call<T>& c) {
    c.options.criterion = criterion;
    std::vector<T> y = c.labels;
    std::vector<T> w = every_row<T>(1);
    for (std::size_t i = 0; i < y.size(); ++i) {
      y[i] = static_cast<T>(to(i, y[i]));
      w[i] = weight == nullptr ? 1 : static_cast<T>(weight(i));
    }
    c.codes_like(y);
    if (weight != nullptr) {
      c.weigh(w);
      c.options.bootstrap = false;
    }
  };
}

constexpr std::size_t some_row = 9;

TEST(RandomForestTargets, TheirShapeDtypeAndValuesAreChecked) {
  CUMLRKT_REQUIRE_GPU();
  using call = regression_call<float>;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr double infinity = std::numeric_limits<double>::infinity();
  const auto criterion = [](int32_t code) {
    return [=](call& c) { c.options.criterion = code; };
  };
  const auto one = [](int32_t of, double value) {
    return targets<float>(
        of, [=](std::size_t i, double y) { return i == some_row ? value : y; });
  };
  expect_every_refusal<call>({
      {"gini", criterion(CUML_ENSEMBLE_CRITERION_GINI),
       "split-criterion: unknown code 0"},
      {"entropy", criterion(CUML_ENSEMBLE_CRITERION_ENTROPY),
       "split-criterion: unknown code 1"},
      {"no criterion", criterion(CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN + 1),
       "split-criterion: unknown code 6"},
      {"too few", [](call& c) { --c.codes.shape[0]; },
       "y: expected 256 elements, got 255"},
      {"float64", [](call& c) { c.codes.dtype = RR_DTYPE_FLOAT64; },
       "y: expected float32, got float64"},
      {"NaN", one(mse, nan), "y: element 9: expected a finite value, got nan"},
      {"-inf", one(mse, -infinity),
       "y: element 9: expected a finite value, got -inf"},
      {"too few weights",
       [](call& c) { c.weigh(std::vector<float>(default_rows - 1, 1)); },
       "sample-weight: expected 256 elements, got 255"},
      {"a negative weight",
       [](call& c) { c.weigh(but(every_row<float>(1), some_row, -1)); },
       "sample-weight: element 9: expected at least 0, got -1"},
      {"no weight", [](call& c) { c.weigh(every_row<float>(0)); },
       "sample-weight: expected a positive sum, got 0"},
      {"-1 for poisson", one(poisson, -1),
       "y: 'poisson needs targets of at least 0, got -1 at row 9"},
      {"0 for gamma", one(gamma_deviance, 0),
       "y: 'gamma needs targets above 0, got 0 at row 9"},
      {"0 for inverse-gaussian", one(inverse_gaussian, 0),
       "y: 'inverse-gaussian needs targets above 0, got 0 at row 9"},
  });
}

template <typename T>
void refuses_what_float_loses(const std::vector<std::string>& messages) {
  using call = regression_call<T>;
  using limits = std::numeric_limits<T>;
  const auto times = [](double unit) {
    return [=](std::size_t, double y) { return y * unit; };
  };
  const auto plus = [](double mean) {
    return [=](std::size_t, double y) { return mean + y; };
  };
  const auto each = [](double value) {
    return [=](std::size_t, double) { return value; };
  };
  const auto one_of = [](double value) {
    return [=](std::size_t i, double) { return i == some_row ? value : 0; };
  };
  const auto least_weight = [](double w) {
    return [=](std::size_t i) { return i == some_row ? w : 1; };
  };
  const double most = limits::max();
  const double least = limits::min();
  const double eps = limits::epsilon();
  const double a_tenth = most / 10;
  const double large_mean = 4 / std::sqrt(eps);
  const double least_deviation = std::sqrt(least) / 16;
  const double large_sum = most / 1024;
  const double small_reciprocal = most / 8192;
  constexpr double some_mean = 32;
  const double narrow = 16 * std::sqrt(eps);
  std::vector<refusal<call>> table{
      {"more than a sum over trees holds", targets<T>(mse, each(a_tenth)), ""},
      {"squares that overflow", targets<T>(mse, times(std::sqrt(most))), ""},
      {"squares that vanish", targets<T>(mse, times(least_deviation)), ""},
      {"mse about a large mean", targets<T>(mse, plus(large_mean)), ""},
      {"poisson about a large mean", targets<T>(poisson, plus(large_mean)), ""},
      {"gamma about a large mean", targets<T>(gamma_deviance, plus(large_mean)),
       ""},
      {"inverse-gaussian about a large mean",
       targets<T>(inverse_gaussian, plus(large_mean)), ""},
      {"one row of little weight",
       targets<T>(mse, plus(some_mean), least_weight(eps * eps)), ""},
      {"targets that add up to too little", targets<T>(poisson, times(eps)),
       ""},
      {"one target that adds up to enough", targets<T>(poisson, one_of(1)), ""},
      {"terms that overflow", targets<T>(inverse_gaussian, times(large_sum)),
       ""},
      {"gains that vanish",
       targets<T>(inverse_gaussian,
                  [=](std::size_t, double y) {
                    return small_reciprocal * (1 + (y * narrow));
                  }),
       ""},
      {"a weight whose square vanishes",
       targets<T>(inverse_gaussian, times(1),
                  least_weight(std::sqrt(least) / 2)),
       ""},
  };
  ASSERT_EQ(table.size(), messages.size());
  for (std::size_t i = 0; i < table.size(); ++i) {
    table[i].message = messages[i];
  }
  expect_every_refusal(table);
}

// NOLINTBEGIN(bugprone-suspicious-missing-comma)
TEST(RandomForestTargets, WhatFloat32LosesIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  refuses_what_float_loses<float>(
      {"y: too large for float32: values up to 3.4e+37 over 4 trees; "
       "rescale it",
       "y: too large for float32: 'mse squares sums of values up to "
       "5.53e+19 over a weight of 256; rescale it",
       "y: too small for float32: 'mse squares sums of a deviation of "
       "5.42e-21 over a weight of 256; rescale it",
       "y: varies too little about its mean of 1.16e+04 for float32; "
       "subtract the mean or use float64",
       "y: varies too little about its mean of 1.16e+04 for float32; use "
       "float64",
       "y: varies too little about its mean of 1.16e+04 for float32; use "
       "float64",
       "y: varies too little about its mean of 1.16e+04 for float32; use "
       "float64",
       "sample-weight: weights from 1.42e-14 that add up to 255 lose "
       "'mse's gains in float32; use float64 or #:bootstrap #t",
       "y: too small for float32: 'poisson splits off no targets that add "
       "up to 1.19e-06 or less, and one adds 2.35e-07 on average; rescale "
       "it",
       "y: 'poisson splits off no targets that add up to 1.19e-06 or less "
       "in float32, and all but the largest add up to 0",
       "y: 'inverse-gaussian's terms reach 2.55e+38 in float32, for values"
       " from 3.32e+35 to 9.97e+35 over a weight of 256; rescale it",
       "y: too small for float32: 'inverse-gaussian's gains are 2.27e-40 "
       "at the most; rescale it",
       "sample-weight: 'inverse-gaussian squares a weight of 5.42e-20, "
       "which is 0 in float32; rescale the weights"});
}

TEST(RandomForestTargets, WhatFloat64LosesIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  refuses_what_float_loses<double>(
      {"y: too large for float64: values up to 1.8e+307 over 4 trees; "
       "rescale it",
       "y: too large for float64: 'mse squares sums of values up to "
       "4.02e+154 over a weight of 256; rescale it",
       "y: too small for float64: 'mse squares sums of a deviation of "
       "7.46e-156 over a weight of 256; rescale it",
       "y: varies too little about its mean of 2.68e+08 for float64; "
       "subtract the mean",
       "y: varies too little about its mean of 2.68e+08 for float64",
       "y: varies too little about its mean of 2.68e+08 for float64",
       "y: varies too little about its mean of 2.68e+08 for float64",
       "sample-weight: weights from 4.93e-32 that add up to 255 lose "
       "'mse's gains in float64; use #:bootstrap #t",
       "y: too small for float64: 'poisson splits off no targets that add "
       "up to 2.22e-15 or less, and one adds 4.37e-16 on average; rescale "
       "it",
       "y: 'poisson splits off no targets that add up to 2.22e-15 or less "
       "in float64, and all but the largest add up to 0",
       "y: 'inverse-gaussian's terms reach 1.35e+308 in float64, for "
       "values from 1.76e+305 to 5.27e+305 over a weight of 256; rescale "
       "it",
       "y: too small for float64: 'inverse-gaussian's gains are 8.28e-319 "
       "at the most; rescale it",
       "sample-weight: 'inverse-gaussian squares a weight of 7.46e-155, "
       "which is 0 in float64; rescale the weights"});
}

// NOLINTEND(bugprone-suspicious-missing-comma)

void expect_the_constant(const resources& res, double y,
                         const ensemble::forest_options& options) {
  regression_call<double> call(res, {});
  call.options = options;
  call.codes_like(every_row(y));
  ASSERT_EQ(call.run(), "accepted") << y << ", " << options.criterion;
  EXPECT_EQ(regressed(res, call), call.labels);
}

// No split to lose, but a mean.
TEST(RandomForestTargets, AConstantNeedsOnlyItsMean) {
  CUMLRKT_REQUIRE_GPU();
  using call = regression_call<double>;
  constexpr double small = 0x1p-660;
  constexpr double large = 0x1p498;
  constexpr double most = 0x1p1013;
  const auto constant = [](double y, double w) {
    return targets<double>(
        mse, [=](std::size_t, double) { return y; },
        [=](std::size_t) { return w; });
  };
  expect_every_refusal<call>({
      {"a product that vanishes", constant(small, small),
       "y: too small for float64: a value of 2.09e-199 with a weight of "
       "2.09e-199; rescale it"},
      {"a sum that overflows", constant(large, large * large),
       "y: too large for float64: values up to 8.18e+149 over a weight of "
       "1.71e+302; rescale it"},
  });
  const resources res;
  ensemble::forest_options options = default_options();
  for (const bool bootstrap : {true, false}) {
    options.bootstrap = bootstrap;
    for (const int32_t criterion : every_regression) {
      options.criterion = criterion;
      for (const double y : {small, large, most}) {
        expect_the_constant(res, y, options);
      }
    }
    options.criterion = mse;
    expect_the_constant(res, -large, options);
  }
}

}  // namespace
}  // namespace cumlrkt::test
