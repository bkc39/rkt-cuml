#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/support.hpp"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_regress_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int32_t mse = CUML_ENSEMBLE_CRITERION_MSE;
constexpr int32_t poisson = CUML_ENSEMBLE_CRITERION_POISSON;
constexpr int32_t gamma_deviance = CUML_ENSEMBLE_CRITERION_GAMMA;
constexpr int32_t inverse_gaussian = CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN;

template <typename To, typename From>
std::vector<To> converted(const std::vector<From>& values) {
  return {values.begin(), values.end()};
}

struct far_rows {
  double share;
  double by;
};

struct trial {
  int32_t criterion;
  double mean;
};

// Ten columns that add up to a signal of variance 1, ten that say nothing, and
// noise of variance 9: what a forest has to find is a tenth of the spread.
class weak_columns {
 public:
  static constexpr fit_shape shape{.n = 20'000, .d = 20};

  weak_columns() {
    std::mt19937 random(1);
    std::uniform_real_distribution<float> uniform(0, 1);
    std::normal_distribution<double> normal(0, 1);
    constexpr double noise = 3;
    constexpr double variance = 1.0 / 12;
    const double scale = 1 / std::sqrt(variance * useful);
    for (sample* s : {&train_, &held_out_}) {
      for (int64_t i = 0; i < shape.n; ++i) {
        double sum = 0;
        for (int64_t j = 0; j < shape.d; ++j) {
          const float v = uniform(random);
          s->x.push_back(v);
          sum += j < useful ? (v - middle) * scale : 0;
        }
        s->signal.push_back(sum);
        s->y.push_back(sum + (noise * normal(random)));
      }
    }
  }

  // The first share of the rows: y is so far from the mean, and only their last
  // column is not 0.
  void set_far(const far_rows& far) {
    const auto apart = static_cast<std::size_t>(shape.n * far.share);
    for (sample* s : {&train_, &held_out_}) {
      for (std::size_t last = shape.d - 1; last < s->x.size();
           last += shape.d) {
        s->x[last] = s == &train_ && last < apart * shape.d ? 1 : 0;
      }
    }
    std::fill_n(train_.y.begin(), apart, far.by);
  }

  // The targets are float32 values in both, about the mean.
  template <typename T>
  void ask(regression_call<T>& call, const trial& of) const {
    constexpr int32_t trees = 100;
    constexpr int32_t depth = 8;
    call.options.criterion = of.criterion;
    call.options.n_estimators = trees;
    call.options.max_depth = depth;
    std::vector<float> y(train_.y.size());
    std::ranges::transform(train_.y, y.begin(), [&](double v) {
      return static_cast<float>(of.mean + v);
    });
    call.features_like(converted<T>(train_.x));
    call.codes_like(converted<T>(y));
  }

  // The share of the held-out rows' signal that the forest explains.
  template <typename T>
  double explained(const resources& res, regression_call<T>& call,
                   double mean) const {
    EXPECT_EQ(call.run(), "accepted");
    auto rows = on_device(call.handle(), converted<T>(held_out_.x));
    answer into(res);
    EXPECT_EQ(
        regress(res, call.model, device_view(rows, {shape.n, shape.d}), into),
        "accepted");
    std::vector<double> got = converted<double>(into.values<T>());
    for (double& v : got) {
      v -= mean;
    }
    return r2(held_out_.signal, got);
  }

 private:
  static constexpr int64_t useful = 10;
  static constexpr double middle = 0.5;
  struct sample {
    std::vector<float> x;
    std::vector<double> signal;
    std::vector<double> y;
  };
  sample train_;
  sample held_out_;
};

template <typename T>
bool fits_as_they_are(const regression_call<T>& call) {
  try {
    return !call.checked().centre.has_value();
  } catch (const logic_error&) {
    return false;
  }
}

// The largest mean about which float32 takes the targets as they are.
double largest_mean(const resources& res, const weak_columns& data,
                    int32_t criterion) {
  constexpr int steps = 12;
  constexpr double few = 0x1p4;
  constexpr double many = 0x1p16;
  double least = few;
  double most = many;
  regression_call<float> call(res, weak_columns::shape);
  for (int i = 0; i < steps; ++i) {
    const double mean = std::sqrt(least * most);
    data.ask(call, {criterion, mean});
    (fits_as_they_are(call) ? least : most) = mean;
  }
  return least;
}

void expect_no_worse_than_float64(const resources& res,
                                  const weak_columns& data, const trial& of) {
  SCOPED_TRACE(::testing::Message()
               << "criterion " << of.criterion << ", mean " << of.mean);
  constexpr double most_lost = 0.01;
  regression_call<float> narrow(res, weak_columns::shape);
  regression_call<double> wide(res, weak_columns::shape);
  data.ask(narrow, of);
  data.ask(wide, of);
  const double best = data.explained(res, wide, of.mean);
  EXPECT_GT(best, 2.0 / 3);
  EXPECT_GE(data.explained(res, narrow, of.mean), best - most_lost);
}

TEST(RandomForestAccuracy, AtTheirLeastSpreadFloat32LosesNothing) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const weak_columns data;
  for (const int32_t criterion : every_regression) {
    expect_no_worse_than_float64(
        res, data, {criterion, largest_mean(res, data, criterion)});
  }
}

TEST(RandomForestAccuracy, NorDoesMseAboutAnyLargerMean) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const weak_columns data;
  const double centred = 1.01 * largest_mean(res, data, mse);
  for (const double mean : {centred, 1400.0}) {
    regression_call<float> call(res, weak_columns::shape);
    data.ask(call, {mse, mean});
    EXPECT_FALSE(fits_as_they_are(call));
    expect_no_worse_than_float64(res, data, {mse, mean});
  }
}

// The last column marks them.
TEST(RandomForestAccuracy, FarTargetsDoNotSpoilTheOthers) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr double mean = 5000;
  for (const double share : {0.01, 0.3}) {
    SCOPED_TRACE(share);
    weak_columns data;
    data.set_far({share, -mean});
    expect_no_worse_than_float64(res, data, {mse, mean});
  }
}

// Which these cannot be centred for. More of them pass (plans/layout.md, leg
// E3).
TEST(RandomForestAccuracy, NorHideHowCloseTheOthersAre) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double mean = 5000;
  constexpr double a_tenth_or_so = 0.11;
  const resources res;
  const auto answer_with = [&](int32_t criterion, double share) {
    weak_columns data;
    data.set_far({share, 1 - mean});
    regression_call<float> call(res, weak_columns::shape);
    data.ask(call, {criterion, mean});
    return call.run();
  };
  for (const auto& [criterion, name] :
       {std::pair{poisson, "poisson"}, std::pair{gamma_deviance, "gamma"},
        std::pair{inverse_gaussian, "inverse-gaussian"}}) {
    for (const double few : {0.01, 0.09}) {
      EXPECT_EQ(answer_with(criterion, few),
                "y: varies too little about its median of 5e+03 for '" +
                    std::string(name) +
                    " in float32; use #:split-criterion 'mse, or float64 for "
                    "X and y");
    }
    EXPECT_EQ(answer_with(criterion, a_tenth_or_so), "accepted");
  }
}

struct measurement {
  const char* name;
  double mean;
  double sd;
};

TEST(RandomForestAccuracy, MeasurementsNearTheirMeanFitInFloat32) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double nearly_all = 0.98;
  constexpr int64_t n = 2000;
  const resources res;
  std::mt19937 random(1);
  std::normal_distribution<double> normal(0, 1);
  for (const measurement& m :
       {measurement{"room temperature, K", 293.15, 0.5},
        measurement{"a warmer day, K", 293.15, 1},
        measurement{"body temperature, K", 310, 0.5},
        measurement{"air pressure, Pa", 101325, 150},
        measurement{"mains frequency, Hz", 50, 0.02},
        measurement{"year of sale", 2012, 3},
        measurement{"a day's prices", 95000, 170},
        measurement{"latitude in one town", 51.5, 0.03},
        measurement{"Unix times over a month", 1.77e9, 750000}}) {
    SCOPED_TRACE(m.name);
    one_column<float> call(res, mse, {.n = n, .d = 1});
    call.draw([&] { return normal(random); },
              [&](double x) { return m.mean + (m.sd * x); });
    ASSERT_EQ(call.run(), "accepted");
    EXPECT_GE(r2(call.labels, regressed(res, call)), nearly_all);
  }
}

constexpr fit_shape many_rows{.n = 100'000, .d = 1};
constexpr int64_t unknown_rows = 5;

// How well a tree fits 1e4 +- 1 where a few unknown targets are 0.
template <typename T>
double fit_of_the_known(const resources& res) {
  constexpr double mean = 1e4;
  one_column<T> call(res, mse, many_rows);
  std::mt19937 random(1);
  std::normal_distribution<double> normal(0, 1);
  call.draw([&] { return static_cast<float>(normal(random)); },
            [&](double x) { return static_cast<float>(mean + x); });
  std::vector<T> y = call.labels;
  std::fill_n(y.begin(), unknown_rows, T{0});
  call.codes_like(y);
  EXPECT_EQ(call.run(), "accepted");
  const auto known = [](const std::vector<T>& of) {
    return std::vector<T>(of.begin() + unknown_rows, of.end());
  };
  return r2(known(call.labels), known(regressed(res, call)));
}

// The outliers spoil the rows beside them, and as much in either dtype.
TEST(RandomForestAccuracy, OutliersCostWhatTheyDoInFloat64) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double most_apart = 0.001;
  const resources res;
  EXPECT_NEAR(fit_of_the_known<float>(res), fit_of_the_known<double>(res),
              most_apart);
}

double mean_log_error(const std::vector<float>& y,
                      const std::vector<float>& predicted) {
  double off = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    off += std::fabs(std::log(predicted[i] / y[i]));
  }
  return off / static_cast<double>(y.size());
}

// From 1e-9 to 1e-3 of the unit, whose smallest hold much of the deviance.
void concentrations(one_column<float>& call, double unit) {
  constexpr double least = 1e-9;
  constexpr double part = 2.0 / 3;
  std::mt19937 random(1);
  std::uniform_real_distribution<double> uniform(0, 1);
  call.draw([&] { return uniform(random); },
            [&](double x) { return unit * std::pow(least, 1 - (part * x)); });
}

TEST(RandomForestAccuracy, TargetsOverManyDecadesNeedTheirSmallestSides) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int64_t n = 2000;
  constexpr double some_unit = 1000;
  constexpr double most_off = 0.1;
  const resources res;
  const auto refused = [](const char* criterion) {
    return "y: too small for float32: '" + std::string(criterion) +
           " splits off no targets that add up to 1.19e-06 or less, and one "
           "adds as little as 1.01e-09; rescale it";
  };
  one_column<float> gammas(res, gamma_deviance, {.n = n, .d = 1});
  one_column<float> inverse(res, inverse_gaussian, {.n = n, .d = 1});
  concentrations(gammas, 1);
  EXPECT_EQ(gammas.run(), refused("gamma"));
  concentrations(inverse, 1);
  EXPECT_EQ(inverse.run(), refused("inverse-gaussian"));
  for (one_column<float>* call : {&gammas, &inverse}) {
    concentrations(*call, some_unit);
    ASSERT_EQ(call->run(), "accepted");
    EXPECT_LE(mean_log_error(call->labels, regressed(res, *call)), most_off);
  }
}

// Which holds too little of the deviance to miss.
TEST(RandomForestAccuracy, OneSmallTargetAmongManyIsTaken) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int64_t n = 20'000;
  constexpr float small = 1e-7;
  const resources res;
  std::mt19937 random(1);
  std::normal_distribution<double> normal(0, 1);
  one_column<float> call(res, gamma_deviance, {.n = n, .d = 1});
  call.draw([&] { return normal(random); },
            [](double x) { return std::exp(x); });
  std::vector<float> y = call.labels;
  y.front() = small;
  call.codes_like(y);
  EXPECT_EQ(call.run(), "accepted");
}

double some_count(double x, std::mt19937& random) {
  constexpr double least = 0.2;
  constexpr double more = 1.6;
  return std::poisson_distribution<int>(least + (more * x))(random);
}

void draw_counts(one_column<float>& call) {
  std::mt19937 random(1);
  std::uniform_real_distribution<double> uniform(0, 1);
  call.draw([&] { return uniform(random); },
            [&](double x) { return some_count(x, random); });
}

// A row adds less than a side needs, and the rows of a leaf far more.
constexpr fit_shape two_million{.n = 2'000'000, .d = 1};
std::vector<float> shares_of_1() {
  return std::vector<float>(two_million.n, 1.0F / two_million.n);
}

TEST(RandomForestAccuracy, WeightsThatAddUpTo1FitManyRows) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double nearly_all = 0.999;
  constexpr int32_t rows_of_a_leaf = 100;
  const resources res;
  one_column<float> call(res, poisson, two_million);
  call.options.min_samples_leaf = rows_of_a_leaf;
  draw_counts(call);
  ASSERT_EQ(call.run(), "accepted");
  const std::vector<float> unweighted = regressed(res, call);
  call.weigh(shares_of_1());
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_GE(r2(unweighted, regressed(res, call)), nearly_all);
}

TEST(RandomForestAccuracy, WhateverTheRowsOfALeaf) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  one_column<float> call(res, poisson, two_million);
  draw_counts(call);
  call.weigh(shares_of_1());
  EXPECT_NO_THROW(static_cast<void>(call.checked()));
}

}  // namespace
}  // namespace cumlrkt::test
