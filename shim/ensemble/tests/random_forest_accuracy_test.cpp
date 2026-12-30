#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <span>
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

// A column of n values and what a target is of each.
template <typename T>
class one_column : public regression_call<T> {
 public:
  one_column(const resources& res, int32_t criterion, const fit_shape& shape)
      : regression_call<T>(res, shape) {
    this->options.criterion = criterion;
    this->options.n_estimators = 1;
    this->options.bootstrap = false;
  }
  template <typename Draw>
  void draw(Draw&& x, const std::function<double(double)>& target) {
    std::vector<T> xs;
    std::vector<T> y;
    for (int64_t i = 0; i < this->shape.n; ++i) {
      const double v = x();
      xs.push_back(static_cast<T>(v));
      y.push_back(static_cast<T>(target(v)));
    }
    this->features_like(xs);
    this->codes_like(y);
  }
};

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

struct fitted {
  double y;
  double from;
};

// But for a factor.
double deviance(int32_t criterion, const fitted& of) {
  const double ratio = of.y / of.from;
  switch (criterion) {
    case poisson:
      return (of.y * std::log(ratio)) - of.y + of.from;
    case gamma_deviance:
      return ratio - 1 - std::log(ratio);
    default:
      return (ratio - 1) * (ratio - 1) / of.y;
  }
}

template <typename T>
double explained_deviance(const resources& res, const one_column<T>& call) {
  const std::vector<T> got = regressed(res, call);
  const double mean =
      std::accumulate(call.labels.begin(), call.labels.end(), 0.0) /
      static_cast<double>(got.size());
  double left = 0;
  double all = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    left += deviance(call.options.criterion, {call.labels[i], got[i]});
    all += deviance(call.options.criterion, {call.labels[i], mean});
  }
  return 1 - (left / all);
}

// A share of the targets near a value, a share at another, and the rest spread
// wide, from exp(least_log) to exp(most_log).
struct cluster {
  const char* name;
  double share;
  double value;
  double sd;
  double second_share;
  double second_value;
  double least_log;
  double most_log;
  double log_sd;
};

constexpr std::array<cluster, 3> clusters{
    {{"prices", 0.4, 9.99, 0, 0.3, 10, 2, 4, 0.3},
     {"request times that ran out", 0.6, 30.01, 0.002, 0, 0, -3, 3, 0.5},
     {"1e4, 1e4 + 1 and 1e6", 0.97, 1e4, 0, 0.02, 1e4 + 1, 13.8, 13.8, 0}}};

double drawn(const cluster& of, double x, std::mt19937& random) {
  const double z = std::normal_distribution<double>(0, 1)(random);
  if (x < of.share) {
    return of.value + (of.sd * z);
  }
  const double both = of.share + of.second_share;
  if (x < both) {
    return of.second_value;
  }
  const double along = (x - both) / (1 - both);
  return std::exp(std::lerp(of.least_log, of.most_log, along) +
                  (of.log_sd * z));
}

constexpr fit_shape few_rows{.n = 2000, .d = 1};
constexpr fit_shape fair_rows{.n = 20'000, .d = 1};

template <typename T>
double fit_of_a_cluster(const resources& res, int32_t criterion,
                        const cluster& of) {
  constexpr int32_t trees = 20;
  constexpr int32_t leaf = 5;
  one_column<T> call(res, criterion, fair_rows);
  call.options.n_estimators = trees;
  call.options.min_samples_leaf = leaf;
  std::mt19937 random(1);
  std::uniform_real_distribution<float> uniform(0, 1);
  call.draw([&] { return uniform(random); },
            [&](double x) { return static_cast<float>(drawn(of, x, random)); });
  EXPECT_EQ(call.run(), "accepted");
  return explained_deviance(res, call);
}

TEST(RandomForestAccuracy, MostTargetsMayBeClose) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double most_apart = 0.001;
  const resources res;
  for (const cluster& of : clusters) {
    for (const int32_t criterion :
         {poisson, gamma_deviance, inverse_gaussian}) {
      SCOPED_TRACE(::testing::Message() << of.name << ", " << criterion);
      EXPECT_NEAR(fit_of_a_cluster<float>(res, criterion, of),
                  fit_of_a_cluster<double>(res, criterion, of), most_apart);
    }
  }
}

// The uniform parts of 1, added up again: 1 but for their rounding.
template <typename T>
T sum_of_parts(int parts, std::mt19937& random) {
  std::uniform_real_distribution<T> uniform(0, 1);
  std::vector<T> of(static_cast<std::size_t>(parts));
  std::ranges::generate(of, [&] { return uniform(random); });
  const T all = std::accumulate(of.begin(), of.end(), T{0});
  return std::accumulate(of.begin(), of.end(), T{0},
                         [&](T sum, T part) { return sum + (part / all); });
}

struct sums {
  double share;
  int parts;
};

template <typename T>
void expect_no_worse_than_one_tree(const resources& res, const sums& of) {
  constexpr double most_apart = 0.001;
  constexpr int32_t trees = 100;
  constexpr double least = 0.1;
  SCOPED_TRACE(::testing::Message() << of.share << ", " << of.parts);
  one_column<T> call(res, mse, few_rows);
  std::mt19937 random(1);
  std::uniform_real_distribution<T> uniform(0, 1);
  call.draw([&] { return uniform(random); },
            [&](double x) {
              return x < of.share ? sum_of_parts<T>(of.parts, random)
                                  : uniform(random);
            });
  ASSERT_EQ(call.run(), "accepted");
  const double one = r2(call.labels, regressed(res, call));
  EXPECT_GT(one, least);
  call.options.n_estimators = trees;
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_NEAR(r2(call.labels, regressed(res, call)), one, most_apart);
}

TEST(RandomForestAccuracy, MostTargetsMayBeEqualButForRounding) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int few = 7;
  constexpr int many = 200;
  const resources res;
  for (const double share : {0.7, 0.95}) {
    expect_no_worse_than_one_tree<float>(res, {share, few});
    expect_no_worse_than_one_tree<double>(res, {share, few});
    expect_no_worse_than_one_tree<double>(res, {share, many});
  }
}

struct apart {
  double roundings;
  int32_t trees;
};

// A hundredth of 0s, and a third each of 1 and of what is so far from it.
template <typename T>
bool takes(const resources& res, const apart& of) {
  constexpr std::size_t few = 100;
  regression_call<T> call(res, {});
  call.options.n_estimators = of.trees;
  const double off = of.roundings * std::numeric_limits<T>::epsilon() / 2;
  const std::array<double, 3> values{1, 1 + off, 1 - off};
  std::vector<T> y = every_row<T>(0);
  for (std::size_t i = 0; i < y.size(); ++i) {
    y[i] = static_cast<T>(i % few == 0 ? 0 : values.at(i % values.size()));
  }
  call.codes_like(y);
  try {
    static_cast<void>(call.checked());
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

TEST(RandomForestAccuracy, ThoseFartherApartAreNot) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_TRUE(takes<float>(res, {8, 100}));
  EXPECT_FALSE(takes<float>(res, {10, 100}));
  EXPECT_TRUE(takes<double>(res, {1024, 10'000}));
  EXPECT_FALSE(takes<double>(res, {1026, 10'000}));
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

struct sum_of_trees {
  double about;
  int32_t trees;
};

template <typename T>
void draw_about(one_column<T>& call, const sum_of_trees& of, double spread) {
  constexpr int32_t depth = 8;
  call.options.bootstrap = true;
  call.options.n_estimators = of.trees;
  call.options.max_depth = depth;
  std::mt19937 random(1);
  std::normal_distribution<float> normal(0, 1);
  call.draw(
      [&] { return normal(random); },
      [&](double x) { return static_cast<float>(of.about + (spread * x)); });
}

double least_spread(const resources& res, const sum_of_trees& of) {
  constexpr int steps = 14;
  constexpr double none = 0x1p-24;
  constexpr double plenty = 0x1p-4;
  double least = of.about * none;
  double most = of.about * plenty;
  one_column<float> call(res, mse, few_rows);
  for (int i = 0; i < steps; ++i) {
    const double spread = std::sqrt(least * most);
    draw_about(call, of, spread);
    try {
      static_cast<void>(call.checked());
      most = spread;
    } catch (const logic_error&) {
      least = spread;
    }
  }
  return most;
}

template <typename T>
double fit_of_a_sum(const resources& res, const sum_of_trees& of,
                    double spread) {
  one_column<T> call(res, mse, few_rows);
  draw_about(call, of, spread);
  EXPECT_EQ(call.run(), "accepted");
  return r2(call.labels, regressed(res, call));
}

TEST(RandomForestAccuracy, ASumOverManyTreesKeepsWhatIsAccepted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double most_lost = 0.01;
  const resources res;
  for (const int32_t trees : {3, 30, 1000}) {
    for (const double about : {293.15, 1.4e9, 1.77e9}) {
      SCOPED_TRACE(::testing::Message() << trees << ", " << about);
      const sum_of_trees of{about, trees};
      const double spread = least_spread(res, of);
      EXPECT_GE(fit_of_a_sum<float>(res, of, spread),
                fit_of_a_sum<double>(res, of, spread) - most_lost);
    }
  }
}

struct targets_about {
  double spread;
  std::size_t zeros = 0;
};

std::string answer_about(const resources& res, const sum_of_trees& of,
                         const targets_about& targets) {
  one_column<float> call(res, mse, few_rows);
  draw_about(call, of, targets.spread);
  std::vector<float> y = call.labels;
  std::fill_n(y.begin(), targets.zeros, 0.0F);
  call.codes_like(y);
  return call.run();
}

std::string rounded_away(const std::string& spread) {
  return "y: varies by about " + spread +
         " about 1.77e+09, which a sum over 1000 trees rounds away in "
         "float32; use float64 for X and y, or fewer trees";
}

TEST(RandomForestAccuracy, WhatItRoundsAwayIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double unix_time = 1.77e9;
  constexpr double an_hour = 2000;
  constexpr std::size_t none = 0;
  constexpr std::size_t some = 20;
  constexpr std::size_t many = 600;
  constexpr sum_of_trees of_many{unix_time, 1000};
  const resources res;
  EXPECT_EQ(answer_about(res, {293.15, 1000}, {0.5}), "accepted");
  EXPECT_EQ(answer_about(res, {unix_time, 30}, {an_hour}), "accepted");
  EXPECT_EQ(answer_about(res, {unix_time, 1}, {200}), "accepted");
  for (const auto& [zeros, spread] :
       {std::pair{none, "2.04e+03"}, {some, "2.09e+03"}, {many, "3.8e+03"}}) {
    EXPECT_EQ(answer_about(res, of_many, {an_hour, zeros}),
              rounded_away(spread));
  }
}

TEST(RandomForestAccuracy, NothingButRoundingIsRefusedToo) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  regression_call<float> call(res, {});
  std::vector<float> y = every_row<float>(1);
  for (std::size_t i = 0; i < y.size(); i += 2) {
    y[i] = 1 + std::numeric_limits<float>::epsilon();
  }
  call.codes_like(y);
  EXPECT_EQ(call.run(),
            "y: varies by about 5.96e-08 about 1, which a sum over 4 trees "
            "rounds away in float32; use float64 for X and y, or fewer trees");
  call.options.n_estimators = 1;
  EXPECT_EQ(call.run(), "accepted");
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
