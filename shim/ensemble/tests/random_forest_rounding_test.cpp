#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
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

TEST(RandomForestRounding, MostTargetsMayBeClose) {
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

TEST(RandomForestRounding, MostTargetsMayBeEqualButForRounding) {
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

TEST(RandomForestRounding, ThoseFartherApartAreNot) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_TRUE(takes<float>(res, {8, 100}));
  EXPECT_FALSE(takes<float>(res, {10, 100}));
  EXPECT_TRUE(takes<double>(res, {1024, 10'000}));
  EXPECT_FALSE(takes<double>(res, {1026, 10'000}));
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

TEST(RandomForestRounding, ASumOverManyTreesKeepsWhatIsAccepted) {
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

TEST(RandomForestRounding, WhatItRoundsAwayIsRefused) {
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

TEST(RandomForestRounding, NothingButRoundingIsRefusedToo) {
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

}  // namespace
}  // namespace cumlrkt::test
