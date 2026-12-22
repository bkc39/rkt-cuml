#include "kernel_checks.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "cumlrkt/limits.hpp"
#include "cumlrkt/svm.h"

namespace cumlrkt::svm {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double rounds_to_most_float = 3.4028235e38;
constexpr double float_overflow_boundary = 0x1p128 - 0x1p103;

template <typename T>
bool accepted(const kernel_shape& k, double magnitude, double weight) {
  try {
    require_kernel<T>(k, magnitude, weight);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

double above(double v) {
  return std::nextafter(v, inf);
}

template <typename T>
bool gram_accepted(double magnitude, double weight) {
  try {
    require_gram<T>("kernel matrix", magnitude, weight, "rescale X");
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

template <typename T>
void expect_gram_bound() {
  const double most = most_kernel_value<T>;
  constexpr double weight = 0x1p10;
  EXPECT_TRUE(gram_accepted<T>(most / weight, weight));
  EXPECT_FALSE(gram_accepted<T>(above(most / weight), weight));
  EXPECT_FALSE(gram_accepted<T>(most, above(1.0)));
  EXPECT_TRUE(gram_accepted<T>(0.0, 1.0));
  EXPECT_FALSE(gram_accepted<T>(inf, 1.0));
  EXPECT_FALSE(gram_accepted<T>(std::nan(""), 1.0));
}

TEST(kernel_checks, the_gram_bound_is_the_largest_entry_times_the_weight) {
  expect_gram_bound<float>();
  expect_gram_bound<double>();
}

constexpr double above_float_kernel_bound = 4e38;

TEST(kernel_checks, the_gram_refusal_names_its_bound_and_remedy) {
  try {
    require_gram<float>("kernel rows", above_float_kernel_bound, 1.0,
                        "rescale X");
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "X: the kernel rows can overflow float32 (bound 4e+38); "
              "rescale X");
  }
}

TEST(kernel_checks, the_limits_are_pinned) {
  EXPECT_EQ(most_kernel_exponent<float>, 0x1p20);
  EXPECT_EQ(most_kernel_exponent<double>, 0x1p49);
  EXPECT_EQ(most_kernel_value<float>, most_float / 4);
  EXPECT_EQ(most_kernel_value<double>, std::numeric_limits<double>::max() / 4);
  EXPECT_EQ(most_row_norm<float>, 0x1p123);
  EXPECT_EQ(most_row_norm<double>, 0x1p1019);
}

TEST(kernel_checks, rbf_and_sigmoid_bound_gamma_times_the_squared_norm) {
  for (const int32_t kernel : {CUML_SVM_KERNEL_RBF, CUML_SVM_KERNEL_SIGMOID}) {
    const kernel_shape k{kernel, 3, 0.5, 1.0};
    EXPECT_TRUE(accepted<float>(k, 0x1p21, 1e30));
    EXPECT_FALSE(accepted<float>(k, above(0x1p21), 1.0));
    EXPECT_TRUE(accepted<double>(k, 0x1p50, 1e300));
    EXPECT_FALSE(accepted<double>(k, above(0x1p50), 1.0));
  }
}

TEST(kernel_checks, linear_bounds_the_norm_times_the_weight) {
  const kernel_shape k{CUML_SVM_KERNEL_LINEAR, 3, 1.0, 0.0};
  const double most = most_float / 4;
  EXPECT_TRUE(accepted<float>(k, most / 0x1p10, 0x1p10));
  EXPECT_FALSE(accepted<float>(k, above(most / 0x1p10), 0x1p10));
  EXPECT_FALSE(accepted<float>(k, std::nan(""), 1.0));
}

TEST(kernel_checks, poly_bounds_the_power_times_the_weight) {
  const kernel_shape k{CUML_SVM_KERNEL_POLY, 2, 1.0, 1.0};
  EXPECT_EQ(kernel_bound<float>(k, 3.0, 5.0), 80.0);
  const kernel_shape steep{CUML_SVM_KERNEL_POLY, 40, 1.0, 1.0};
  EXPECT_FALSE(accepted<float>(steep, 20.0, 300.0));
  EXPECT_TRUE(accepted<double>(steep, 20.0, 300.0));
  const kernel_shape flat{CUML_SVM_KERNEL_POLY, 0, 1.0, 1e300};
  EXPECT_TRUE(accepted<double>(flat, 1e300, 1.0));
}

TEST(kernel_checks, the_decision_bound_is_the_weight_for_bounded_kernels) {
  for (const int32_t kernel : {CUML_SVM_KERNEL_RBF, CUML_SVM_KERNEL_SIGMOID}) {
    EXPECT_EQ(decision_bound<float>({kernel, 3, 0.5, 1.0}, 0x1p21, 5.0), 5.0);
  }
  EXPECT_EQ(
      decision_bound<float>({CUML_SVM_KERNEL_LINEAR, 3, 1.0, 0.0}, 3.0, 5.0),
      15.0);
  EXPECT_EQ(
      decision_bound<float>({CUML_SVM_KERNEL_POLY, 2, 1.0, 1.0}, 3.0, 5.0),
      80.0);
}

template <typename T>
bool intercept_accepted(double b, double bound) {
  try {
    require_intercept<T>(b, bound);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

template <typename T>
void expect_intercept_bound() {
  const double most = most_kernel_value<T>;
  EXPECT_TRUE(intercept_accepted<T>(most / 2, most / 2));
  EXPECT_TRUE(intercept_accepted<T>(-most, 0.0));
  EXPECT_FALSE(intercept_accepted<T>((most / 2) + (most * 0x1p-40), most / 2));
  EXPECT_FALSE(intercept_accepted<T>(-most, most * 0x1p-40));
}

template <typename T>
void expect_non_finite_refused() {
  EXPECT_FALSE(intercept_accepted<T>(std::nan(""), 0.0));
  EXPECT_FALSE(intercept_accepted<T>(inf, 0.0));
  EXPECT_FALSE(intercept_accepted<T>(-inf, 0.0));
  EXPECT_FALSE(intercept_accepted<T>(0.0, std::nan("")));
}

TEST(kernel_checks,
     the_intercept_and_the_decision_bound_stay_within_the_kernel_value) {
  expect_intercept_bound<float>();
  expect_intercept_bound<double>();
  expect_non_finite_refused<float>();
  expect_non_finite_refused<double>();
}

TEST(kernel_checks, the_intercept_refusal_names_its_bound) {
  try {
    require_intercept<float>(std::nan(""), 1.0);
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "intercept: expected a finite value with |b| + 1 at most "
              "8.5070586659632215e+37, got nan");
  }
}

TEST(kernel_checks, the_refusal_names_its_remedy) {
  const kernel_shape k{CUML_SVM_KERNEL_RBF, 3, 1e30, 0.0};
  try {
    require_kernel<float>(k, 1.0, 1.0);
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "the kernel can overflow (bound 1e+30); lower #:gamma, #:degree "
              "or #:coef0, or rescale X");
  }
}

template <typename T>
bool narrowed(double v, bool positive) {
  try {
    require_narrowed<T>("C", v, positive);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

TEST(kernel_checks, parameters_are_checked_after_narrowing) {
  EXPECT_TRUE(narrowed<float>(most_float, true));
  EXPECT_TRUE(narrowed<float>(rounds_to_most_float, true));
  EXPECT_TRUE(
      narrowed<float>(std::nextafter(float_overflow_boundary, 0.0), true));
  EXPECT_FALSE(narrowed<float>(float_overflow_boundary, true));
  EXPECT_FALSE(narrowed<float>(1e39, true));
  EXPECT_FALSE(narrowed<float>(1e39, false));
  EXPECT_TRUE(narrowed<double>(1e39, true));
  EXPECT_FALSE(narrowed<float>(1e-50, true));
  EXPECT_TRUE(narrowed<float>(1e-50, false));
  EXPECT_TRUE(narrowed<double>(1e-50, true));
  EXPECT_FALSE(narrowed<double>(0.0, true));
  EXPECT_TRUE(narrowed<double>(0.0, false));
  EXPECT_FALSE(narrowed<double>(-1.0, true));
  EXPECT_TRUE(narrowed<double>(-1.0, false));
  EXPECT_FALSE(narrowed<double>(inf, false));
  EXPECT_FALSE(narrowed<double>(std::nan(""), false));
}

template <typename T>
bool cached(double cache_size, int64_t n) {
  try {
    require_cache<T>(cache_size, n);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

constexpr int64_t cache_rows = 300;
constexpr double overflowing_cache = 1e6;

template <typename T>
void expect_most_cache_size_is_the_bound(int64_t n) {
  EXPECT_TRUE(cached<T>(most_cache_size<T>(n), n)) << n;
  EXPECT_FALSE(cached<T>(2 * most_cache_size<T>(n), n)) << n;
}

TEST(kernel_checks, the_kernel_cache_index_fits_int32) {
  EXPECT_EQ(cache_elements<float>(1024.0, 300), int64_t{894784} * 300);
  EXPECT_TRUE(cached<float>(1024.0, 300));
  EXPECT_FALSE(cached<float>(16384.0, 300));
  EXPECT_FALSE(cached<double>(1e6, 300));
  EXPECT_FALSE(cached<double>(1e30, 300));
}

TEST(kernel_checks, the_cache_index_bound_is_not_monotone_in_rows) {
  EXPECT_LE(cache_elements<float>(8200.0, 100000), most_index);
  EXPECT_GT(cache_elements<float>(8200.0, 4000), most_index);
}

TEST(kernel_checks, most_cache_size_is_the_largest_cache_that_fits) {
  for (const int64_t n :
       {int64_t{1}, int64_t{300}, int64_t{569}, int64_t{20000}}) {
    expect_most_cache_size_is_the_bound<float>(n);
    expect_most_cache_size_is_the_bound<double>(n);
  }
}

TEST(kernel_checks, the_cache_refusal_names_its_remedy) {
  try {
    require_cache<double>(overflowing_cache, cache_rows);
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "cache-size: 1e+06 MiB overflows the kernel cache's index for "
              "300 rows; pass at most 16383");
  }
}

constexpr double large_cache = 8200.0;
constexpr int64_t many = 50000;
constexpr int64_t some_rows = 1000;
constexpr double default_cache = 1024.0;
constexpr double vanishing_cache = 1e-50;

template <typename T>
bool tiled(double cache_size, predict_shape shape) {
  try {
    require_predict_tile<T>(cache_size, shape);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

TEST(kernel_checks, the_predict_tile_fits_an_int_index) {
  EXPECT_EQ(predict_tile_elements<float>(large_cache, {many, many}),
            int64_t{42991} * many);
  EXPECT_FALSE(tiled<float>(large_cache, {many, many}));
  EXPECT_TRUE(tiled<float>(large_cache, {some_rows, many}));
  EXPECT_EQ(predict_tile_elements<float>(vanishing_cache, {40, 20}), 20);
  EXPECT_EQ(predict_tile_elements<double>(1e39, {40, 20}), 800);
}

TEST(kernel_checks, the_default_cache_never_refuses_a_predict_tile) {
  for (const int64_t support :
       {int64_t{1}, int64_t{20}, int64_t{1000}, int64_t{4096}}) {
    for (const int64_t rows : {int64_t{1}, some_rows, int64_t{1} << 20,
                               int64_t{1} << 26, most_index}) {
      EXPECT_TRUE(tiled<float>(default_cache, {rows, support}))
          << rows << " " << support;
      EXPECT_TRUE(tiled<double>(default_cache, {rows, support}))
          << rows << " " << support;
    }
  }
}

TEST(kernel_checks, the_predict_tile_refusal_names_its_remedy) {
  try {
    require_predict_tile<float>(large_cache, {many, many});
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "X: the kernel tile for 50000 rows against 50000 support "
              "vectors overflows an int index; predict on at most 42949 rows "
              "at a time");
  }
}

bool positive_cache(double cache_size) {
  try {
    require_positive_cache(cache_size);
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

TEST(kernel_checks, predict_refuses_a_cache_size_that_is_not_positive) {
  for (const double cache_size : {-1.0, -1e300, 0.0, std::nan("")}) {
    EXPECT_FALSE(positive_cache(cache_size)) << cache_size;
  }
  EXPECT_TRUE(positive_cache(vanishing_cache));
}

}  // namespace
}  // namespace cumlrkt::svm

namespace cumlrkt::svm {
namespace {

constexpr int64_t any_row = 7;
constexpr double tying_ulps = 1.5;

template <typename T>
bool targets_accepted(double largest, double epsilon) {
  try {
    require_targets<T>({.largest_abs_y = largest, .epsilon = epsilon},
                       [](double) { return any_row; });
    return true;
  } catch (const logic_error&) {
    return false;
  }
}

template <typename T>
std::optional<double> refusal_bound(double largest, double epsilon) {
  std::optional<double> bound;
  try {
    require_targets<T>({.largest_abs_y = largest, .epsilon = epsilon},
                       [&](double b) {
                         bound = b;
                         return any_row;
                       });
  } catch (const logic_error&) {
    return bound;
  }
  return std::nullopt;
}

template <typename T>
void expect_target_bound() {
  const double most = most_kernel_value<T>;
  EXPECT_TRUE(targets_accepted<T>(most, 0.0));
  EXPECT_FALSE(targets_accepted<T>(above(most), 0.0));
  EXPECT_TRUE(targets_accepted<T>(most / 2, most / 2));
  EXPECT_FALSE(targets_accepted<T>(most / 2, (most / 2) + (most * 0x1p-40)));
  EXPECT_FALSE(targets_accepted<T>(inf, 0.0));
  EXPECT_FALSE(targets_accepted<T>(std::nan(""), 0.0));
}

TEST(kernel_checks, targets_and_epsilon_stay_within_the_kernel_value) {
  expect_target_bound<float>();
  expect_target_bound<double>();
}

TEST(kernel_checks, the_target_refusal_names_its_row_and_remedy) {
  constexpr double large_y = 3e38;
  constexpr double large_epsilon = 1e38;
  try {
    require_targets<float>(
        {.largest_abs_y = large_y, .epsilon = large_epsilon}, [](double most) {
          EXPECT_EQ(most, most_kernel_value<float> - large_epsilon);
          return int64_t{4};
        });
    FAIL() << "accepted";
  } catch (const logic_error& e) {
    EXPECT_EQ(std::string(e.what()),
              "y: element 4: |y| + epsilon can overflow float32; rescale y");
  }
}

TEST(kernel_checks, a_refused_target_lies_above_the_bound_its_row_search_uses) {
  const double most = most_kernel_value<double>;
  const double u = most - std::nextafter(most, 0.0);
  const double largest = most - u;
  const std::optional<double> bound =
      refusal_bound<double>(largest, tying_ulps * u);
  EXPECT_TRUE(!bound.has_value() || largest > *bound);
}

TEST(kernel_checks, the_initial_gap_is_the_span_less_twice_epsilon) {
  EXPECT_EQ(svr_initial_gap<double>({-1.0, 3.0}, 0.5), 3.0);
  EXPECT_EQ(svr_initial_gap<float>({-1.0, 3.0}, 0.5), 3.0);
  EXPECT_EQ(svr_initial_gap<double>({2.0, 2.0}, 0.0), 0.0);
  EXPECT_EQ(svr_initial_gap<double>({2.0, 2.0}, 0.25), -0.5);
  EXPECT_EQ(svr_initial_gap<float>({0.0, 1.0}, 1e-50), 1.0);
}

TEST(kernel_checks, the_initial_gap_rounds_in_t) {
  const double y_max = 1.0 + 0x1p-30;
  EXPECT_EQ(svr_initial_gap<double>({0.0, y_max}, 0.0), y_max);
  EXPECT_EQ(svr_initial_gap<float>({0.0, y_max}, 0.0), 1.0);
  const float e = 0.1F;
  const float expected = (-e - 0.0F) - (e - 1.0F);
  EXPECT_EQ(svr_initial_gap<float>({0.0, 1.0}, 0.1),
            static_cast<double>(expected));
  EXPECT_NE(svr_initial_gap<float>({0.0, 1.0}, 0.1), 1.0 - (2 * 0.1));
}

}  // namespace
}  // namespace cumlrkt::svm
