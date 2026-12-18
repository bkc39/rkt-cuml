#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cumlrkt/svm.h"
#include "raftrkt/c_api.h"
#include "svm_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t rows = 8;
constexpr int64_t cols = 2;
constexpr int64_t quiet_peak = int64_t{64} << 10;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double default_tol = 1e-3;
constexpr double default_epsilon = 0.1;
constexpr int64_t second_period = 5;
constexpr double constant_value = 1.5;
constexpr double steep_gamma = 1e30;
constexpr std::size_t row_2_column_1 = 5;
constexpr double target_step = 0.5;
constexpr double float_large_target = 3e38;
constexpr double float_large_epsilon = 1e38;
constexpr double double_large_target = 1e308;
constexpr std::size_t large_row = 2;
constexpr double heavy_weight = 1e10;
constexpr std::size_t heavy_row = 3;
constexpr double float_overflowing_C = 1e30;
constexpr double double_overflowing_C = 1e300;
constexpr double tying_ulps = 1.5;

struct fit_case {
  std::vector<double> x;
  std::vector<double> y;
  std::optional<std::vector<double>> weight;
  int32_t gamma_mode = CUML_SVM_GAMMA_SCALE;
  double gamma = 0.0;
  double coef0 = 0.0;
  double C = 1.0;
  double tol = default_tol;
  double epsilon = default_epsilon;
  int32_t kernel = CUML_SVM_KERNEL_RBF;
  int64_t columns = cols;
};

std::vector<double> grid() {
  std::vector<double> x;
  x.reserve(static_cast<std::size_t>(rows * cols));
  for (int64_t i = 0; i < rows; ++i) {
    x.push_back(static_cast<double>(i % 4));
    x.push_back(static_cast<double>((i * 3) % second_period));
  }
  return x;
}

std::vector<double> ramp() {
  std::vector<double> y;
  y.reserve(static_cast<std::size_t>(rows));
  for (int64_t i = 0; i < rows; ++i) {
    y.push_back(target_step * static_cast<double>(i));
  }
  return y;
}

template <typename T>
std::vector<T> narrowed(const std::vector<double>& v) {
  return {v.begin(), v.end()};
}

template <typename T>
std::string fitted(const resources& res, const fit_case& c) {
  const filled<T> x(res, narrowed<T>(c.x), {rows, c.columns});
  const filled<T> y(res, narrowed<T>(c.y), {rows});
  std::optional<filled<T>> w;
  if (c.weight) {
    w.emplace(res, narrowed<T>(*c.weight), std::vector<int64_t>{rows});
  }
  record out(res);
  double gamma = 0.0;
  int32_t n_iter = 0;
  int32_t n_support = 0;
  const int status = cuml_svm_svr_fit(
      res.handle, x.view(), y.view(), w ? w->view() : nullptr, &out.r, c.kernel,
      3, c.gamma_mode, c.gamma, c.coef0, c.C, c.tol, c.epsilon, 1024.0, -1,
      1000, &gamma, &n_iter, &n_support);
  if (status != RR_OK) {
    expect_untouched(out);
  }
  return outcome(status);
}

fit_case base() {
  return {grid(), ramp(), std::nullopt};
}

fit_case with_y(double v, std::size_t at) {
  fit_case c = base();
  c.y[at] = v;
  return c;
}

fit_case with_weight(std::vector<double> w) {
  fit_case c = base();
  c.weight = std::move(w);
  return c;
}

struct settings {
  double C = 1.0;
  double tol = default_tol;
  double coef0 = 0.0;
  double epsilon = default_epsilon;
};

fit_case with_settings(const settings& s) {
  fit_case c = base();
  c.C = s.C;
  c.tol = s.tol;
  c.coef0 = s.coef0;
  c.epsilon = s.epsilon;
  return c;
}

struct refusal {
  fit_case c;
  std::string prefix;
};

std::vector<refusal> refusals() {
  std::vector<double> ones(rows, 1.0);
  std::vector<double> negative = ones;
  negative[3] = -1.0;
  std::vector<double> undefined = ones;
  undefined[0] = nan;
  fit_case nan_x = base();
  nan_x.x[row_2_column_1] = nan;
  fit_case constant_x = base();
  constant_x.x.assign(rows * cols, constant_value);
  fit_case wide = base();
  wide.gamma_mode = CUML_SVM_GAMMA_NUMBER;
  wide.gamma = steep_gamma;
  fit_case constant_y = base();
  constant_y.y.assign(rows, constant_value);
  constexpr double broad_epsilon = 2.0;
  fit_case broad_tube = with_settings({.epsilon = broad_epsilon});
  return {
      {with_settings({.C = inf}), "C: expected a positive value finite in"},
      {with_settings({.C = 0.0}), "C: expected a positive value finite in"},
      {with_settings({.tol = 0.0}), "tol: expected a positive value finite in"},
      {with_settings({.coef0 = nan}), "coef0: expected a value finite in"},
      {with_settings({.epsilon = -default_epsilon}),
       "epsilon: expected a value finite in"},
      {with_settings({.epsilon = nan}), "epsilon: expected a value finite in"},
      {with_settings({.epsilon = inf}), "epsilon: expected a value finite in"},
      {with_y(nan, 0), "y: element 0: expected a finite value"},
      {with_y(-inf, 4), "y: element 4: expected a finite value"},
      {with_weight(undefined), "sample-weight: row 0: expected a finite value"},
      {with_weight(negative), "sample-weight: negative weight -1 at row 3"},
      {with_weight(std::vector<double>(rows, 0.0)),
       "sample-weight: no row has positive weight"},
      {nan_x, "X: row 2, column 1: expected a finite value"},
      {constant_x, "gamma 'scale: X has zero variance; pass a numeric #:gamma"},
      {wide, "the kernel can overflow (bound "},
      {constant_y, "y: the targets of positive weight span less than"},
      {broad_tube, "y: the targets of positive weight span less than"},
  };
}

template <typename T>
void expect_refused_before_the_fit() {
  const allocation_meter meter;
  const resources res;
  EXPECT_EQ(fitted<T>(res, base()), "accepted");
  for (const refusal& r : refusals()) {
    const int64_t before = meter.peak();
    const std::string got = fitted<T>(res, r.c);
    EXPECT_EQ(got.rfind(r.prefix, 0), 0U) << got;
    EXPECT_LT(meter.peak() - before, quiet_peak) << r.prefix;
  }
}

TEST(svr_refusal, F_refusals_come_before_the_fit_float) {
  CUMLRKT_REQUIRE_GPU();
  expect_refused_before_the_fit<float>();
}

TEST(svr_refusal, F_refusals_come_before_the_fit_double) {
  CUMLRKT_REQUIRE_GPU();
  expect_refused_before_the_fit<double>();
}

TEST(svr_refusal, F_targets_near_the_range_are_refused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(fitted<float>(res, with_y(float_large_target, large_row)),
            "y: element 2: |y| + epsilon can overflow float32; rescale y");
  fit_case wide = base();
  wide.epsilon = float_large_epsilon;
  EXPECT_EQ(fitted<float>(res, wide),
            "y: element 0: |y| + epsilon can overflow float32; rescale y");
  EXPECT_EQ(fitted<double>(res, with_y(double_large_target, large_row)),
            "y: element 2: |y| + epsilon can overflow float64; rescale y");
}

TEST(svr_refusal, F_a_target_refusal_names_a_real_row) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const double most = std::numeric_limits<double>::max() / 4;
  const double u = most - std::nextafter(most, 0.0);
  fit_case c = with_y(most - u, large_row);
  c.epsilon = tying_ulps * u;
  EXPECT_EQ(fitted<double>(res, c), "accepted");
  c.y[large_row] = most;
  EXPECT_EQ(fitted<double>(res, c),
            "y: element 2: |y| + epsilon can overflow float64; rescale y");
}

TEST(svr_refusal, F_a_penalty_that_overflows_is_refused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  std::vector<double> heavy(rows, 1.0);
  heavy[heavy_row] = heavy_weight;
  fit_case c = with_weight(heavy);
  c.C = float_overflowing_C;
  EXPECT_EQ(fitted<float>(res, c),
            "sample-weight: row 3: C*w overflows float32; lower #:C or "
            "rescale the weights");
  c.C = double_overflowing_C;
  EXPECT_EQ(fitted<double>(res, c),
            "sample-weight: row 3: C*w overflows float64; lower #:C or "
            "rescale the weights");
}

TEST(svr_refusal, F_float32_refuses_an_epsilon_that_narrows_to_infinity) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(fitted<float>(res, with_settings({.epsilon = 1e39})),
            "epsilon: expected a value finite in float32, got 1e+39");
  EXPECT_EQ(fitted<float>(res, with_settings({.epsilon = 0.0})), "accepted");
}

TEST(svr_refusal, F_a_zero_weight_extreme_is_left_out_of_the_span) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  std::vector<double> w(rows, 1.0);
  w[rows - 1] = 0.0;
  fit_case c = with_weight(w);
  c.epsilon = (target_step * static_cast<double>(rows - 2) / 2) + default_tol;
  EXPECT_EQ(fitted<double>(res, c).rfind(
                "y: the targets of positive weight span less than", 0),
            0U);
  c.weight = std::nullopt;
  EXPECT_EQ(fitted<double>(res, c), "accepted");
}

fit_case gram() {
  const std::vector<double> x = grid();
  fit_case c = base();
  c.kernel = CUML_SVM_KERNEL_PRECOMPUTED;
  c.columns = rows;
  c.x.assign(static_cast<std::size_t>(rows * rows), 0.0);
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < rows; ++j) {
      double s = 0.0;
      for (int64_t k = 0; k < cols; ++k) {
        s += x[(i * cols) + k] * x[(j * cols) + k];
      }
      c.x[(i * rows) + j] = s;
    }
  }
  return c;
}

fit_case gram_at(int64_t i, int64_t j, double v) {
  fit_case c = gram();
  c.x[(i * rows) + j] = v;
  return c;
}

constexpr double asymmetric_value = 2.5;
constexpr double mirrored_value = 1.5;
constexpr double float_overflowing_scale = 1e36;
constexpr double wide_epsilon = 100.0;

std::vector<std::pair<fit_case, std::string>> precomputed_refusals() {
  fit_case narrow = base();
  narrow.kernel = CUML_SVM_KERNEL_PRECOMPUTED;
  fit_case undefined_y = gram_at(0, 1, nan);
  undefined_y.y[0] = nan;
  fit_case asymmetric = gram_at(0, 1, asymmetric_value);
  asymmetric.x[rows] = mirrored_value;
  fit_case asymmetric_large_y = asymmetric;
  asymmetric_large_y.y[large_row] = float_large_target;
  fit_case large_y = gram();
  large_y.y[large_row] = float_large_target;
  fit_case wide = gram();
  wide.epsilon = wide_epsilon;
  return {
      {narrow, "X: expected a square kernel matrix, got 8x2"},
      {undefined_y, "y: element 0: expected a finite value"},
      {gram_at(0, 1, nan), "X: row 0, column 1: expected a finite value"},
      {asymmetric,
       "X: element (0, 1) is 2.5 but element (1, 0) is 1.5; a kernel matrix "
       "must be symmetric"},
      {asymmetric_large_y, "X: element (0, 1) is 2.5"},
      {large_y, "y: element 2: |y| + epsilon can overflow float32"},
      {wide, "y: the targets of positive weight span less than"},
  };
}

TEST(svr_refusal, F_precomputed_refusals_come_before_the_fit) {
  CUMLRKT_REQUIRE_GPU();
  const allocation_meter meter;
  const resources res;
  for (const auto& [c, prefix] : precomputed_refusals()) {
    const int64_t before = meter.peak();
    const std::string got = fitted<float>(res, c);
    EXPECT_EQ(got.rfind(prefix, 0), 0U) << got;
    EXPECT_LT(meter.peak() - before, quiet_peak) << prefix;
  }
}

TEST(svr_refusal, F_precomputed_overflow_is_refused_and_order_one_accepted) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_case scaled = gram();
  for (double& v : scaled.x) {
    v *= float_overflowing_scale;
  }
  const std::string got = fitted<float>(res, scaled);
  EXPECT_EQ(got.rfind("X: the kernel matrix can overflow float32 (bound ", 0),
            0U)
      << got;
  EXPECT_EQ(fitted<float>(res, gram()), "accepted");
  EXPECT_EQ(fitted<double>(res, gram()), "accepted");
}

}  // namespace
}  // namespace cumlrkt::test
