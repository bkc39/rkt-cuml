#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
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
constexpr int64_t forged_side = 46341;
constexpr double default_tol = 1e-3;
constexpr int64_t second_period = 5;
constexpr double constant_value = 1.5;
constexpr double steep_gamma = 1e30;
constexpr std::size_t row_2_column_1 = 5;
constexpr double faint_weight = 1e-45;
constexpr double small_C = 0.1;
constexpr double loose_tol = 3.0;
constexpr double heavy_weight = 1e10;
constexpr std::size_t heavy_row = 3;
constexpr double float_overflowing_C = 1e30;
constexpr double double_overflowing_C = 1e300;
constexpr double float_overflowing_gamma = 1e39;
constexpr int64_t tall_rows = int64_t{1} << 21;
constexpr int64_t duplicated_support = 2048;
constexpr double large_cache = 16384.0;

struct fit_case {
  std::vector<double> x;
  std::vector<int32_t> codes;
  std::optional<std::vector<double>> weight;
  int32_t kernel = CUML_SVM_KERNEL_RBF;
  int32_t gamma_mode = CUML_SVM_GAMMA_SCALE;
  double gamma = 0.0;
  double coef0 = 0.0;
  double C = 1.0;
  double tol = default_tol;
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

std::vector<int32_t> alternating() {
  std::vector<int32_t> codes;
  codes.reserve(static_cast<std::size_t>(rows));
  for (int64_t i = 0; i < rows; ++i) {
    codes.push_back(static_cast<int32_t>(i % 2));
  }
  return codes;
}

template <typename T>
std::vector<T> narrowed(const std::vector<double>& v) {
  return {v.begin(), v.end()};
}

template <typename T>
std::string fitted(const resources& res, const fit_case& c) {
  const filled<T> x(res, narrowed<T>(c.x), {rows, c.columns});
  const filled<int32_t> codes(res, c.codes, {rows});
  std::optional<filled<T>> w;
  if (c.weight) {
    w.emplace(res, narrowed<T>(*c.weight), std::vector<int64_t>{rows});
  }
  record out(res);
  double gamma = 0.0;
  int32_t n_iter = 0;
  int32_t negative = 0;
  int32_t positive = 0;
  int32_t empty = 2;
  const int status = cuml_svm_svc_fit(
      res.handle, x.view(), codes.view(), w ? w->view() : nullptr, &out.r,
      c.kernel, 3, c.gamma_mode, c.gamma, c.coef0, c.C, c.tol, 1024.0, -1, 1000,
      &gamma, &n_iter, &negative, &positive, &empty);
  if (status != RR_OK || empty >= 0) {
    expect_untouched(out);
  }
  if (status == RR_OK && empty >= 0) {
    return "empty class " + std::to_string(empty);
  }
  return outcome(status);
}

fit_case base() {
  return {grid(), alternating(), std::nullopt};
}

fit_case with_x(double v, std::size_t at) {
  fit_case c = base();
  c.x[at] = v;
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
};

fit_case with_settings(const settings& s) {
  fit_case c = base();
  c.C = s.C;
  c.tol = s.tol;
  c.coef0 = s.coef0;
  return c;
}

fit_case scaled_x(double by) {
  fit_case c = base();
  for (double& v : c.x) {
    v *= by;
  }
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
  std::vector<double> lopsided = ones;
  std::vector<double> unweighted_first = ones;
  for (int64_t i = 0; i < rows; i += 2) {
    lopsided[i + 1] = 0.0;
    unweighted_first[i] = 0.0;
  }
  std::vector<double> undefined = ones;
  undefined[0] = nan;
  fit_case bad_code = base();
  bad_code.codes[0] = 2;
  fit_case constant = base();
  constant.x.assign(rows * cols, constant_value);
  fit_case wide = base();
  wide.gamma_mode = CUML_SVM_GAMMA_NUMBER;
  wide.gamma = steep_gamma;
  fit_case unbounded_gamma = base();
  unbounded_gamma.gamma_mode = CUML_SVM_GAMMA_NUMBER;
  unbounded_gamma.gamma = inf;
  return {
      {with_settings({.C = inf}), "C: expected a positive value finite in"},
      {with_settings({.C = 0.0}), "C: expected a positive value finite in"},
      {with_settings({.tol = 0.0}), "tol: expected a positive value finite in"},
      {with_settings({.coef0 = nan}), "coef0: expected a value finite in"},
      {unbounded_gamma, "gamma: expected a value finite in"},
      {bad_code, "y: row 0: expected a class code 0 or 1"},
      {with_weight(undefined), "sample-weight: row 0: expected a finite value"},
      {with_weight(negative), "sample-weight: negative weight -1 at row 3"},
      {with_weight(lopsided), "empty class 1"},
      {with_weight(unweighted_first), "empty class 0"},
      {with_weight(std::vector<double>(rows, 0.0)), "empty class 0"},
      {with_x(nan, row_2_column_1),
       "X: row 2, column 1: expected a finite value"},
      {constant, "gamma 'scale: X has zero variance; pass a numeric #:gamma"},
      {wide, "the kernel can overflow (bound "},
  };
}

template <typename T>
void expect_refused_before_the_fit() {
  const allocation_meter meter;
  const resources res;
  for (const refusal& r : refusals()) {
    const int64_t before = meter.peak();
    const std::string got = fitted<T>(res, r.c);
    EXPECT_EQ(got.rfind(r.prefix, 0), 0U) << got;
    EXPECT_LT(meter.peak() - before, quiet_peak) << r.prefix;
  }
}

TEST(svc_refusal, F_refusals_come_before_the_fit_float) {
  CUMLRKT_REQUIRE_GPU();
  expect_refused_before_the_fit<float>();
}

TEST(svc_refusal, F_refusals_come_before_the_fit_double) {
  CUMLRKT_REQUIRE_GPU();
  expect_refused_before_the_fit<double>();
}

TEST(svc_refusal, F_float32_refuses_what_narrows_to_zero_or_infinity) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(fitted<float>(res, with_settings({.C = 1e39})),
            "C: expected a positive value finite in float32, got 1e+39");
  EXPECT_EQ(fitted<float>(res, with_settings({.C = 1e-50})),
            "C: expected a positive value finite in float32, got 1e-50");
  EXPECT_EQ(fitted<float>(res, with_settings({.coef0 = 1e39})),
            "coef0: expected a value finite in float32, got 1e+39");
  const std::string got = fitted<float>(res, scaled_x(1e-20));
  EXPECT_EQ(got.rfind("gamma: expected a value finite in float32, got ", 0), 0U)
      << got;
}

TEST(svc_refusal, F_float64_keeps_what_float32_cannot_hold) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(fitted<double>(res, with_settings({.C = 1e39})), "accepted");
  EXPECT_EQ(fitted<double>(res, scaled_x(1e-20)), "accepted");
}

TEST(svc_refusal, F_a_class_whose_penalties_narrow_to_zero_is_empty) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  std::vector<double> faint(rows, 1.0);
  for (int64_t i = 1; i < rows; i += 2) {
    faint[i] = faint_weight;
  }
  fit_case c = with_weight(faint);
  c.C = small_C;
  EXPECT_EQ(fitted<float>(res, c), "empty class 1");
  EXPECT_EQ(fitted<double>(res, c), "accepted");
}

TEST(svc_refusal, F_a_penalty_that_overflows_is_refused_for_every_kernel) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  std::vector<double> heavy(rows, 1.0);
  heavy[heavy_row] = heavy_weight;
  for (const int32_t kernel : {CUML_SVM_KERNEL_LINEAR, CUML_SVM_KERNEL_POLY,
                               CUML_SVM_KERNEL_RBF, CUML_SVM_KERNEL_SIGMOID}) {
    fit_case c = with_weight(heavy);
    c.kernel = kernel;
    c.C = float_overflowing_C;
    EXPECT_EQ(fitted<float>(res, c),
              "sample-weight: row 3: C*w overflows float32; lower #:C or "
              "rescale the weights")
        << kernel;
    c.C = double_overflowing_C;
    EXPECT_EQ(fitted<double>(res, c),
              "sample-weight: row 3: C*w overflows float64; lower #:C or "
              "rescale the weights")
        << kernel;
  }
}

TEST(svc_refusal, F_an_overlong_row_is_refused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::string got = fitted<float>(res, with_x(1e19, 2));
  EXPECT_EQ(got.rfind("X: row 1: expected a squared norm of at most", 0), 0U)
      << got;
  EXPECT_NE(got.find("; rescale X"), std::string::npos) << got;
}

TEST(svc_refusal, F_an_index_overflow_is_refused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, narrowed<float>(grid()), {rows, cols});
  const filled<int32_t> codes(res, alternating(), {rows});
  const rr_view forged = shaped(*x.view(), {forged_side, forged_side});
  record out(res);
  double gamma = 0.0;
  int32_t n_iter = 0;
  int32_t negative = 0;
  int32_t positive = 0;
  int32_t empty = 2;
  const int status = cuml_svm_svc_fit(
      res.handle, &forged, codes.view(), nullptr, &out.r, CUML_SVM_KERNEL_RBF,
      3, CUML_SVM_GAMMA_SCALE, 0.0, 0.0, 1.0, 1e-3, 1024.0, -1, 1000, &gamma,
      &n_iter, &negative, &positive, &empty);
  expect_untouched(out);
  EXPECT_EQ(outcome(status),
            "X: 46341x46341 elements do not fit the index type");
}

TEST(svc_refusal, V0c_a_fit_without_support_vectors_is_refused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_case loose = base();
  loose.tol = loose_tol;
  EXPECT_EQ(fitted<double>(res, loose),
            "the fit has no support vectors; lower #:tol or raise #:max-iter");
  EXPECT_EQ(fitted<double>(res, base()), "accepted");
  EXPECT_EQ(fitted<double>(res, with_weight(std::vector<double>(rows, 1.0))),
            "accepted");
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

fit_case gram_scaled(double by) {
  fit_case c = gram();
  for (double& v : c.x) {
    v *= by;
  }
  return c;
}

constexpr double asymmetric_value = 2.5;
constexpr double mirrored_value = 1.5;
constexpr double float_overflowing_scale = 1e36;
constexpr double double_overflowing_scale = 1e306;

std::vector<refusal> precomputed_refusals() {
  fit_case narrow = base();
  narrow.kernel = CUML_SVM_KERNEL_PRECOMPUTED;
  fit_case unknown = gram();
  unknown.kernel = CUML_SVM_KERNEL_PRECOMPUTED + 1;
  fit_case one_class = gram_at(0, 1, nan);
  one_class.codes[1] = 2;
  fit_case asymmetric = gram_at(0, 1, asymmetric_value);
  asymmetric.x[rows] = mirrored_value;
  return {
      {unknown, "kernel: expected a code from 0 to 4"},
      {narrow, "X: expected a square kernel matrix, got 8x2"},
      {one_class, "y: row 1: expected a class code 0 or 1"},
      {gram_at(0, 1, nan), "X: row 0, column 1: expected a finite value"},
      {asymmetric,
       "X: element (0, 1) is 2.5 but element (1, 0) is 1.5; a kernel matrix "
       "must be symmetric"},
  };
}

template <typename T>
void expect_precomputed_refused_before_the_fit() {
  const allocation_meter meter;
  const resources res;
  for (const refusal& r : precomputed_refusals()) {
    const int64_t before = meter.peak();
    const std::string got = fitted<T>(res, r.c);
    EXPECT_EQ(got.rfind(r.prefix, 0), 0U) << got;
    EXPECT_LT(meter.peak() - before, quiet_peak) << r.prefix;
  }
  EXPECT_EQ(fitted<T>(res, gram()), "accepted");
}

TEST(svc_refusal, F_precomputed_refusals_come_before_the_fit_float) {
  CUMLRKT_REQUIRE_GPU();
  expect_precomputed_refused_before_the_fit<float>();
}

TEST(svc_refusal, F_precomputed_refusals_come_before_the_fit_double) {
  CUMLRKT_REQUIRE_GPU();
  expect_precomputed_refused_before_the_fit<double>();
}

TEST(svc_refusal, F_a_kernel_matrix_that_can_overflow_is_refused) {
  CUMLRKT_REQUIRE_GPU();
  const allocation_meter meter;
  const resources res;
  const int64_t before = meter.peak();
  std::string got = fitted<float>(res, gram_scaled(float_overflowing_scale));
  EXPECT_EQ(got.rfind("X: the kernel matrix can overflow float32 (bound ", 0),
            0U)
      << got;
  EXPECT_NE(got.find("); rescale X or lower #:C"), std::string::npos) << got;
  got = fitted<double>(res, gram_scaled(double_overflowing_scale));
  EXPECT_EQ(got.rfind("X: the kernel matrix can overflow float64 (bound ", 0),
            0U)
      << got;
  fit_case both = gram_scaled(float_overflowing_scale);
  both.x[1] = asymmetric_value;
  got = fitted<float>(res, both);
  EXPECT_EQ(got.rfind("X: element (0, 1) is 2.5 but element (1, 0) is ", 0), 0U)
      << got;
  EXPECT_LT(meter.peak() - before, quiet_peak);
}

template <typename T>
std::string applied(const resources& res, int32_t kernel, bool with_sv,
                    bool with_support, double gamma = 1.0) {
  const filled<T> x(res, narrowed<T>(grid()), {rows, cols});
  const filled<T> sv(res, std::vector<T>{T{1}, T{2}}, {1, cols});
  const filled<int32_t> support(res, std::vector<int32_t>{0}, {1});
  const filled<T> dual(res, std::vector<T>{T{1}}, {1, 1});
  const filled<T> intercept(res, std::vector<T>{T{0}}, {1});
  record out(res);
  const int status = cuml_svm_apply(
      res.handle, x.view(), with_sv ? sv.view() : nullptr,
      with_support ? support.view() : nullptr, dual.view(), intercept.view(),
      nullptr, &out.r, kernel, 3, gamma, 0.0, 1024.0, CUML_SVM_APPLY_DECISION);
  if (status != RR_OK) {
    expect_untouched(out);
  }
  return outcome(status);
}

TEST(svc_refusal, F_apply_takes_support_vectors_or_support_by_kernel) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(applied<float>(res, CUML_SVM_KERNEL_PRECOMPUTED, true, true),
            "support-vectors: expected none for kernel 4");
  EXPECT_EQ(applied<double>(res, CUML_SVM_KERNEL_RBF, true, true),
            "support: expected none for kernel 0..3");
  EXPECT_EQ(applied<float>(res, CUML_SVM_KERNEL_RBF, true, false), "accepted");
  EXPECT_EQ(applied<double>(res, CUML_SVM_KERNEL_PRECOMPUTED, false, true),
            "accepted");
  EXPECT_EQ(applied<float>(res, CUML_SVM_KERNEL_PRECOMPUTED + 1, false, true),
            "kernel: expected a code from 0 to 4");
}

TEST(svc_refusal, F_apply_ignores_gamma_for_kernel_4) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(applied<float>(res, CUML_SVM_KERNEL_PRECOMPUTED, false, true,
                           float_overflowing_gamma),
            "accepted");
  EXPECT_EQ(applied<float>(res, CUML_SVM_KERNEL_RBF, true, false,
                           float_overflowing_gamma),
            "gamma: expected a value finite in float32, got 1e+39");
}

std::string applied_with_support(const resources& res, int32_t outside) {
  const filled<float> x(res, narrowed<float>(grid()), {rows, cols});
  const filled<int32_t> support(res, std::vector<int32_t>{0, outside}, {2});
  const filled<float> dual(res, std::vector<float>{1.0F, -1.0F}, {1, 2});
  const filled<float> intercept(res, std::vector<float>{0.0F}, {1});
  record out(res);
  const int status = cuml_svm_apply(
      res.handle, x.view(), nullptr, support.view(), dual.view(),
      intercept.view(), nullptr, &out.r, CUML_SVM_KERNEL_PRECOMPUTED, 3, 0.0,
      0.0, 1024.0, CUML_SVM_APPLY_DECISION);
  expect_untouched(out);
  return outcome(status);
}

TEST(svc_refusal, F_apply_refuses_a_support_index_outside_the_kernel_rows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(applied_with_support(res, cols),
            "support: element 1: expected an index below 2, got 2");
  EXPECT_EQ(applied_with_support(res, -1),
            "support: element 1: expected an index below 2, got -1");
}

TEST(svc_refusal, F_apply_refuses_an_index_overflow_for_every_kernel) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, narrowed<float>(grid()), {rows, cols});
  const filled<float> sv(res, std::vector<float>{1.0F, 2.0F}, {1, cols});
  const filled<int32_t> support(res, std::vector<int32_t>{0}, {1});
  const filled<float> dual(res, std::vector<float>{1.0F}, {1, 1});
  const filled<float> intercept(res, std::vector<float>{0.0F}, {1});
  const rr_view forged = shaped(*x.view(), {forged_side, forged_side});
  for (const int32_t kernel :
       {CUML_SVM_KERNEL_RBF, CUML_SVM_KERNEL_PRECOMPUTED}) {
    const bool precomputed = kernel == CUML_SVM_KERNEL_PRECOMPUTED;
    record out(res);
    const int status = cuml_svm_apply(
        res.handle, &forged, precomputed ? nullptr : sv.view(),
        precomputed ? support.view() : nullptr, dual.view(), intercept.view(),
        nullptr, &out.r, kernel, 3, 1.0, 0.0, 1024.0, CUML_SVM_APPLY_DECISION);
    expect_untouched(out);
    EXPECT_EQ(outcome(status),
              "X: 46341x46341 elements do not fit the index type")
        << kernel;
  }
}

TEST(svc_refusal, F_apply_refuses_a_kernel_4_tile_over_duplicated_support) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, narrowed<float>(grid()), {rows, cols});
  const filled<int32_t> support(res, std::vector<int32_t>{0}, {1});
  const filled<float> dual(res, std::vector<float>{1.0F}, {1, 1});
  const filled<float> intercept(res, std::vector<float>{0.0F}, {1});
  const rr_view tall = shaped(*x.view(), {tall_rows, 1});
  const rr_view repeated = shaped(*support.view(), {duplicated_support});
  const rr_view wide = shaped(*dual.view(), {1, duplicated_support});
  record out(res);
  const int status = cuml_svm_apply(res.handle, &tall, nullptr, &repeated,
                                    &wide, intercept.view(), nullptr, &out.r,
                                    CUML_SVM_KERNEL_PRECOMPUTED, 3, 0.0, 0.0,
                                    large_cache, CUML_SVM_APPLY_DECISION);
  expect_untouched(out);
  EXPECT_EQ(outcome(status),
            "X: the kernel tile for 2097152 rows against 2048 support vectors "
            "overflows an int index; predict on at most 1048575 rows at a "
            "time");
}

}  // namespace
}  // namespace cumlrkt::test
