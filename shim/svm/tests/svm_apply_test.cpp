#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cumlrkt/svm.h"
#include "raftrkt/c_api.h"
#include "svm_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t rows = 8;
constexpr int64_t cols = 2;
constexpr int64_t forged_side = 46341;
constexpr double float_overflowing_gamma = 1e39;
constexpr int64_t tall_rows = int64_t{1} << 21;
constexpr int64_t duplicated_support = 2048;
constexpr double large_cache = 16384.0;
constexpr int64_t point_period = 5;

template <typename T>
std::vector<T> points() {
  std::vector<T> x;
  x.reserve(static_cast<std::size_t>(rows * cols));
  for (int64_t i = 0; i < rows * cols; ++i) {
    x.push_back(static_cast<T>(i % point_period));
  }
  return x;
}

template <typename T>
std::string applied(const resources& res, int32_t kernel, bool with_sv,
                    bool with_support, double gamma = 1.0) {
  const filled<T> x(res, points<T>(), {rows, cols});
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

TEST(svm_apply, F_takes_support_vectors_or_support_by_kernel) {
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

TEST(svm_apply, F_ignores_gamma_for_kernel_4) {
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
  const filled<float> x(res, points<float>(), {rows, cols});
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

TEST(svm_apply, F_refuses_a_support_index_outside_the_kernel_rows) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(applied_with_support(res, cols),
            "support: element 1: expected an index below 2, got 2");
  EXPECT_EQ(applied_with_support(res, -1),
            "support: element 1: expected an index below 2, got -1");
}

TEST(svm_apply, F_refuses_an_index_overflow_for_every_kernel) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, points<float>(), {rows, cols});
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

TEST(svm_apply, F_refuses_a_kernel_4_tile_over_duplicated_support) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, points<float>(), {rows, cols});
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
