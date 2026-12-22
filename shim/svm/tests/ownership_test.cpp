#include <cuda_runtime_api.h>
#include <cuml/svm/svm_model.h>
#include <cuml/svm/svm_parameter.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuml/common/logger.hpp>
#include <cuml/matrix/kernel_params.hpp>
#include <cuml/svm/svc.hpp>
#include <cuml/svm/svr.hpp>
#include <optional>
#include <raft/core/handle.hpp>
#include <random>
#include <rmm/device_uvector.hpp>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cumlrkt/support.hpp"
#include "cumlrkt/transpose.hpp"
#include "svm_fixture.hpp"
#include "svm_model.hpp"

namespace cumlrkt::test {
namespace {

using cumlrkt::svm::copy_out;
using cumlrkt::svm::model_guard;
using cumlrkt::svm::rebuilt;

constexpr double predict_cache_mib = 1024.0;
constexpr double kernel_coef0 = 0.5;

template <typename T>
std::vector<T> predicted(const raft::handle_t& h, T* columns, int n, int d,
                         ML::matrix::KernelParams& k,
                         const ML::SVM::SvmModel<T>& m, bool labels) {
  rmm::device_uvector<T> out(static_cast<std::size_t>(n), stream_of(h));
  ML::SVM::svcPredict(h, columns, n, d, k, m, out.data(),
                      static_cast<T>(predict_cache_mib), labels);
  return on_host(out.data(), out.size(), h);
}

template <typename T>
void expect_rebuilt_bitwise(int kernel, int n, int d) {
  const raft::handle_t h;
  problem<T> p = blobs<T>(n, d, static_cast<unsigned>(n + d + kernel));
  auto x = on_device(p.columns, h);
  auto y = on_device(p.labels, h);
  ML::matrix::KernelParams k{static_cast<ML::matrix::KernelType>(kernel), 3,
                             1.0 / d, kernel_coef0};
  const ML::SVM::SvmParameter param = defaults();
  std::vector<T> decisions;
  std::vector<T> labels;
  std::vector<T> unique;
  std::optional<cumlrkt::svm::svm_parts<T>> kept;
  {
    ML::SVM::SvmModel<T> model{};
    model.support_matrix.nnz = -1;
    const model_guard<T> guard{h, model};
    ML::SVM::svcFit(h, x.data(), n, d, y.data(), param, k, model,
                    static_cast<const T*>(nullptr));
    settle(h);
    decisions = predicted(h, x.data(), n, d, k, model, false);
    labels = predicted(h, x.data(), n, d, k, model, true);
    unique = on_host(model.unique_labels, 2, h);
    kept.emplace(copy_out(h, model));
  }
  cumlrkt::svm::svm_parts<T>& parts = *kept;
  const int ns = static_cast<int>(parts.n_support);
  ASSERT_GT(ns, 0);
  rmm::device_uvector<T> columns(static_cast<std::size_t>(ns) * d,
                                 stream_of(h));
  to_columns(h, parts.support_vectors.data(), ns, d,
             static_cast<const T*>(nullptr), columns.data(), 0);
  const T b = on_host(parts.intercept.data(), 1, h)[0];
  ML::SVM::SvmModel<T> again = rebuilt<T>({.n_support = ns,
                                           .n_cols = d,
                                           .b = b,
                                           .dual = parts.dual.data(),
                                           .support_columns = columns.data()});
  EXPECT_TRUE(
      bitwise(predicted(h, x.data(), n, d, k, again, false), decisions));
  auto classes = on_device(unique, h);
  again.n_classes = 2;
  again.unique_labels = classes.data();
  EXPECT_TRUE(bitwise(predicted(h, x.data(), n, d, k, again, true), labels));
  EXPECT_EQ(parts.n_negative + parts.n_positive, ns);
}

class ownership : public ::testing::TestWithParam<std::tuple<int, bool, bool>> {
};

constexpr int small_rows = 200;
constexpr int small_cols = 4;
constexpr int large_rows = 3000;
constexpr int large_cols = 12;

TEST_P(ownership, O1_rebuilt_predicts_bitwise) {
  CUMLRKT_REQUIRE_GPU();
  const auto [kernel, wide, large] = GetParam();
  const int n = large ? large_rows : small_rows;
  const int d = large ? large_cols : small_cols;
  if (wide) {
    expect_rebuilt_bitwise<double>(kernel, n, d);
  } else {
    expect_rebuilt_bitwise<float>(kernel, n, d);
  }
}

INSTANTIATE_TEST_SUITE_P(svc, ownership,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3),
                                            ::testing::Bool(),
                                            ::testing::Bool()),
                         [](const auto& info) {
                           return std::string("kernel") +
                                  std::to_string(std::get<0>(info.param)) +
                                  (std::get<1>(info.param) ? "_f64" : "_f32") +
                                  (std::get<2>(info.param) ? "_large"
                                                           : "_small");
                         });

template <typename T>
void expect_svr_rebuilt_bitwise(int kernel, int n, int d) {
  const raft::handle_t h;
  problem<T> p = regression<T>(n, d, static_cast<unsigned>(n + d + kernel));
  auto x = on_device(p.columns, h);
  auto y = on_device(p.labels, h);
  ML::matrix::KernelParams k{static_cast<ML::matrix::KernelType>(kernel), 3,
                             1.0 / d, kernel_coef0};
  const ML::SVM::SvmParameter param = svr_defaults();
  std::vector<T> predictions;
  std::optional<cumlrkt::svm::svm_parts<T>> kept;
  {
    ML::SVM::SvmModel<T> model{};
    model.support_matrix.nnz = -1;
    const model_guard<T> guard{h, model};
    ML::SVM::svrFit(h, x.data(), n, d, y.data(), param, k, model,
                    static_cast<const T*>(nullptr));
    settle(h);
    EXPECT_EQ(model.n_classes, 0);
    EXPECT_EQ(model.unique_labels, nullptr);
    predictions = predicted(h, x.data(), n, d, k, model, false);
    kept.emplace(copy_out(h, model));
  }
  cumlrkt::svm::svm_parts<T>& parts = *kept;
  const int ns = static_cast<int>(parts.n_support);
  ASSERT_GT(ns, 0);
  rmm::device_uvector<T> columns(static_cast<std::size_t>(ns) * d,
                                 stream_of(h));
  to_columns(h, parts.support_vectors.data(), ns, d,
             static_cast<const T*>(nullptr), columns.data(), 0);
  const T b = on_host(parts.intercept.data(), 1, h)[0];
  const ML::SVM::SvmModel<T> again =
      rebuilt<T>({.n_support = ns,
                  .n_cols = d,
                  .b = b,
                  .dual = parts.dual.data(),
                  .support_columns = columns.data()});
  EXPECT_TRUE(
      bitwise(predicted(h, x.data(), n, d, k, again, false), predictions));
}

class svr_ownership
    : public ::testing::TestWithParam<std::tuple<int, bool, bool>> {};

TEST_P(svr_ownership, O1_rebuilt_predicts_bitwise) {
  CUMLRKT_REQUIRE_GPU();
  const auto [kernel, wide, large] = GetParam();
  const int n = large ? large_rows : small_rows;
  const int d = large ? large_cols : small_cols;
  if (wide) {
    expect_svr_rebuilt_bitwise<double>(kernel, n, d);
  } else {
    expect_svr_rebuilt_bitwise<float>(kernel, n, d);
  }
}

INSTANTIATE_TEST_SUITE_P(svr, svr_ownership,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3),
                                            ::testing::Bool(),
                                            ::testing::Bool()),
                         [](const auto& info) {
                           return std::string("kernel") +
                                  std::to_string(std::get<0>(info.param)) +
                                  (std::get<1>(info.param) ? "_f64" : "_f32") +
                                  (std::get<2>(info.param) ? "_large"
                                                           : "_small");
                         });

constexpr double dyadic_scale = 64.0;

template <typename T>
std::vector<T> dyadic_gram(const problem<T>& p, int n) {
  const auto d =
      static_cast<int>(p.columns.size() / static_cast<std::size_t>(n));
  std::vector<double> x(p.columns.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = std::round(static_cast<double>(p.columns[i]) * dyadic_scale) /
           dyadic_scale;
  }
  std::vector<T> gram(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int k = 0; k < d; ++k) {
        s += x[(static_cast<std::size_t>(k) * n) + i] *
             x[(static_cast<std::size_t>(k) * n) + j];
      }
      gram[(static_cast<std::size_t>(i) * n) + j] = static_cast<T>(s);
    }
  }
  return gram;
}

template <typename T>
struct gram_fit {
  std::vector<T> decisions;
  cumlrkt::svm::svm_parts<T> parts;
};

template <typename T>
gram_fit<T> fitted_on_gram(const raft::handle_t& h, T* g, T* y, int n, bool svr,
                           ML::matrix::KernelParams k) {
  const ML::SVM::SvmParameter param = svr ? svr_defaults() : defaults();
  ML::SVM::SvmModel<T> model{};
  model.support_matrix.nnz = -1;
  const model_guard<T> guard{h, model};
  if (svr) {
    ML::SVM::svrFit(h, g, n, n, y, param, k, model,
                    static_cast<const T*>(nullptr));
  } else {
    ML::SVM::svcFit(h, g, n, n, y, param, k, model,
                    static_cast<const T*>(nullptr));
  }
  settle(h);
  EXPECT_EQ(model.support_matrix.data, nullptr);
  EXPECT_EQ(model.support_matrix.nnz, -1);
  EXPECT_EQ(model.n_cols, n);
  std::vector<T> decisions = predicted(h, g, n, n, k, model, false);
  return {std::move(decisions), copy_out(h, model)};
}

template <typename T>
void expect_precomputed_rebuilt_bitwise(bool svr, int n, int d) {
  const raft::handle_t h;
  problem<T> p = svr ? regression<T>(n, d, static_cast<unsigned>(n + d))
                     : blobs<T>(n, d, static_cast<unsigned>(n + d));
  auto g = on_device(dyadic_gram(p, n), h);
  auto y = on_device(p.labels, h);
  ML::matrix::KernelParams k{ML::matrix::KernelType::PRECOMPUTED, 3, 0.0, 0.0};
  gram_fit<T> fit = fitted_on_gram(h, g.data(), y.data(), n, svr, k);
  const std::vector<T>& decisions = fit.decisions;
  cumlrkt::svm::svm_parts<T>& parts = fit.parts;
  const int ns = static_cast<int>(parts.n_support);
  ASSERT_GT(ns, 0);
  EXPECT_EQ(parts.support_vectors.size(), 0U);
  const T b = on_host(parts.intercept.data(), 1, h)[0];
  const ML::SVM::SvmModel<T> again =
      rebuilt<T>({.n_support = ns,
                  .n_cols = n,
                  .b = b,
                  .dual = parts.dual.data(),
                  .support_columns = nullptr,
                  .support = parts.support.data()});
  EXPECT_TRUE(
      bitwise(predicted(h, g.data(), n, n, k, again, false), decisions));
}

class precomputed_ownership
    : public ::testing::TestWithParam<std::tuple<bool, bool, bool>> {};

TEST_P(precomputed_ownership, O1_rebuilt_predicts_bitwise) {
  CUMLRKT_REQUIRE_GPU();
  const auto [svr, wide, large] = GetParam();
  const int n = large ? large_rows : small_rows;
  const int d = large ? large_cols : small_cols;
  if (wide) {
    expect_precomputed_rebuilt_bitwise<double>(svr, n, d);
  } else {
    expect_precomputed_rebuilt_bitwise<float>(svr, n, d);
  }
}

INSTANTIATE_TEST_SUITE_P(
    kernel4, precomputed_ownership,
    ::testing::Combine(::testing::Bool(), ::testing::Bool(), ::testing::Bool()),
    [](const auto& info) {
      return std::string(std::get<0>(info.param) ? "svr" : "svc") +
             (std::get<1>(info.param) ? "_f64" : "_f32") +
             (std::get<2>(info.param) ? "_large" : "_small");
    });

template <typename T>
void expect_zeroed_free_is_a_no_op(const raft::handle_t& h) {
  ML::SVM::SvmModel<T> model{};
  model.support_matrix.nnz = -1;
  EXPECT_NO_THROW(ML::SVM::svmFreeBuffers(h, model));
}

TEST(ownership_null, O2_free_of_a_zeroed_model_is_a_no_op) {
  CUMLRKT_REQUIRE_GPU();
  const raft::handle_t h;
  expect_zeroed_free_is_a_no_op<float>(h);
  expect_zeroed_free_is_a_no_op<double>(h);
  settle(h);
}

}  // namespace
}  // namespace cumlrkt::test
