#pragma once

#include <cuml/svm/svm_model.h>
#include <cuml/svm/svm_parameter.h>

#include <cstdint>
#include <cuml/common/logger.hpp>
#include <cuml/matrix/kernel_params.hpp>
#include <format>
#include <memory>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/support.hpp"
#include "cumlrkt/svm.h"
#include "cumlrkt/transpose.hpp"
#include "gamma.hpp"
#include "kernel_checks.hpp"
#include "raftrkt/deposit.hpp"
#include "raftrkt/view.hpp"
#include "svm_device.hpp"
#include "svm_model.hpp"

namespace cumlrkt::svm {

struct fit_settings {
  int32_t kernel;
  int32_t degree;
  int32_t gamma_mode;
  double gamma;
  double coef0;
  double C;
  double tol;
  double epsilon;
  double cache_size;
  int32_t max_iter;
  int32_t nochange_steps;
};

inline void require_codes(const fit_settings& s) {
  if (s.kernel < CUML_SVM_KERNEL_LINEAR ||
      s.kernel > CUML_SVM_KERNEL_PRECOMPUTED) {
    throw logic_error("kernel: expected a code from 0 to 4");
  }
  if (s.gamma_mode < CUML_SVM_GAMMA_NUMBER ||
      s.gamma_mode > CUML_SVM_GAMMA_AUTO) {
    throw logic_error("gamma-mode: expected a code from 0 to 2");
  }
}

template <typename T>
void require_settings(const fit_settings& s) {
  require_narrowed<T>("C", s.C, true);
  require_narrowed<T>("tol", s.tol, true);
  require_narrowed<T>("coef0", s.coef0, false);
  if (s.gamma_mode == CUML_SVM_GAMMA_NUMBER) {
    require_narrowed<T>("gamma", s.gamma, false);
  }
}

inline bool precomputed(const fit_settings& s) {
  return s.kernel == CUML_SVM_KERNEL_PRECOMPUTED;
}

template <typename T>
matrix<T, int64_t> fit_rows(const rr_view* view, const fit_settings& s) {
  const matrix<T, int64_t> x =
      rows_of<T, int64_t>(view, "X", raftrkt::any_extent, raftrkt::any_extent);
  require_index("X", x.n, x.d);
  require_some("X", "row", x.n);
  require_some("X", "column", x.d);
  if (precomputed(s) && x.n != x.d) {
    throw logic_error(
        std::format("X: expected a square kernel matrix, got {}x{}", x.n, x.d));
  }
  return x;
}

// A sub-fit's row i is x's row rows[i]; messages name x's rows.
struct row_names {
  const int32_t* rows = nullptr;
  rmm::cuda_stream_view stream;

  [[nodiscard]] int64_t operator()(int64_t i) const {
    return rows == nullptr ? i
                           : static_cast<int64_t>(read_one(rows, i, stream));
  }
};

template <typename T>
void require_weight_values(const T* w, int64_t n, const row_names& names,
                           rmm::cuda_stream_view stream) {
  const int64_t non_finite = first_non_finite(w, n, stream);
  if (non_finite >= 0) {
    throw logic_error(std::format(
        "sample-weight: row {}: expected a finite value, got {}",
        names(non_finite),
        printed(static_cast<double>(read_one(w, non_finite, stream)))));
  }
  const int64_t negative = first_negative(w, n, stream);
  if (negative >= 0) {
    throw logic_error(
        std::format("sample-weight: negative weight {} at row {}",
                    printed(static_cast<double>(read_one(w, negative, stream))),
                    names(negative)));
  }
}

template <typename T>
const T* checked_weights(const rr_view* view, int64_t n,
                         rmm::cuda_stream_view stream) {
  if (view == nullptr) {
    return nullptr;
  }
  T* w = raftrkt::vector_data<T, int32_t>(view, "sample-weight", n);
  require_weight_values(w, n, row_names{nullptr, stream}, stream);
  return w;
}

template <typename T>
void require_finite_penalties(const T* w, int64_t n, double C,
                              rmm::cuda_stream_view stream,
                              const char* name = "sample-weight",
                              const row_names& names = {}) {
  const int64_t infinite =
      w == nullptr ? -1 : first_infinite_penalty(w, n, C, stream);
  if (infinite >= 0) {
    throw logic_error(std::format(
        "{}: row {}: C*w overflows {}; lower #:C or rescale the weights", name,
        names.rows == nullptr ? infinite : names(infinite), float_name<T>));
  }
}

template <typename T>
void require_finite_rows(const matrix<T, int64_t>& x, const row_names& names,
                         rmm::cuda_stream_view stream) {
  if (names.rows == nullptr) {
    require_finite("X", x, stream);
    return;
  }
  const int64_t i = first_non_finite(x.data, x.n * x.d, stream);
  if (i >= 0) {
    const T got = read_one(x.data, i, stream);
    throw logic_error(std::format(
        "X: row {}, column {}: expected a finite value, got {}", names(i / x.d),
        i % x.d, printed(static_cast<double>(got))));
  }
}

template <typename T>
double resolved_gamma(const fit_settings& s, const matrix<T, int64_t>& x,
                      rmm::cuda_stream_view stream) {
  switch (s.gamma_mode) {
    case CUML_SVM_GAMMA_SCALE:
      return scale_gamma(x.data, x.n, x.d, stream);
    case CUML_SVM_GAMMA_AUTO:
      return 1.0 / static_cast<double>(x.d);
    default:
      return s.gamma;
  }
}

template <typename T>
double penalty_weight(const fit_settings& s, int64_t n, const T* w,
                      rmm::cuda_stream_view stream) {
  return w == nullptr
             ? static_cast<double>(n) * static_cast<double>(static_cast<T>(s.C))
             : penalty_total(w, n, s.C, stream);
}

template <typename T, typename Between>
double require_fit_bounds(const fit_settings& s, const matrix<T, int64_t>& x,
                          const T* w, rmm::cuda_stream_view stream,
                          Between&& between, const row_names& names = {}) {
  require_finite_rows(x, names, stream);
  const double largest = largest_squared_norm(x.data, x.n, x.d, stream);
  require_row_norms("X", largest, x.data, x.n, x.d, stream, names);
  std::forward<Between>(between)();
  const double gamma = resolved_gamma(s, x, stream);
  require_narrowed<T>("gamma", gamma, false);
  require_kernel<T>({s.kernel, s.degree, gamma, s.coef0}, largest,
                    penalty_weight(s, x.n, w, stream));
  require_cache<T>(s.cache_size, x.n);
  return gamma;
}

template <typename T>
void require_symmetric(const matrix<T, int64_t>& x,
                       rmm::cuda_stream_view stream,
                       const row_names& names = {}) {
  const int64_t k = first_asymmetric(x.data, x.n, stream);
  if (k >= 0) {
    const int64_t i = k / x.n;
    const int64_t j = k % x.n;
    throw logic_error(std::format(
        "X: element ({}, {}) is {} but element ({}, {}) is {}; a kernel "
        "matrix must be symmetric",
        names(i), names(j), printed<T>(read_one(x.data, k, stream)), names(j),
        names(i), printed<T>(read_one(x.data, (j * x.n) + i, stream))));
  }
}

template <typename T>
void require_finite_gram(const matrix<T, int64_t>& x, const row_names& names,
                         rmm::cuda_stream_view stream) {
  if (names.rows == nullptr) {
    require_finite("X", x, stream);
    return;
  }
  const int64_t i = first_non_finite(x.data, x.n * x.d, stream);
  if (i >= 0) {
    const T got = read_one(x.data, i, stream);
    throw logic_error(std::format(
        "X: row {}, column {}: expected a finite value, got {}", names(i / x.d),
        names(i % x.d), printed(static_cast<double>(got))));
  }
}

// Kernel 4: no γ is resolved, so the result's gamma_used is 0.
template <typename T, typename Between>
double require_gram_bounds(const fit_settings& s, const matrix<T, int64_t>& x,
                           const T* w, rmm::cuda_stream_view stream,
                           Between&& between, const row_names& names = {}) {
  require_finite_gram(x, names, stream);
  require_symmetric(x, stream, names);
  std::forward<Between>(between)();
  require_gram<T>("kernel matrix", largest_magnitude(x.data, x.n * x.d, stream),
                  penalty_weight(s, x.n, w, stream), "rescale X or lower #:C");
  require_cache<T>(s.cache_size, x.n);
  return 0.0;
}

template <typename T, typename Between>
double require_bounds(const fit_settings& s, const matrix<T, int64_t>& x,
                      const T* w, rmm::cuda_stream_view stream,
                      Between&& between, const row_names& names = {}) {
  return precomputed(s)
             ? require_gram_bounds(s, x, w, stream,
                                   std::forward<Between>(between), names)
             : require_fit_bounds(s, x, w, stream,
                                  std::forward<Between>(between), names);
}

inline ML::SVM::SvmParameter solver_of(const fit_settings& s,
                                       ML::SVM::SvmType type) {
  ML::SVM::SvmParameter p{};
  p.C = s.C;
  p.cache_size = s.cache_size;
  p.max_outer_iter = -1;
  p.max_iter = s.max_iter;
  p.nochange_steps = s.nochange_steps;
  p.tol = s.tol;
  p.verbosity = rapids_logger::level_enum::off;
  p.epsilon = s.epsilon;
  p.svmType = type;
  return p;
}

// gathered: x's columns already in column-major order, or nullptr.
template <typename T, typename Fit>
std::pair<svm_parts<T>, int> fitted_parts(const raft::handle_t& handle,
                                          const matrix<T, int64_t>& x,
                                          T* targets, const fit_settings& s,
                                          ML::SVM::SvmType type, double gamma,
                                          Fit&& fit, T* gathered = nullptr) {
  const rmm::cuda_stream_view stream = stream_of(handle);
  const bool copied = !precomputed(s) && gathered == nullptr;
  // A symmetric kernel matrix is its own column-major reading.
  buffer<T> columns = scratch<T>(copied ? x.n * x.d : 0, stream);
  if (copied) {
    to_columns(handle, x.data, x.n, x.d, static_cast<const T*>(nullptr),
               columns.data(), 0);
  }
  T* const source = precomputed(s) ? x.data : gathered;
  T* const fitted = copied ? columns.data() : source;
  const ML::SVM::SvmParameter param = solver_of(s, type);
  ML::matrix::KernelParams kernel{static_cast<ML::matrix::KernelType>(s.kernel),
                                  s.degree, gamma, s.coef0};
  ML::SVM::SvmModel<T> model{};
  model.support_matrix.nnz = -1;
  const model_guard<T> guard{handle, model};
  const int n_iter = stall_translated([&] {
    return std::forward<Fit>(fit)(fitted, targets, param, kernel, model);
  });
  settle(handle);
  if (model.n_support == 0) {
    throw logic_error(
        "the fit has no support vectors; lower #:tol or raise #:max-iter");
  }
  return {copy_out(handle, model), n_iter};
}

template <typename T>
void deposit_parts(const raft::handle_t& handle, svm_parts<T> parts, int64_t d,
                   const fit_settings& s, rr_deposit* out) {
  auto owned = std::make_unique<svm_parts<T>>(std::move(parts));
  const int64_t ns = owned->n_support;
  const rr_view support = raftrkt::region(owned->support);
  const rr_view dual =
      raftrkt::region(owned->dual.data(), 1, ns, raftrkt::layout::row_major);
  const rr_view intercept = raftrkt::region(owned->intercept);
  settle(handle);
  if (precomputed(s)) {
    raftrkt::deposit(out, "out", handle, std::move(owned),
                     {support, dual, intercept});
    return;
  }
  const rr_view sv = raftrkt::region(owned->support_vectors.data(), ns, d,
                                     raftrkt::layout::row_major);
  raftrkt::deposit(out, "out", handle, std::move(owned),
                   {sv, support, dual, intercept});
}

}  // namespace cumlrkt::svm
