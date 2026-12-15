#include <cuml/svm/svm_parameter.h>

// cuML's svr.hpp names raft::handle_t without including its header.
// clang-format off
#include <raft/core/handle.hpp>
#include <cuml/svm/svr.hpp>
// clang-format on

#include <cmath>
#include <cstdint>
#include <format>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/rows.hpp"
#include "cumlrkt/support.hpp"
#include "cumlrkt/svm.h"
#include "cumlrkt/vectors.hpp"
#include "kernel_checks.hpp"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"
#include "svm_device.hpp"
#include "svm_fit.hpp"
#include "svm_model.hpp"

namespace cumlrkt::svm {

namespace {

struct fit_views {
  const rr_view* x;
  const rr_view* y;
  const rr_view* weight;
};

struct fit_report {
  double gamma = 0.0;
  int32_t n_iter = 0;
  int64_t n_support = 0;
};

template <typename T>
void require_epsilon(double epsilon) {
  if (!(epsilon >= 0) || !std::isfinite(static_cast<T>(epsilon))) {
    throw logic_error(
        std::format("epsilon: expected a value finite in {}, got {}",
                    float_name<T>, printed(epsilon)));
  }
}

template <typename T>
void require_some_penalty(const T* w, int64_t n, double C,
                          rmm::cuda_stream_view stream) {
  if (w != nullptr && !(penalty_total(w, n, C, stream) > 0.0)) {
    throw logic_error("sample-weight: no row has positive weight");
  }
}

template <typename T>
void require_support(const T* y, const T* w, int64_t n, const fit_settings& s,
                     rmm::cuda_stream_view stream) {
  const auto [lowest, highest] = target_extremes(y, w, n, s.C, stream);
  const double gap = svr_initial_gap<T>(lowest, highest, s.epsilon);
  if (gap < static_cast<double>(static_cast<T>(s.tol))) {
    throw logic_error(
        "y: the targets of positive weight span at most 2·epsilon + tol, so "
        "the fit has no support vectors; lower #:epsilon or #:tol");
  }
}

template <typename T>
fit_report fit_into(const raft::handle_t& handle, const fit_views& views,
                    const fit_settings& s, rr_deposit* out) {
  require_settings<T>(s);
  require_epsilon<T>(s.epsilon);
  const rmm::cuda_stream_view stream = stream_of(handle);
  const matrix<T, int64_t> x = fit_rows<T>(views.x);
  const T* y = raftrkt::vector_data<T, int32_t>(views.y, "y", x.n);
  require_finite_elements("y", y, x.n, stream);
  const T* w = checked_weights<T>(views.weight, x.n, stream);
  require_some_penalty(w, x.n, s.C, stream);
  require_finite_penalties(w, x.n, s.C, stream);
  const double epsilon = static_cast<T>(s.epsilon);
  const double gamma = require_fit_bounds(s, x, w, stream, [&] {
    require_targets<T>(
        largest_magnitude(y, x.n, stream), epsilon,
        [&](double most) { return first_large_element(y, x.n, most, stream); });
  });
  require_support(y, w, x.n, s, stream);

  buffer<T> targets = scratch<T>(x.n, stream);
  copy_device(y, x.n, targets.data(), stream);
  auto [parts, n_iter] = fitted_parts(
      handle, x, targets.data(), s, ML::SVM::EPSILON_SVR, gamma,
      [&](T* columns, T* yc, const ML::SVM::SvmParameter& param,
          ML::matrix::KernelParams& kernel, ML::SVM::SvmModel<T>& model) {
        return ML::SVM::svrFit(handle, columns, static_cast<int>(x.n),
                               static_cast<int>(x.d), yc, param, kernel, model,
                               w);
      });
  const fit_report report{gamma, n_iter, parts.n_support};
  deposit_parts(handle, std::move(parts), x.d, out);
  return report;
}

}  // namespace

}  // namespace cumlrkt::svm

extern "C" {

int cuml_svm_svr_fit(void* handle, const rr_view* x, const rr_view* y,
                     const rr_view* sample_weight, rr_deposit* out,
                     int32_t kernel, int32_t degree, int32_t gamma_mode,
                     double gamma, double coef0, double C, double tol,
                     double epsilon, double cache_size, int32_t max_iter,
                     int32_t nochange_steps, double* gamma_used,
                     int32_t* n_iter, int32_t* n_support) {
  return cumlrkt::guarded(
      handle, {{"X", x}, {"y", y}, {"sample-weight", sample_weight}},
      [&](const raft::handle_t& h) {
        rr_deposit* const into = raftrkt::require(out, "out");
        double* const gamma_out = raftrkt::require(gamma_used, "gamma_used");
        int32_t* const iter_out = raftrkt::require(n_iter, "n_iter");
        int32_t* const support_out = raftrkt::require(n_support, "n_support");
        cumlrkt::svm::require_codes(kernel, gamma_mode);
        const cumlrkt::svm::fit_settings s{
            kernel, degree,  gamma_mode, gamma,    coef0,         C,
            tol,    epsilon, cache_size, max_iter, nochange_steps};
        cumlrkt::on_floats(x, "X", [&](auto tag) {
          const cumlrkt::svm::fit_report r =
              cumlrkt::svm::fit_into<decltype(tag)>(h, {x, y, sample_weight}, s,
                                                    into);
          *gamma_out = r.gamma;
          *iter_out = r.n_iter;
          *support_out = static_cast<int32_t>(r.n_support);
        });
      });
}

CUMLRKT_JOB(cuml_svm_svr_fit)
}
