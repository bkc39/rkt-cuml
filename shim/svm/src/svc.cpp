#include <cuml/svm/svm_parameter.h>

#include <cstdint>
#include <cuml/svm/svc.hpp>
#include <format>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/support.hpp"
#include "cumlrkt/svm.h"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"
#include "svm_device.hpp"
#include "svm_fit.hpp"

namespace cumlrkt::svm {

namespace {

struct fit_views {
  const rr_view* x;
  const rr_view* codes;
  const rr_view* weight;
};

struct fit_report {
  double gamma = 0.0;
  int32_t n_iter = 0;
  int64_t n_negative = 0;
  int64_t n_positive = 0;
  int32_t empty_class = -1;
};

template <typename T>
int32_t empty_class(const T* w, const int32_t* codes, int64_t n, double C,
                    rmm::cuda_stream_view stream) {
  if (w == nullptr) {
    return -1;
  }
  const auto [first, second] = class_penalties(codes, w, n, C, stream);
  if (!(first > 0.0)) {
    return 0;
  }
  return second > 0.0 ? -1 : 1;
}

template <typename T>
fit_report fit_into(const raft::handle_t& handle, const fit_views& views,
                    const fit_settings& s, rr_deposit* out) {
  require_settings<T>(s);
  const rmm::cuda_stream_view stream = stream_of(handle);
  const matrix<T, int64_t> x = fit_rows<T>(views.x);
  const int32_t* codes =
      raftrkt::vector_data<int32_t, int32_t>(views.codes, "y", x.n);
  const int64_t bad = first_bad_code(codes, x.n, stream);
  if (bad >= 0) {
    throw logic_error(
        std::format("y: row {}: expected a class code 0 or 1", bad));
  }
  const T* w = checked_weights<T>(views.weight, x.n, stream);
  const int32_t empty = empty_class(w, codes, x.n, s.C, stream);
  if (empty >= 0) {
    return {.empty_class = empty};
  }
  require_finite_penalties(w, x.n, s.C, stream);
  const double gamma = require_fit_bounds(s, x, w, stream, [] {});

  buffer<T> labels = scratch<T>(x.n, stream);
  codes_to(codes, x.n, labels.data(), stream);
  auto [parts, n_iter] = fitted_parts(
      handle, x, labels.data(), s, ML::SVM::C_SVC, gamma,
      [&](T* columns, T* targets, const ML::SVM::SvmParameter& param,
          ML::matrix::KernelParams& kernel, ML::SVM::SvmModel<T>& model) {
        return ML::SVM::svcFit(handle, columns, static_cast<int>(x.n),
                               static_cast<int>(x.d), targets, param, kernel,
                               model, w);
      });
  const fit_report report{gamma, n_iter, parts.n_negative, parts.n_positive};
  deposit_parts(handle, std::move(parts), x.d, out);
  return report;
}

}  // namespace

}  // namespace cumlrkt::svm

namespace {

// SvmParameter.epsilon, which C-SVC does not read; Python cuML passes 0.1.
constexpr double svc_epsilon = 0.1;

}  // namespace

extern "C" {

int cuml_svm_svc_fit(void* handle, const rr_view* x, const rr_view* codes,
                     const rr_view* sample_weight, rr_deposit* out,
                     int32_t kernel, int32_t degree, int32_t gamma_mode,
                     double gamma, double coef0, double C, double tol,
                     double cache_size, int32_t max_iter,
                     int32_t nochange_steps, double* gamma_used,
                     int32_t* n_iter, int32_t* n_negative, int32_t* n_positive,
                     int32_t* empty_class) {
  return cumlrkt::guarded(
      handle, {{"X", x}, {"y", codes}, {"sample-weight", sample_weight}},
      [&](const raft::handle_t& h) {
        rr_deposit* const into = raftrkt::require(out, "out");
        double* const gamma_out = raftrkt::require(gamma_used, "gamma_used");
        int32_t* const iter_out = raftrkt::require(n_iter, "n_iter");
        int32_t* const negative_out =
            raftrkt::require(n_negative, "n_negative");
        int32_t* const positive_out =
            raftrkt::require(n_positive, "n_positive");
        int32_t* const empty_out = raftrkt::require(empty_class, "empty_class");
        cumlrkt::svm::require_codes(kernel, gamma_mode);
        const cumlrkt::svm::fit_settings s{
            kernel, degree,      gamma_mode, gamma,    coef0,         C,
            tol,    svc_epsilon, cache_size, max_iter, nochange_steps};
        cumlrkt::on_floats(x, "X", [&](auto tag) {
          const cumlrkt::svm::fit_report r =
              cumlrkt::svm::fit_into<decltype(tag)>(
                  h, {x, codes, sample_weight}, s, into);
          *gamma_out = r.gamma;
          *iter_out = r.n_iter;
          *negative_out = static_cast<int32_t>(r.n_negative);
          *positive_out = static_cast<int32_t>(r.n_positive);
          *empty_out = r.empty_class;
        });
      });
}

CUMLRKT_JOB(cuml_svm_svc_fit)
}
