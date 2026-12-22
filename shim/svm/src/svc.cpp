#include <cuml/svm/svm_parameter.h>

#include <cmath>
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
  const rr_view* class_weight;
};

struct problem {
  int32_t n_classes;
  int32_t negative;
  int32_t positive;
};

struct fit_report {
  double gamma = 0.0;
  int32_t n_iter = 0;
  int64_t n_negative = 0;
  int64_t n_positive = 0;
  int32_t empty_class = -1;
};

void require_problem(const problem& p) {
  if (p.n_classes < 2) {
    throw logic_error("n-classes: expected at least 2");
  }
  if (p.positive < 0 || p.positive >= p.n_classes) {
    throw logic_error("positive: expected a class code below n-classes");
  }
  if (p.negative < -1 || p.negative >= p.n_classes ||
      p.negative == p.positive) {
    throw logic_error(
        "negative: expected -1 or a class code other than positive");
  }
}

void require_class_codes(const int32_t* codes, int64_t n, int32_t n_classes,
                         rmm::cuda_stream_view stream) {
  const int64_t bad = first_bad_code(codes, n, n_classes, stream);
  if (bad >= 0) {
    throw logic_error(
        n_classes == 2
            ? std::format("y: row {}: expected a class code 0 or 1", bad)
            : std::format("y: row {}: expected a class code from 0 to {}", bad,
                          n_classes - 1));
  }
}

const double* class_weights(const rr_view* view, int32_t n_classes,
                            rmm::cuda_stream_view stream) {
  if (view == nullptr) {
    return nullptr;
  }
  const double* cw =
      raftrkt::vector_data<double, int32_t>(view, "class-weight", n_classes);
  for (int32_t c = 0; c < n_classes; ++c) {
    const double v = read_one(cw, c, stream);
    if (!std::isfinite(v) || v <= 0.0) {
      throw logic_error(std::format(
          "class-weight: class {}: expected a finite positive value, got {}", c,
          printed(v)));
    }
  }
  return cw;
}

template <typename T>
void require_folded(const T* w, int64_t n, const row_names& names,
                    rmm::cuda_stream_view stream) {
  const int64_t i = first_non_finite(w, n, stream);
  if (i >= 0) {
    throw logic_error(
        std::format("class-weight: row {}: the weight times its class weight "
                    "overflows {}; rescale the class weights",
                    names(i), float_name<T>));
  }
}

template <typename T>
struct problem_weights {
  buffer<T> owned;
  const T* w;
};

template <typename T>
problem_weights<T> weights_of(const T* given, const double* cw,
                              const int32_t* codes, const int32_t* rows,
                              int64_t n, bool subset, const row_names& names,
                              rmm::cuda_stream_view stream) {
  const bool own = cw != nullptr || (subset && given != nullptr);
  buffer<T> owned = scratch<T>(own ? n : 0, stream);
  if (!own) {
    if (given != nullptr) {
      require_weight_values(given, n, names, stream);
    }
    return {std::move(owned), given};
  }
  gather_weights(given, rows, n, owned.data(), stream);
  if (given != nullptr) {
    require_weight_values(owned.data(), n, names, stream);
  }
  if (cw != nullptr) {
    fold_weights(owned.data(), codes, rows, n, cw, stream);
    require_folded(owned.data(), n, names, stream);
  }
  const T* const w = owned.data();
  return {std::move(owned), w};
}

template <typename T>
int32_t empty_class(const int32_t* codes, const int32_t* rows, const T* w,
                    int64_t n, double C, const problem& p,
                    rmm::cuda_stream_view stream) {
  if (w == nullptr) {
    return -1;
  }
  const auto empty = [&](int32_t code, bool rest) {
    return !(side_penalty(codes, rows, w, n, C, code, rest, stream) > 0.0);
  };
  if (p.negative < 0) {
    if (empty(p.positive, false)) {
      return p.positive;
    }
    return empty(p.positive, true) ? -2 : -1;
  }
  if (empty(p.negative, false)) {
    return p.negative;
  }
  return empty(p.positive, false) ? p.positive : -1;
}

template <typename T>
fit_report fit_into(const raft::handle_t& handle, const fit_views& views,
                    const problem& p, const fit_settings& s, rr_deposit* out) {
  require_settings<T>(s);
  const rmm::cuda_stream_view stream = stream_of(handle);
  const matrix<T, int64_t> x = fit_rows<T>(views.x, s);
  const int32_t* codes =
      raftrkt::vector_data<int32_t, int32_t>(views.codes, "y", x.n);
  require_class_codes(codes, x.n, p.n_classes, stream);
  const double* cw = class_weights(views.class_weight, p.n_classes, stream);
  const T* given = views.weight == nullptr
                       ? nullptr
                       : raftrkt::vector_data<T, int32_t>(views.weight,
                                                          "sample-weight", x.n);

  const bool subset = p.negative >= 0 && p.n_classes > 2;
  const int64_t n =
      subset ? count_selected(codes, x.n, p.negative, p.positive, stream) : x.n;
  buffer<int32_t> selected = scratch<int32_t>(subset ? n : 0, stream);
  if (subset) {
    select_rows(codes, x.n, p.negative, p.positive, selected.data(), stream);
  }
  const int32_t* rows = subset ? selected.data() : nullptr;
  const row_names names{rows, stream};

  problem_weights<T> weights =
      weights_of(given, cw, codes, rows, n, subset, names, stream);
  const T* const w = weights.w;
  const int32_t empty = empty_class(codes, rows, w, n, s.C, p, stream);
  if (empty != -1) {
    return {.empty_class = empty};
  }
  require_finite_penalties(
      w, n, s.C, stream,
      given == nullptr && cw != nullptr ? "class-weight" : "sample-weight",
      names);

  const int64_t per_row = precomputed(s) ? n : x.d;
  const int64_t gathered_size = subset ? n * per_row : 0;
  buffer<T> gathered = scratch<T>(gathered_size, stream);
  matrix<T, int64_t> fit_x = x;
  if (subset && precomputed(s)) {
    gather_gram(x.data, x.n, rows, n, gathered.data(), stream);
    fit_x = {gathered.data(), n, n};
  } else if (subset) {
    gather_rows(x.data, x.d, rows, n, false, gathered.data(), stream);
    fit_x = {gathered.data(), n, x.d};
  }
  const double gamma = require_bounds(s, fit_x, w, stream, [] {}, names);
  T* columns = nullptr;
  if (subset && !precomputed(s)) {
    gather_rows(x.data, x.d, rows, n, true, gathered.data(), stream);
    columns = gathered.data();
  }

  buffer<T> labels = scratch<T>(n, stream);
  labels_to(codes, rows, n, p.positive, labels.data(), stream);
  auto [parts, n_iter] = fitted_parts(
      handle, fit_x, labels.data(), s, ML::SVM::C_SVC, gamma,
      [&](T* fitted, T* targets, const ML::SVM::SvmParameter& param,
          ML::matrix::KernelParams& kernel, ML::SVM::SvmModel<T>& model) {
        return ML::SVM::svcFit(handle, fitted, static_cast<int>(fit_x.n),
                               static_cast<int>(fit_x.d), targets, param,
                               kernel, model, w);
      },
      columns);
  if (subset) {
    map_through(parts.support.data(), parts.n_support, rows, stream);
  }
  const fit_report report{gamma, n_iter, parts.n_negative, parts.n_positive};
  deposit_parts(handle, std::move(parts), x.d, s, out);
  return report;
}

}  // namespace

}  // namespace cumlrkt::svm

namespace {

// SvmParameter.epsilon, which C-SVC does not read; Python cuML passes 0.1.
constexpr double svc_epsilon = 0.1;

}  // namespace

extern "C" {

// The C signature's parameter order is the spec's (positive beside kernel).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
int cuml_svm_svc_fit(void* handle, const rr_view* x, const rr_view* codes,
                     const rr_view* sample_weight, const rr_view* class_weight,
                     rr_deposit* out, int32_t n_classes, int32_t negative,
                     int32_t positive, int32_t kernel, int32_t degree,
                     int32_t gamma_mode, double gamma, double coef0, double C,
                     double tol, double cache_size, int32_t max_iter,
                     int32_t nochange_steps, double* gamma_used,
                     int32_t* n_iter, int32_t* n_negative, int32_t* n_positive,
                     int32_t* empty_class) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return cumlrkt::guarded(
      handle,
      {{"X", x},
       {"y", codes},
       {"sample-weight", sample_weight},
       {"class-weight", class_weight}},
      [&](const raft::handle_t& h) {
        rr_deposit* const into = raftrkt::require(out, "out");
        double* const gamma_out = raftrkt::require(gamma_used, "gamma_used");
        int32_t* const iter_out = raftrkt::require(n_iter, "n_iter");
        int32_t* const negative_out =
            raftrkt::require(n_negative, "n_negative");
        int32_t* const positive_out =
            raftrkt::require(n_positive, "n_positive");
        int32_t* const empty_out = raftrkt::require(empty_class, "empty_class");
        const cumlrkt::svm::problem p{n_classes, negative, positive};
        const cumlrkt::svm::fit_settings s{
            kernel, degree,      gamma_mode, gamma,    coef0,         C,
            tol,    svc_epsilon, cache_size, max_iter, nochange_steps};
        cumlrkt::svm::require_problem(p);
        cumlrkt::svm::require_codes(s);
        cumlrkt::on_floats(x, "X", [&](auto tag) {
          const cumlrkt::svm::fit_report r =
              cumlrkt::svm::fit_into<decltype(tag)>(
                  h, {x, codes, sample_weight, class_weight}, p, s, into);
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
