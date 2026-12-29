#include <algorithm>
#include <cstdint>
#include <format>
#include <raft/core/handle.hpp>
#include <rmm/error.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "cumlrkt/label_entries.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_classes.hpp"
#include "forest_fit_trial.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "publish_rows.hpp"
#include "raftrkt/array.h"
#include "raftrkt/view.hpp"

namespace {

using cumlrkt::buffer;
using cumlrkt::matrix;
using cumlrkt::stream_of;
using cumlrkt::ensemble::forest;
using cumlrkt::ensemble::forest_kind;
using cumlrkt::ensemble::label_rows;
using cumlrkt::ensemble::predictor;

void require_mode(int32_t mode) {
  if (mode < CUML_ENSEMBLE_CLASSIFY_LABELS ||
      mode > CUML_ENSEMBLE_CLASSIFY_LOG_PROBA) {
    throw cumlrkt::logic_error(
        std::format("mode: expected 0 to 2, got {}", mode));
  }
}

// 16 MiB of float32 or 32 of float64.
constexpr int64_t shares_at_once = int64_t{1} << 22;

template <typename L, typename T>
void publish_labels(const raft::handle_t& handle, forest& f,
                    const matrix<T, int64_t>& x, const L* classes,
                    rr_deposit* out) {
  const int64_t k = f.shape().n_outputs;
  const int64_t most = std::max<int64_t>(shares_at_once / k, 1);
  buffer<L> labels = cumlrkt::scratch<L>(x.n, stream_of(handle));
  for (int64_t first = 0; first < x.n; first += most) {
    const int64_t n = std::min(most, x.n - first);
    const matrix<T, int64_t> rows{x.data + (first * x.d), n, x.d};
    const buffer<T> shares = predictor<T>(handle, f, rows).values();
    label_rows(handle, shares.data(), n, k, classes, labels.data() + first);
  }
  cumlrkt::deposit_vector(handle, out, std::move(labels));
}

template <typename T>
void publish_shares(const raft::handle_t& handle, forest& f,
                    const matrix<T, int64_t>& x, bool logarithms,
                    rr_deposit* out) {
  const int64_t k = f.shape().n_outputs;
  buffer<T> shares = predictor<T>(handle, f, x).values();
  if (logarithms) {
    cumlrkt::ensemble::take_logarithms(handle, shares.data(), x.n * k);
  }
  cumlrkt::ensemble::publish_rows(handle, std::move(shares), x.n, k, out);
}

template <typename T>
void classify(const raft::handle_t& handle, forest& f, const rr_view* view,
              int32_t mode, const rr_view* classes, rr_deposit* out) {
  const auto x = cumlrkt::rows_of<T, int64_t>(view, "X", raftrkt::any_extent,
                                              f.shape().n_features);
  cumlrkt::require_some("X", "row", x.n);
  cumlrkt::require_finite("X", x, stream_of(handle));
  if (mode != CUML_ENSEMBLE_CLASSIFY_LABELS) {
    publish_shares(handle, f, x, mode == CUML_ENSEMBLE_CLASSIFY_LOG_PROBA, out);
  } else if (classes == nullptr) {
    publish_labels<int32_t>(handle, f, x, nullptr, out);
  } else {
    cumlrkt::on_class_labels(classes, "classes", [&](auto tag) {
      publish_labels(handle, f, x,
                     raftrkt::vector_data<decltype(tag)>(classes, "classes",
                                                         f.shape().n_outputs),
                     out);
    });
  }
}

// raft's pool would keep what was freed on the way out.
template <typename Run>
void trimmed_when_full(const raft::handle_t& handle, Run&& run) {
  try {
    std::forward<Run>(run)();
  } catch (const rmm::bad_alloc&) {
    cumlrkt::settle(handle);
    cumlrkt::ensemble::trim_pool();
    throw;
  }
}

}  // namespace

extern "C" {

int cuml_ensemble_forest_classify(void* handle, const rr_view* model,
                                  const rr_view* X, const rr_view* classes,
                                  int32_t mode, rr_deposit* out) {
  return cumlrkt::guarded(
      handle, {{"model", model}, {"X", X}, {"classes", classes}},
      [&](const raft::handle_t& h) {
        require_mode(mode);
        const auto used = cumlrkt::use_model<forest>(model, "model",
                                                     forest_kind, stream_of(h));
        trimmed_when_full(h, [&] {
          if (used->shape().dtype == RR_DTYPE_FLOAT32) {
            classify<float>(h, *used, X, mode, classes, out);
          } else {
            classify<double>(h, *used, X, mode, classes, out);
          }
        });
      });
}

CUMLRKT_JOB(cuml_ensemble_forest_classify)
}
