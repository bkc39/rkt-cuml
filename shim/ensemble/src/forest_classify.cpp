#include <cstdint>
#include <format>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "cumlrkt/label_entries.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_classes.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "publish_rows.hpp"
#include "raftrkt/array.h"
#include "raftrkt/view.hpp"

namespace {

using cumlrkt::buffer;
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

struct table {
  int64_t rows;
  int64_t columns;
};

template <typename L, typename T>
void publish_labels(const raft::handle_t& handle, const buffer<T>& values,
                    const table& size, const L* classes, rr_deposit* out) {
  buffer<L> labels = cumlrkt::scratch<L>(size.rows, stream_of(handle));
  label_rows(handle, values.data(), size.rows, size.columns, classes,
             labels.data());
  cumlrkt::deposit_vector(handle, out, std::move(labels));
}

template <typename T>
void classify(const raft::handle_t& handle, forest& f, const rr_view* view,
              const rr_view* classes, int32_t mode, rr_deposit* out) {
  const auto x = cumlrkt::rows_of<T, int64_t>(view, "X", raftrkt::any_extent,
                                              f.shape().n_features);
  cumlrkt::require_some("X", "row", x.n);
  cumlrkt::require_finite("X", x, stream_of(handle));
  const table size{.rows = x.n, .columns = f.shape().n_outputs};
  const auto values = [&] { return predictor<T>(handle, f, x).values(); };
  if (mode != CUML_ENSEMBLE_CLASSIFY_LABELS) {
    buffer<T> shares = values();
    if (mode == CUML_ENSEMBLE_CLASSIFY_LOG_PROBA) {
      cumlrkt::ensemble::take_logarithms(handle, shares.data(),
                                         size.rows * size.columns);
    }
    cumlrkt::ensemble::publish_rows(handle, std::move(shares), size.rows,
                                    size.columns, out);
  } else if (classes == nullptr) {
    publish_labels<int32_t>(handle, values(), size, nullptr, out);
  } else {
    cumlrkt::on_class_labels(classes, "classes", [&](auto tag) {
      const auto* labels =
          raftrkt::vector_data<decltype(tag)>(classes, "classes", size.columns);
      publish_labels(handle, values(), size, labels, out);
    });
  }
}

}  // namespace

extern "C" {

int cuml_ensemble_forest_classify(void* handle, const rr_view* model,
                                  const rr_view* X, const rr_view* classes,
                                  int32_t mode, rr_deposit* out) {
  return cumlrkt::guarded(handle,
                          {{"model", model}, {"X", X}, {"classes", classes}},
                          [&](const raft::handle_t& h) {
                            raftrkt::require(out, "out");
                            require_mode(mode);
                            const auto used = cumlrkt::use_model<forest>(
                                model, "model", forest_kind, stream_of(h));
                            if (used->shape().dtype == RR_DTYPE_FLOAT32) {
                              classify<float>(h, *used, X, classes, mode, out);
                            } else {
                              classify<double>(h, *used, X, classes, mode, out);
                            }
                          });
}

CUMLRKT_JOB(cuml_ensemble_forest_classify)
}
