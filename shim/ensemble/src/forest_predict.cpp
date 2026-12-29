#include "forest_predict.hpp"

#include <cstdint>
#include <format>
#include <raft/core/handle.hpp>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_model.hpp"
#include "infinite_input.hpp"
#include "publish_rows.hpp"
#include "raftrkt/array.h"
#include "raftrkt/deposit.hpp"
#include "raftrkt/view.hpp"
#include "trimmed_when_full.hpp"

namespace {

using cumlrkt::guarded;
using cumlrkt::logic_error;
using cumlrkt::stream_of;
using cumlrkt::ensemble::forest;
using cumlrkt::ensemble::forest_kind;
using cumlrkt::ensemble::predictor;
using cumlrkt::ensemble::publish_rows;

void require_output(int32_t output) {
  if (output < CUML_ENSEMBLE_OUTPUT_VALUE ||
      output > CUML_ENSEMBLE_OUTPUT_LEAF_ID) {
    throw logic_error(std::format("output: expected 0 to 2, got {}", output));
  }
}

template <typename T>
void require_no_infinity(const raft::handle_t& handle,
                         const cumlrkt::matrix<T, int64_t>& x) {
  const int64_t i =
      cumlrkt::ensemble::first_positive_infinity(handle, x.data, x.n * x.d);
  if (i >= 0) {
    throw logic_error(std::format(
        "X: row {}, column {}: expected less than +inf, as this forest splits "
        "at +inf and nvForest sends +inf the wrong way there; pass NaN for a "
        "missing value",
        i / x.d, i % x.d));
  }
}

template <typename T>
void predict(const raft::handle_t& handle, forest& f, const rr_view* view,
             rr_deposit* out, int32_t output) {
  const auto x = cumlrkt::rows_of<T, int64_t>(view, "X", raftrkt::any_extent,
                                              f.shape().n_features);
  cumlrkt::require_some("X", "row", x.n);
  if (f.refuses_infinity()) {
    require_no_infinity(handle, x);
  }
  const predictor<T> by(handle, f, x);
  if (output == CUML_ENSEMBLE_OUTPUT_VALUE) {
    publish_rows(handle, by.values(), x.n, f.shape().n_outputs, out);
  } else if (output == CUML_ENSEMBLE_OUTPUT_PER_TREE) {
    publish_rows(handle, by.per_tree(), x.n, by.per_tree_columns(), out);
  } else {
    publish_rows(handle, by.leaf_ids(), x.n, f.shape().n_trees, out);
  }
}

}  // namespace

extern "C" {

int cuml_ensemble_forest_predict(void* handle, const rr_view* model,
                                 const rr_view* X, rr_deposit* out,
                                 int32_t output) {
  return guarded(handle, {{"model", model}, {"X", X}},
                 [&](const raft::handle_t& h) {
                   raftrkt::require(out, "out");
                   require_output(output);
                   const auto used = cumlrkt::use_model<forest>(
                       model, "model", forest_kind, stream_of(h));
                   cumlrkt::ensemble::trimmed_when_full(h, [&] {
                     if (used->shape().dtype == RR_DTYPE_FLOAT32) {
                       predict<float>(h, *used, X, out, output);
                     } else {
                       predict<double>(h, *used, X, out, output);
                     }
                   });
                 });
}

CUMLRKT_JOB(cuml_ensemble_forest_predict)
}
