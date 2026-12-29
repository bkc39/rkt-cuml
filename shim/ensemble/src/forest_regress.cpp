#include <cstdint>
#include <format>
#include <raft/core/handle.hpp>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "cumlrkt/label_entries.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "finite_rows.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "raftrkt/array.h"
#include "raftrkt/view.hpp"
#include "trimmed_when_full.hpp"

namespace {

using namespace cumlrkt::ensemble;

template <typename T>
void regress(const raft::handle_t& handle, forest& f, const rr_view* view,
             rr_deposit* out) {
  const auto x = finite_rows<T>(handle, view, f.shape().n_features);
  cumlrkt::deposit_vector(handle, out, predictor<T>(handle, f, x).values());
}

void require_one_output(const forest& f) {
  if (f.shape().n_outputs != 1) {
    throw cumlrkt::logic_error(std::format(
        "model: expected a forest of 1 output, got {}", f.shape().n_outputs));
  }
}

}  // namespace

extern "C" {

int cuml_ensemble_forest_regress(void* handle, const rr_view* model,
                                 const rr_view* X, rr_deposit* out) {
  return cumlrkt::guarded(
      handle, {{"model", model}, {"X", X}}, [&](const raft::handle_t& h) {
        const auto used = cumlrkt::use_model<forest>(
            model, "model", forest_kind, cumlrkt::stream_of(h));
        require_one_output(*used);
        trimmed_when_full(h, [&] {
          if (used->shape().dtype == RR_DTYPE_FLOAT32) {
            regress<float>(h, *used, X, out);
          } else {
            regress<double>(h, *used, X, out);
          }
        });
      });
}

CUMLRKT_JOB(cuml_ensemble_forest_regress)
}
