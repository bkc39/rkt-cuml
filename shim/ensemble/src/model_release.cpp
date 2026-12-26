#include <cstddef>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "raftrkt/job.hpp"

extern "C" {

int cuml_ensemble_model_release(void* handle, const rr_view* model) {
  return cumlrkt::guarded(
      handle, {{"model", model}}, [&](const raft::handle_t& /*h*/) {
        static_cast<void>(cumlrkt::any_model(model, "model").release());
      });
}

CUMLRKT_JOB(cuml_ensemble_model_release)
}
