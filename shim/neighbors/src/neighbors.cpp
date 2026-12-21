#include "cumlrkt/neighbors.h"

#include "cumlrkt/common.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "raftrkt/job.hpp"

extern "C" {

const char* cuml_neighbors_last_error(void) {
  return cumlrkt::last_error_slot().message.data();
}

int cuml_neighbors_last_error_kind(void) {
  return static_cast<int>(cumlrkt::last_error_slot().kind);
}

int cuml_neighbors_check_abi(const rr_abi_tag* loaded) {
  return cumlrkt::check_abi(loaded);
}

const char* cuml_neighbors_libcuml_version(void) {
  return cumlrkt::libcuml_release.data();
}
int cuml_neighbors_model_release(void* handle, const rr_view* model) {
  return cumlrkt::guarded(
      handle, {{"model", model}}, [&](const raft::handle_t& /*h*/) {
        static_cast<void>(cumlrkt::any_model(model, "model").release());
      });
}

CUMLRKT_JOB(cuml_neighbors_model_release)
}
