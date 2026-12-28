#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/host_bytes.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_model.hpp"
#include "forest_publish.hpp"
#include "forest_reader.hpp"
#include "forest_scan.hpp"
#include "raftrkt/job.hpp"

namespace {

using cumlrkt::guarded;
using cumlrkt::stream_of;
using cumlrkt::ensemble::forest;
using cumlrkt::ensemble::forest_kind;
using cumlrkt::ensemble::publish_forest;
using raftrkt::require;

std::unique_ptr<treelite::Model> checked_forest(uint64_t ticket) {
  const cumlrkt::host_bytes bytes = cumlrkt::held_host_bytes(ticket, "bytes");
  const std::span<const char> span(bytes.data.get(), bytes.length);
  static_cast<void>(cumlrkt::ensemble::scan_forest("bytes", span));
  return cumlrkt::ensemble::read_scanned_forest(span);
}

}  // namespace

extern "C" {

int cuml_ensemble_forest_load(void* handle, uint64_t bytes, rr_deposit* model,
                              int32_t* dtype, int32_t* task, int64_t* n_trees,
                              int64_t* n_features, int64_t* n_outputs,
                              int64_t* leaf_size, int64_t* opaque_bytes) {
  return guarded(handle, {}, [&](const raft::handle_t& h) {
    rr_deposit* const out = require(model, "model");
    publish_forest(out, h, std::make_unique<forest>(h, checked_forest(bytes)),
                   {dtype, task, n_trees, n_features, n_outputs, leaf_size,
                    opaque_bytes});
  });
}

int cuml_ensemble_forest_dump(void* handle, const rr_view* model,
                              uint64_t into) {
  return guarded(handle, {{"model", model}}, [&](const raft::handle_t& h) {
    const auto used =
        cumlrkt::use_model<forest>(model, "model", forest_kind, stream_of(h));
    cumlrkt::replace_host_bytes(
        into, "bytes", cumlrkt::adopted_host_bytes(used->serialized()));
  });
}

CUMLRKT_JOB(cuml_ensemble_forest_load)
CUMLRKT_JOB(cuml_ensemble_forest_dump)
}
