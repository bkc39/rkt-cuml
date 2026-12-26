#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/host_bytes.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_model.hpp"
#include "forest_reader.hpp"
#include "forest_scan.hpp"
#include "raftrkt/job.hpp"

namespace {

using cumlrkt::guarded;
using cumlrkt::stream_of;
using cumlrkt::ensemble::forest;
using cumlrkt::ensemble::forest_kind;
using cumlrkt::ensemble::forest_shape;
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
    auto loaded = std::make_unique<forest>(h, checked_forest(bytes));
    const forest_shape shape = loaded->shape();
    *require(dtype, "dtype") = shape.dtype;
    *require(task, "task") = shape.task;
    *require(n_trees, "n-trees") = shape.n_trees;
    *require(n_features, "n-features") = shape.n_features;
    *require(n_outputs, "n-outputs") = shape.n_outputs;
    *require(leaf_size, "leaf-size") = shape.leaf_size;
    *require(opaque_bytes, "opaque-bytes") = loaded->opaque_bytes();
    cumlrkt::publish_model(out, "model", h, std::move(loaded));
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
