#include <cmath>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

#include "approximate.hpp"
#include "cumlrkt/common.hpp"
#include "cumlrkt/neighbors.h"
#include "cumlrkt/support.hpp"
#include "knn_checks.hpp"
#include "knn_device.hpp"
#include "neighbors_model.hpp"
#include "radius_device.hpp"
#include "raftrkt/csr.hpp"
#include "raftrkt/deposit.hpp"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"
#include "result_checks.hpp"

namespace cumlrkt::neighbors {

namespace {

constexpr int64_t most_radius_columns = 3;

void require_radius_layout(int32_t layout) {
  if (layout != CUML_NEIGHBORS_LAYOUT_CONNECTIVITY &&
      layout != CUML_NEIGHBORS_LAYOUT_DISTANCE) {
    throw logic_error(std::format(
        "layout: expected {} (connectivity) or {} (distance), got {}",
        CUML_NEIGHBORS_LAYOUT_CONNECTIVITY, CUML_NEIGHBORS_LAYOUT_DISTANCE,
        layout));
  }
}

void require_radius_metric(int32_t metric) {
  if (metric != CUML_NEIGHBORS_METRIC_EUCLIDEAN) {
    throw logic_error(std::format(
        "metric: expected {} (euclidean) for a radius search, got {}",
        CUML_NEIGHBORS_METRIC_EUCLIDEAN, metric));
  }
}

float radius_of(double radius) {
  const auto r = static_cast<float>(radius);
  if (!std::isfinite(radius) || radius <= 0.0 || !std::isfinite(r) ||
      r <= 0.0F) {
    throw logic_error(
        std::format("radius: expected a positive finite real whose float32 "
                    "rounding is positive and finite, got {}",
                    printed(radius)));
  }
  return r;
}

void require_radius_columns(int64_t d) {
  if (d > most_radius_columns) {
    throw logic_error(std::format(
        "result: expected at most {} columns for a radius search, got {}",
        most_radius_columns, d));
  }
}

struct radius_search {
  double radius;
  float r32;
  bool distance;
};

struct searched_rows {
  const float* rows;
  int64_t m;
  bool self;
};

float checked_searched(const raft::handle_t& h, const matrix<float, int64_t>& x,
                       const radius_search& s) {
  const float allowance = pruning_allowance(
      std::sqrt(largest_squared_norm(x.data, x.n, x.d, stream_of(h))), x.d,
      s.r32);
  const float searched = searched_radius(s.r32, allowance);
  if (reaches_padding(searched)) {
    throw logic_error(std::format(
        "radius: {} plus the ball cover's rounding allowance {} is at least "
        "{}; lower #:radius or centre X",
        printed(s.radius), printed(static_cast<double>(allowance)),
        printed(static_cast<double>(padded_radius_bound))));
  }
  return searched;
}

void radius_rows(const raft::handle_t& h, const matrix<float, int64_t>& x,
                 const neighbors_model* model, const searched_rows& q,
                 rr_deposit* out, const radius_search& s) {
  const float searched = checked_searched(h, x, s);
  const bool indexed = model != nullptr &&
                       model->shape.algorithm == CUML_NEIGHBORS_ALGORITHM_RBC;
  const rbc_index temporary =
      indexed ? rbc_index() : built_rbc(h, x, CUML_NEIGHBORS_METRIC_EUCLIDEAN);
  const std::uintptr_t index = indexed ? model->rbc.get() : temporary.get();
  const float e2 = s.r32 * s.r32;
  auto owned = std::make_unique<graph_parts>(
      radius_graph_of(h, index,
                      {.x = x.data,
                       .n = x.n,
                       .d = x.d,
                       .query = q.rows,
                       .m = q.m,
                       .self = q.self,
                       .searched = searched,
                       .e2 = e2,
                       .distance = s.distance,
                       .budget = most_radius_candidates}));
  const auto nnz = static_cast<int64_t>(owned->indices.size());
  int32_t* const indptr = owned->indptr.data();
  int32_t* const indices = owned->indices.data();
  float* const data = owned->data.data();
  settle(h);
  raftrkt::deposit_csr(out, "out", h, std::move(owned), indptr, q.m, indices,
                       data, nnz);
}

template <typename T>
void radius_query_into(const raft::handle_t& h, const matrix<float, int64_t>& x,
                       const neighbors_model* model, const rr_view* view,
                       rr_deposit* out, const radius_search& s) {
  const rmm::cuda_stream_view stream = stream_of(h);
  const staged<T> q = staged_rows<T>(view, "X", stream);
  if (q.rows.d != x.d) {
    throw logic_error(
        std::format("X: expected {} columns, got {}", x.d, q.rows.d));
  }
  require_bounded("X", q.rows, stream);
  require_searchable("X", q.rows, CUML_NEIGHBORS_METRIC_EUCLIDEAN, stream);
  std::optional<buffer<float>> copy;
  float* const query = searchable(q, copy, stream);
  radius_rows(h, x, model, {query, q.rows.n, false}, out, s);
}

struct radius_request {
  int32_t metric;
  double radius;
  int32_t layout;
  int32_t algorithm;
};

void radius_graph(const raft::handle_t& h, const indexed_result& result,
                  const rr_view* query, rr_deposit* out,
                  const radius_request& request) {
  const int32_t metric = request.metric;
  const double radius = request.radius;
  const int32_t layout = request.layout;
  const int32_t algorithm = request.algorithm;
  require_radius_layout(layout);
  require_radius_metric(metric);
  const radius_search s{radius, radius_of(radius),
                        layout == CUML_NEIGHBORS_LAYOUT_DISTANCE};
  require_algorithm_metric(algorithm, metric);
  checked_result(
      h, result, {algorithm, metric, 0.0},
      [&](const matrix<float, int64_t>& x, const neighbors_model* model) {
        require_rows("result", x, metric, 0.0, stream_of(h));
        require_radius_columns(x.d);
        if (query == nullptr) {
          radius_rows(h, x, model, {x.data, x.n, true}, out, s);
          return;
        }
        on_floats(query, "X", [&](auto tag) {
          radius_query_into<decltype(tag)>(h, x, model, query, out, s);
        });
      });
}

}  // namespace

}  // namespace cumlrkt::neighbors

extern "C" {

int cuml_neighbors_radius_graph(void* handle, const rr_view* fitted,
                                const rr_view* model, const rr_view* query,
                                rr_deposit* out, int32_t metric, double radius,
                                int32_t layout, int32_t algorithm) {
  return cumlrkt::guarded(
      handle, {{"result", fitted}, {"model", model}, {"X", query}},
      [&](const raft::handle_t& h) {
        cumlrkt::neighbors::radius_graph(h, {.fitted = fitted, .model = model},
                                         query, raftrkt::require(out, "out"),
                                         {.metric = metric,
                                          .radius = radius,
                                          .layout = layout,
                                          .algorithm = algorithm});
      });
}

CUMLRKT_JOB(cuml_neighbors_radius_graph)
}
