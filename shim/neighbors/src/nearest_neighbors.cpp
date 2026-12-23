#include <cstdint>
#include <cuml/common/distance_type.hpp>
#include <cuml/neighbors/knn.hpp>
#include <format>
#include <memory>
#include <optional>
#include <raft/core/handle.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/common.hpp"
#include "cumlrkt/neighbors.h"
#include "cumlrkt/support.hpp"
#include "knn_checks.hpp"
#include "knn_device.hpp"
#include "metrics.hpp"
#include "raftrkt/csr.hpp"
#include "raftrkt/deposit.hpp"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::neighbors {

namespace {

template <typename T>
struct staged {
  std::optional<buffer<T>> owned;
  matrix<T, int64_t> rows;
};

template <typename T>
staged<T> staged_rows(const rr_view* view, const char* name,
                      rmm::cuda_stream_view stream) {
  const rr_view& v = *raftrkt::require(view, name);
  if (v.rank != 2) {
    throw logic_error(
        std::format("{}: expected a matrix, got rank {}", name, v.rank));
  }
  const int64_t n = v.shape[0];
  const int64_t d = v.shape[1];
  require_index(name, n, d);
  require_some(name, "row", n);
  require_some(name, "column", d);
  if (raftrkt::has_layout(v, raftrkt::layout::row_major)) {
    return {std::nullopt, rows_of<T, int64_t>(view, name, n, d)};
  }
  raftrkt::detail::require_bound<2>(view, name, raftrkt::dtype_code<T>);
  buffer<T> owned = scratch<T>(n * d, stream);
  strided_rows<T, T>(static_cast<const T*>(v.data), n, d, v.strides[0],
                     v.strides[1], owned.data(), stream);
  T* data = owned.data();
  return {std::move(owned), {data, n, d}};
}

template <typename T>
buffer<float> narrowed(const matrix<T, int64_t>& x,
                       rmm::cuda_stream_view stream) {
  buffer<float> out = scratch<float>(x.n * x.d, stream);
  narrowed_rows(x.data, x.n, x.d, x.d, 1, out.data(), stream);
  return out;
}

template <typename T>
float* searchable(const staged<T>& q, std::optional<buffer<float>>& copy,
                  rmm::cuda_stream_view stream) {
  if constexpr (std::is_same_v<T, float>) {
    return q.rows.data;
  } else {
    return copy.emplace(narrowed(q.rows, stream)).data();
  }
}

void require_metric(int32_t metric) {
  if (!accepted_metric(metric)) {
    throw logic_error(std::format(
        "metric: expected a distance code dense brute force accepts, got {}",
        metric));
  }
}

struct measure {
  int32_t metric;
  double p;
};

template <typename T>
std::unique_ptr<buffer<float>> narrowed_checked(const matrix<T, int64_t>& x,
                                                const measure& m,
                                                rmm::cuda_stream_view stream) {
  if constexpr (std::is_same_v<T, float>) {
    require_rows("X", x, m.metric, m.p, stream);
    return std::make_unique<buffer<float>>(narrowed(x, stream));
  } else {
    require_bounded("X", x, stream);
    auto copy = std::make_unique<buffer<float>>(narrowed(x, stream));
    require_rows("X", matrix<float, int64_t>{copy->data(), x.n, x.d}, m.metric,
                 m.p, stream);
    return copy;
  }
}

template <typename T>
void fit_into(const raft::handle_t& handle, const rr_view* view,
              rr_deposit* out, const measure& m) {
  const rmm::cuda_stream_view stream = stream_of(handle);
  const staged<T> x = staged_rows<T>(view, "X", stream);
  require_shaped("X", m.metric, x.rows.d);
  std::unique_ptr<buffer<float>> copy = narrowed_checked(x.rows, m, stream);
  const rr_view region = raftrkt::region(copy->data(), x.rows.n, x.rows.d,
                                         raftrkt::layout::row_major);
  settle(handle);
  raftrkt::deposit(out, "out", handle, std::move(copy), {region});
}

struct search_parts {
  buffer<float> distances;
  buffer<int64_t> indices;
};

struct search {
  int32_t k;
  int32_t metric;
  double p;
  int32_t layout;
};

void require_layout(int32_t layout) {
  if (layout != CUML_NEIGHBORS_LAYOUT_MATRICES &&
      layout != CUML_NEIGHBORS_LAYOUT_CONNECTIVITY &&
      layout != CUML_NEIGHBORS_LAYOUT_DISTANCE) {
    throw logic_error(std::format(
        "layout: expected {} (matrices), {} (connectivity) or {} (distance), "
        "got {}",
        CUML_NEIGHBORS_LAYOUT_MATRICES, CUML_NEIGHBORS_LAYOUT_CONNECTIVITY,
        CUML_NEIGHBORS_LAYOUT_DISTANCE, layout));
  }
}

search_parts searched(const raft::handle_t& handle,
                      const matrix<float, int64_t>& x, float* query, int64_t m,
                      const search& s, bool self) {
  const rmm::cuda_stream_view stream = stream_of(handle);
  const int64_t width = s.k + (self ? 1 : 0);
  require_index("result", m, width);
  search_parts found{scratch<float>(m * width, stream),
                     scratch<int64_t>(m * width, stream)};
  std::vector<float*> input{x.data};
  std::vector<int> sizes{static_cast<int>(x.n)};
  ML::brute_force_knn(handle, input, sizes, static_cast<int>(x.d), query,
                      static_cast<int>(m), found.indices.data(),
                      found.distances.data(), static_cast<int>(width), true,
                      true, static_cast<ML::distance::DistanceType>(s.metric),
                      searched_p(s.metric, s.p));
  // Inputs that could give a NaN are refused, so a NaN here is cuVS rounding
  // J below 0 for near-identical rows (plans/upstream-bugs.md U-N10).
  if (s.metric == CUML_NEIGHBORS_METRIC_JENSENSHANNON) {
    zero_nan(found.distances.data(), m * width, stream);
  }
  settle(handle);
  if (!self) {
    return found;
  }
  search_parts kept{scratch<float>(m * s.k, stream),
                    scratch<int64_t>(m * s.k, stream)};
  drop_self(found.distances.data(), found.indices.data(), m, s.k,
            kept.distances.data(), kept.indices.data(), stream);
  return kept;
}

void deposit_graph(const raft::handle_t& handle, const search_parts& found,
                   int64_t m, int64_t n, const search& s, rr_deposit* out) {
  auto owned = std::make_unique<graph_parts>(
      graph_of(found.distances.data(), found.indices.data(), m, s.k, n,
               s.layout == CUML_NEIGHBORS_LAYOUT_DISTANCE, stream_of(handle)));
  int32_t* const indptr = owned->indptr.data();
  int32_t* const indices = owned->indices.data();
  float* const data = owned->data.data();
  settle(handle);
  raftrkt::deposit_csr(out, "out", handle, std::move(owned), indptr, m, indices,
                       data, m * s.k);
}

void deposit_found(const raft::handle_t& handle, search_parts found, int64_t m,
                   int64_t n, const search& s, rr_deposit* out) {
  if (s.layout != CUML_NEIGHBORS_LAYOUT_MATRICES) {
    deposit_graph(handle, found, m, n, s, out);
    return;
  }
  const int64_t k = s.k;
  require_in_range(found.indices.data(), m * k, n, stream_of(handle));
  auto owned = std::make_unique<search_parts>(std::move(found));
  const rr_view distances = raftrkt::region(owned->distances.data(), m, k,
                                            raftrkt::layout::row_major);
  const rr_view indices =
      raftrkt::region(owned->indices.data(), m, k, raftrkt::layout::row_major);
  settle(handle);
  raftrkt::deposit(out, "out", handle, std::move(owned), {distances, indices});
}

template <typename T>
void kneighbors_into(const raft::handle_t& handle,
                     const matrix<float, int64_t>& x, const rr_view* view,
                     rr_deposit* out, const search& s) {
  const rmm::cuda_stream_view stream = stream_of(handle);
  const staged<T> q = staged_rows<T>(view, "X", stream);
  if (q.rows.d != x.d) {
    throw logic_error(
        std::format("X: expected {} columns, got {}", x.d, q.rows.d));
  }
  require_at_most("n-neighbors", s.k, x.n);
  require_index("result", q.rows.n, s.k);
  require_bounded("X", q.rows, stream);
  require_searchable("X", q.rows, s.metric, stream);
  std::optional<buffer<float>> copy;
  float* const query = searchable(q, copy, stream);
  if (overflow_checked(s.metric, s.p)) {
    require_minkowski_sums(
        "X", largest_magnitude(query, q.rows.n * q.rows.d, stream), s.p, x.d);
  }
  search_parts found = searched(handle, x, query, q.rows.n, s, false);
  deposit_found(handle, std::move(found), q.rows.n, x.n, s, out);
}

void self_kneighbors_into(const raft::handle_t& handle,
                          const matrix<float, int64_t>& x, rr_deposit* out,
                          const search& s) {
  require_at_most("n-neighbors", s.k, x.n - 1);
  search_parts found = searched(handle, x, x.data, x.n, s, true);
  deposit_found(handle, std::move(found), x.n, x.n, s, out);
}

}  // namespace

}  // namespace cumlrkt::neighbors

extern "C" {

int cuml_neighbors_fit(void* handle, const rr_view* x, rr_deposit* out,
                       int32_t metric, double p) {
  return cumlrkt::guarded(handle, {{"X", x}}, [&](const raft::handle_t& h) {
    rr_deposit* const into = raftrkt::require(out, "out");
    cumlrkt::neighbors::require_metric(metric);
    cumlrkt::neighbors::require_minkowski_p(metric, p);
    cumlrkt::on_floats(x, "X", [&](auto tag) {
      cumlrkt::neighbors::fit_into<decltype(tag)>(h, x, into, {metric, p});
    });
  });
}

CUMLRKT_JOB(cuml_neighbors_fit)

int cuml_neighbors_kneighbors(void* handle, const rr_view* fitted,
                              const rr_view* query, rr_deposit* out, int32_t k,
                              int32_t metric, double p, int32_t layout) {
  return cumlrkt::guarded(
      handle, {{"result", fitted}, {"X", query}}, [&](const raft::handle_t& h) {
        rr_deposit* const into = raftrkt::require(out, "out");
        cumlrkt::neighbors::require_layout(layout);
        cumlrkt::neighbors::require_metric(metric);
        cumlrkt::neighbors::require_minkowski_p(metric, p);
        cumlrkt::require_some("n-neighbors", "neighbour", k);
        const cumlrkt::matrix<float, int64_t> x =
            cumlrkt::rows_of<float, int64_t>(
                fitted, "result", raftrkt::any_extent, raftrkt::any_extent);
        cumlrkt::require_index("result", x.n, x.d);
        cumlrkt::require_some("result", "row", x.n);
        cumlrkt::require_some("result", "column", x.d);
        cumlrkt::neighbors::require_shaped("result", metric, x.d);
        cumlrkt::neighbors::require_rows("result", x, metric, p,
                                         cumlrkt::stream_of(h));
        const cumlrkt::neighbors::search s{k, metric, p, layout};
        if (query == nullptr) {
          cumlrkt::neighbors::self_kneighbors_into(h, x, into, s);
          return;
        }
        cumlrkt::on_floats(query, "X", [&](auto tag) {
          cumlrkt::neighbors::kneighbors_into<decltype(tag)>(h, x, query, into,
                                                             s);
        });
      });
}

CUMLRKT_JOB(cuml_neighbors_kneighbors)
}
