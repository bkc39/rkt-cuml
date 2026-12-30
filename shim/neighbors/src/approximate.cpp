#include "approximate.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cuda/stream>
#include <cuml/common/distance_type.hpp>
#include <cuml/neighbors/knn.hpp>
#include <format>
#include <memory>
#include <mutex>
#include <raft/core/handle.hpp>
#include <string>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/model.hpp"
#include "cumlrkt/neighbors.h"
#include "cumlrkt/support.hpp"
#include "front_padded.hpp"
#include "knn_device.hpp"
#include "metrics.hpp"
#include "neighbors_model.hpp"
#include "raftrkt/deposit.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::neighbors {

namespace {

constexpr int32_t least_bits = 4;
constexpr int32_t most_bits = 8;
constexpr int64_t most_rbc_columns = 3;
constexpr int64_t least_cosine_flat_columns = 2;
constexpr int64_t bits_per_byte = 8;
constexpr int64_t wide_pq_columns = 128;
constexpr int64_t pq_dim_step = 32;

// cuVS 26.12's index<IdxT>::calculate_pq_dim, the pq_dim it builds with for
// M 0 (cpp/src/neighbors/ivf_pq_index.cu).
int64_t cuvs_pq_dim(int64_t d) {
  const int64_t halved = d >= wide_pq_columns ? d / 2 : d;
  const int64_t rounded = halved / pq_dim_step * pq_dim_step;
  if (rounded > 0) {
    return rounded;
  }
  return static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(halved)));
}

void require_whole_codes(const index_options& o, int64_t d) {
  const int64_t pq_dim = o.pq_dim == 0 ? cuvs_pq_dim(d) : o.pq_dim;
  if (pq_dim * o.n_bits % bits_per_byte == 0) {
    return;
  }
  const std::string shown =
      o.pq_dim == 0 ? std::format("{} (cuVS's choice for d = {})", pq_dim, d)
                    : std::format("{}", pq_dim);
  throw logic_error(std::format(
      "M: expected M times n-bits to be a multiple of 8, got {} times {}",
      shown, o.n_bits));
}

// cuML trains cuVS's codebooks of 2^n_bits centroids on every row when n is
// under 2 nlist, else on half of them, and cuVS 26.12 refuses more centroids
// than training rows (U-N29). The rule is Python cuML 26.12's.
void require_codebook_rows(const index_options& o, int64_t n) {
  const int64_t codes = int64_t{1} << o.n_bits;
  const int64_t halving = 2 * int64_t{o.nlist};
  const int64_t least = std::max(n, codes) < halving ? codes : 2 * codes;
  if (n < least) {
    throw logic_error(std::format(
        "algorithm 'ivfpq: X: expected at least {} rows for n-bits {} and "
        "nlist {}, got {}",
        least, o.n_bits, o.nlist, n));
  }
}

bool ivf(int32_t algorithm) {
  return algorithm == CUML_NEIGHBORS_ALGORITHM_IVFFLAT ||
         algorithm == CUML_NEIGHBORS_ALGORITHM_IVFPQ;
}

bool ivf_metric(int32_t metric) {
  return metric == CUML_NEIGHBORS_METRIC_SQEUCLIDEAN ||
         metric == CUML_NEIGHBORS_METRIC_EUCLIDEAN ||
         metric == CUML_NEIGHBORS_METRIC_COSINE ||
         metric == CUML_NEIGHBORS_METRIC_INNER_PRODUCT;
}

bool rbc_metric(int32_t metric) {
  return metric == CUML_NEIGHBORS_METRIC_EUCLIDEAN ||
         metric == CUML_NEIGHBORS_METRIC_HAVERSINE;
}

void require_algorithm(int32_t algorithm) {
  if (algorithm < CUML_NEIGHBORS_ALGORITHM_BRUTE ||
      algorithm > CUML_NEIGHBORS_ALGORITHM_RBC) {
    throw logic_error(std::format(
        "algorithm: expected {} (brute), {} (ivfflat), {} (ivfpq) or {} (rbc), "
        "got {}",
        CUML_NEIGHBORS_ALGORITHM_BRUTE, CUML_NEIGHBORS_ALGORITHM_IVFFLAT,
        CUML_NEIGHBORS_ALGORITHM_IVFPQ, CUML_NEIGHBORS_ALGORITHM_RBC,
        algorithm));
  }
}

void require_ivf_options(const index_options& o) {
  require_some("nlist", "list", o.nlist);
  require_some("nprobe", "list", o.nprobe);
  if (o.pq_dim < 0) {
    throw logic_error(std::format(
        "M: expected at least 0 (0: cuVS chooses), got {}", o.pq_dim));
  }
  if (o.n_bits < least_bits || o.n_bits > most_bits) {
    throw logic_error(
        std::format("n-bits: expected an integer from {} to {}, got {}",
                    least_bits, most_bits, o.n_bits));
  }
}

std::unique_ptr<ML::knnIndex> built_ivf(const raft::handle_t& handle,
                                        const matrix<float, int64_t>& x,
                                        const index_options& o) {
  auto index = std::make_unique<ML::knnIndex>();
  ML::IVFFlatParam flat;
  ML::IVFPQParam pq;
  ML::IVFParam& params = o.algorithm == CUML_NEIGHBORS_ALGORITHM_IVFFLAT
                             ? static_cast<ML::IVFParam&>(flat)
                             : static_cast<ML::IVFParam&>(pq);
  params.nlist = o.nlist;
  params.nprobe = o.nprobe;
  pq.M = o.pq_dim;
  pq.n_bits = o.n_bits;
  pq.usePrecomputedTables = false;
  ML::approx_knn_build_index(const_cast<raft::handle_t&>(handle), index.get(),
                             &params,
                             static_cast<ML::distance::DistanceType>(o.metric),
                             searched_p(o.metric, o.p), x.data,
                             static_cast<int>(x.n), static_cast<int>(x.d));
  return index;
}

}  // namespace

rbc_index built_rbc(const raft::handle_t& handle,
                    const matrix<float, int64_t>& x, int32_t metric) {
  static std::mutex build_lock;
  const std::lock_guard<std::mutex> lock{build_lock};
  const front_padded_window window;
  std::uintptr_t raw = 0;
  ML::rbc_build_index(handle, raw, x.data, x.n, x.d,
                      static_cast<ML::distance::DistanceType>(metric));
  return rbc_index(raw);
}

void require_algorithm_metric(int32_t algorithm, int32_t metric) {
  require_algorithm(algorithm);
  if (ivf(algorithm) && !ivf_metric(metric)) {
    throw logic_error(std::format(
        "metric: code {} is not supported by {}; expected {} (sqeuclidean), "
        "{} (euclidean), {} (cosine) or {} (inner-product)",
        metric, kind_of(algorithm).name, CUML_NEIGHBORS_METRIC_SQEUCLIDEAN,
        CUML_NEIGHBORS_METRIC_EUCLIDEAN, CUML_NEIGHBORS_METRIC_COSINE,
        CUML_NEIGHBORS_METRIC_INNER_PRODUCT));
  }
  if (algorithm == CUML_NEIGHBORS_ALGORITHM_RBC && !rbc_metric(metric)) {
    throw logic_error(std::format(
        "metric: code {} is not supported by rbc; expected {} (euclidean) or "
        "{} (haversine)",
        metric, CUML_NEIGHBORS_METRIC_EUCLIDEAN,
        CUML_NEIGHBORS_METRIC_HAVERSINE));
  }
}

void require_index_options(const index_options& o) {
  require_algorithm_metric(o.algorithm, o.metric);
  if (ivf(o.algorithm)) {
    require_ivf_options(o);
  }
}

void require_index_fits(const index_options& o, int64_t n, int64_t d) {
  if (o.algorithm == CUML_NEIGHBORS_ALGORITHM_RBC && d > most_rbc_columns) {
    throw logic_error(
        std::format("algorithm 'rbc: X: expected at most {} columns, got {}",
                    most_rbc_columns, d));
  }
  if (o.algorithm == CUML_NEIGHBORS_ALGORITHM_IVFFLAT &&
      o.metric == CUML_NEIGHBORS_METRIC_COSINE &&
      d < least_cosine_flat_columns) {
    throw logic_error(std::format(
        "metric 'cosine: algorithm 'ivfflat: X: expected at least {} columns, "
        "got {}",
        least_cosine_flat_columns, d));
  }
  if (ivf(o.algorithm) && o.nlist > n) {
    throw logic_error(std::format(
        "nlist: expected at most {} (the rows of X), got {}", n, o.nlist));
  }
  if (o.algorithm == CUML_NEIGHBORS_ALGORITHM_IVFPQ && o.pq_dim > d) {
    throw logic_error(std::format(
        "M: expected at most {} (the columns of X), got {}", d, o.pq_dim));
  }
  if (o.algorithm == CUML_NEIGHBORS_ALGORITHM_IVFPQ) {
    require_whole_codes(o, d);
    require_codebook_rows(o, n);
  }
}

// rbc_build_index news its index before building it and loses it on a throw
// (plans/upstream-bugs.md U-N15), so the two require_ calls here refuse every
// input its build refuses, and the index is owned the moment it returns.
std::unique_ptr<neighbors_model> built_model(const raft::handle_t& handle,
                                             const matrix<float, int64_t>& x,
                                             const index_options& o) {
  require_index_options(o);
  require_index_fits(o, x.n, x.d);
  const index_shape shape{x.n,     x.d,      o.metric, o.p,   o.algorithm,
                          o.nlist, o.pq_dim, o.n_bits, x.data};
  if (o.algorithm == CUML_NEIGHBORS_ALGORITHM_RBC) {
    rbc_index index = built_rbc(handle, x, o.metric);
    settle(handle);
    return std::make_unique<neighbors_model>(handle, shape, std::move(index));
  }
  std::unique_ptr<ML::knnIndex> index = built_ivf(handle, x, o);
  settle(handle);
  return std::make_unique<neighbors_model>(handle, shape, std::move(index));
}

int64_t publish_fit(const raft::handle_t& handle,
                    std::unique_ptr<buffer<float>>&& copy, int64_t n, int64_t d,
                    const index_options& o, const fit_deposits& into) {
  std::unique_ptr<neighbors_model> built =
      o.algorithm == CUML_NEIGHBORS_ALGORITHM_BRUTE
          ? nullptr
          : built_model(handle, {copy->data(), n, d}, o);
  const rr_view region =
      raftrkt::region(copy->data(), n, d, raftrkt::layout::row_major);
  settle(handle);
  raftrkt::deposit(into.out, "out", handle, std::move(copy), {region});
  if (!built) {
    return 0;
  }
  const int64_t bytes = built->opaque_bytes();
  cumlrkt::publish_model(into.model_out, "model-out", handle, std::move(built));
  return bytes;
}

void require_model_matches(const neighbors_model& m,
                           const matrix<float, int64_t>& x, int32_t metric,
                           double p) {
  if (m.shape.n != x.n || m.shape.d != x.d) {
    throw logic_error(std::format(
        "result: expected the index's {} rows of {} columns, got {} by {}",
        m.shape.n, m.shape.d, x.n, x.d));
  }
  if (m.shape.metric != metric) {
    throw logic_error(
        std::format("result: expected the index's metric code {}, got {}",
                    m.shape.metric, metric));
  }
  if (searched_p(m.shape.metric, m.shape.p) != searched_p(metric, p)) {
    throw logic_error(
        std::format("result: expected the index's p {}, got {}", m.shape.p, p));
  }
  if (m.shape.x != x.data) {
    throw logic_error(std::format(
        "result: expected the rows the index was built on, got other rows of "
        "{} by {}",
        x.n, x.d));
  }
}

void ivf_finish(search_parts& found, int64_t m, int64_t width, bool descending,
                const char* name, cuda::stream_ref stream) {
  const padded_row padded =
      first_padded_row(found.distances.data(), m, width, stream);
  if (padded.row >= 0) {
    throw logic_error(std::format(
        "{}: row {}: the probed lists hold {} rows, fewer than {}; raise "
        "#:nprobe or lower #:nlist",
        name, padded.row, padded.held, width));
  }
  sort_rows(found.distances.data(), found.indices.data(), m, width, descending,
            stream);
}

search_parts ivf_searched(const raft::handle_t& handle, neighbors_model& model,
                          float* query, int64_t m, int64_t width,
                          const char* name) {
  const cuda::stream_ref stream = stream_of(handle);
  search_parts found{scratch<float>(m * width, stream),
                     scratch<int64_t>(m * width, stream)};
  ML::approx_knn_search(const_cast<raft::handle_t&>(handle),
                        found.distances.data(), found.indices.data(),
                        model.ivf.get(), static_cast<int>(width), query,
                        static_cast<int>(m));
  ivf_finish(found, m, width,
             model.shape.metric == CUML_NEIGHBORS_METRIC_INNER_PRODUCT, name,
             stream);
  settle(handle);
  return found;
}

search_parts rbc_searched(const raft::handle_t& handle,
                          const neighbors_model& model, const float* query,
                          int64_t m, int64_t width) {
  const cuda::stream_ref stream = stream_of(handle);
  search_parts found{scratch<float>(m * width, stream),
                     scratch<int64_t>(m * width, stream)};
  ML::rbc_knn_query(handle, model.rbc.get(), static_cast<uint32_t>(width),
                    query, static_cast<uint32_t>(m), model.shape.d,
                    found.indices.data(), found.distances.data());
  settle(handle);
  return found;
}

}  // namespace cumlrkt::neighbors
