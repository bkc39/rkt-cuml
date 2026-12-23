#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/exec_policy.hpp>
#include <utility>
#include <vector>

#include "cumlrkt/common.hpp"
#include "cumlrkt/limits.hpp"
#include "cumlrkt/support.hpp"
#include "radius_device.hpp"

namespace cumlrkt::neighbors {

namespace {

constexpr double unit_roundoff = 0x1p-24;
constexpr double norm_slack = 0x1p-19;
constexpr double radius_slack = 0x1p-20;
constexpr double subnormal_slack = 0x1p-70;
constexpr int64_t gamma_terms = 3;
constexpr int column_bits = 32;
constexpr int64_t column_mask = (int64_t{1} << column_bits) - 1;

float rounded_up(double v) {
  const auto f = static_cast<float>(v);
  return static_cast<double>(f) < v
             ? std::nextafter(f, std::numeric_limits<float>::infinity())
             : f;
}

struct squared_norm {
  const float* x;
  int64_t d;

  __device__ double operator()(int64_t i) const {
    const float* row = x + (i * d);
    double s = 0.0;
    for (int64_t c = 0; c < d; ++c) {
      s += static_cast<double>(__fmul_rn(row[c], row[c]));
    }
    return s;
  }
};

struct rebase {
  const int64_t* indptr;
  int64_t* out;

  __device__ void operator()(int64_t i) const {
    out[i] = indptr[i] - indptr[0];
  }
};

__device__ float squared_distance(const float* q, const float* x, int64_t d) {
  float s = 0.0F;
  for (int64_t c = 0; c < d; ++c) {
    const float diff = __fsub_rn(q[c], x[c]);
    s = __fadd_rn(s, __fmul_rn(diff, diff));
  }
  return s;
}

struct row_pairs {
  radius_pairs p;
  const int64_t* indptr;
  const int64_t* candidates;

  [[nodiscard]] __device__ bool kept(int64_t i, int64_t j, float& s) const {
    if (p.self && j == p.first_row + i) {
      return false;
    }
    s = squared_distance(p.query + (i * p.d), p.x + (j * p.d), p.d);
    return s <= p.e2;
  }
};

struct count_kept {
  row_pairs rows;
  int64_t* counts;

  __device__ void operator()(int64_t i) const {
    int64_t held = 0;
    float s = 0.0F;
    for (int64_t e = rows.indptr[i]; e < rows.indptr[i + 1]; ++e) {
      held += rows.kept(i, rows.candidates[e], s) ? 1 : 0;
    }
    counts[i] = held;
  }
};

struct fill_kept {
  row_pairs rows;
  radius_fill into;

  __device__ void operator()(int64_t i) const {
    const int64_t row = rows.p.first_row + i;
    int64_t at = into.offsets[row];
    float s = 0.0F;
    for (int64_t e = rows.indptr[i]; e < rows.indptr[i + 1]; ++e) {
      const int64_t j = rows.candidates[e];
      if (rows.kept(i, j, s)) {
        into.keys[at] = (row << column_bits) | j;
        into.data[at] = into.distance ? __fsqrt_rn(s) : 1.0F;
        ++at;
      }
    }
  }
};

struct narrowed_offset {
  const int64_t* offsets;
  int32_t* indptr;

  __device__ void operator()(int64_t i) const {
    indptr[i] = static_cast<int32_t>(offsets[i]);
  }
};

struct column_of {
  const int64_t* keys;
  int32_t* indices;

  __device__ void operator()(int64_t e) const {
    indices[e] = static_cast<int32_t>(keys[e] & column_mask);
  }
};

}  // namespace

float pruning_allowance(double largest_norm, int64_t d, float radius) {
  const double k = static_cast<double>(d + gamma_terms) * unit_roundoff;
  const double gamma = k / (1.0 - k);
  constexpr double landmark_terms = 4.0;
  return rounded_up((((landmark_terms * std::sqrt(gamma)) + norm_slack) *
                     largest_norm) +
                    (radius_slack * static_cast<double>(radius)) +
                    subnormal_slack);
}

float searched_radius(float radius, float allowance) {
  return rounded_up(static_cast<double>(radius) +
                    static_cast<double>(allowance));
}

bool reaches_padding(float searched) {
  const float squared = searched * searched;
  return squared >= padding_sentinel;
}

double largest_squared_norm(const float* x, int64_t n, int64_t d,
                            rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> rows(0);
  return thrust::transform_reduce(rmm::exec_policy(stream), rows, rows + n,
                                  squared_norm{x, d}, 0.0,
                                  thrust::maximum<double>());
}

std::vector<int64_t> candidate_batches(const std::vector<int64_t>& indptr,
                                       int64_t budget) {
  const auto m = static_cast<int64_t>(indptr.size()) - 1;
  std::vector<int64_t> bounds{0};
  int64_t first = 0;
  while (first < m) {
    const auto past = std::upper_bound(indptr.begin() + first + 1,
                                       indptr.end(), indptr[first] + budget);
    const int64_t last = std::max(first + 1, (past - indptr.begin()) - 1);
    bounds.push_back(last);
    first = last;
  }
  return bounds;
}

void rebased(const int64_t* indptr, int64_t count, int64_t* out,
             rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + count,
                   rebase{indptr, out});
}

void kept_counts(const radius_pairs& p, const int64_t* candidate_indptr,
                 const int64_t* candidates, int64_t rows, int64_t* counts,
                 rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + rows,
                   count_kept{{p, candidate_indptr, candidates}, counts});
}

void kept_fill(const radius_pairs& p, const int64_t* candidate_indptr,
               const int64_t* candidates, int64_t rows, const radius_fill& into,
               rmm::cuda_stream_view stream) {
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + rows,
                   fill_kept{{p, candidate_indptr, candidates}, into});
}

int64_t kept_offsets(int64_t* counts, int64_t m,
                     rmm::cuda_stream_view stream) {
  thrust::exclusive_scan(rmm::exec_policy(stream), counts, counts + m + 1,
                         counts, int64_t{0});
  return read_one(counts, m, stream);
}

void require_graph_entries(int64_t nnz) {
  if (nnz > most_index) {
    throw logic_error(std::format(
        "radius: the graph would hold {} entries, more than {}; lower #:radius",
        nnz, most_index));
  }
}

graph_parts sorted_graph(const int64_t* offsets, buffer<int64_t>&& keys,
                         buffer<float>&& data, int64_t m,
                         rmm::cuda_stream_view stream) {
  const auto nnz = static_cast<int64_t>(keys.size());
  thrust::sort_by_key(rmm::exec_policy(stream), keys.begin(), keys.end(),
                      data.begin());
  graph_parts g{scratch<int32_t>(m + 1, stream), scratch<int32_t>(nnz, stream),
                std::move(data)};
  const thrust::counting_iterator<int64_t> cells(0);
  thrust::for_each(rmm::exec_policy(stream), cells, cells + m + 1,
                   narrowed_offset{offsets, g.indptr.data()});
  thrust::for_each(rmm::exec_policy(stream), cells, cells + nnz,
                   column_of{keys.data(), g.indices.data()});
  return g;
}

}  // namespace cumlrkt::neighbors
