#include <cstdint>
#include <nvforest/detail/postprocessor.hpp>
#include <nvforest/infer_kind.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include "cumlrkt/device.cuh"
#include "forest_leaves.hpp"

namespace cumlrkt::ensemble {

namespace {

template <typename T>
struct number_leaf {
  const T* written;
  int64_t trees;
  const uint8_t* one_node;
  int32_t* ids;

  __device__ void operator()(int64_t i) const {
    ids[i] = one_node[i % trees] != 0 ? 0 : static_cast<int32_t>(written[i]);
  }
};

template <typename T>
__device__ const T* values_of(const leaf_values<T>& forest, const int32_t* ids,
                              int64_t row, int64_t tree) {
  const int64_t id = ids[(row * forest.trees) + tree];
  return forest.values + forest.leaves[forest.roots[tree] + id];
}

template <typename T>
struct gather_leaf {
  leaf_values<T> forest;
  const int32_t* ids;
  T* out;

  __device__ void operator()(int64_t i) const {
    const int64_t leaf = i / forest.leaf_size;
    out[i] = values_of(forest, ids, leaf / forest.trees,
                       leaf % forest.trees)[i % forest.leaf_size];
  }
};

template <typename T>
struct sum_output {
  leaf_values<T> forest;
  int64_t outputs;
  const int32_t* ids;
  T* sums;

  __device__ void operator()(int64_t i) const {
    const int64_t row = i / outputs;
    const int64_t output = i % outputs;
    const bool vector_leaves = forest.leaf_size > 1;
    const int64_t first = vector_leaves ? 0 : output;
    const int64_t step = vector_leaves ? 1 : outputs;
    const int64_t value = vector_leaves ? output : 0;
    T sum{0};
    for (int64_t tree = first; tree < forest.trees; tree += step) {
      sum += values_of(forest, ids, row, tree)[value];
    }
    sums[i] = sum;
  }
};

template <typename T>
struct postprocess_row {
  nvforest::postprocessor<T> apply;
  const T* base_scores;
  int64_t outputs;
  T* sums;
  T* out;

  __device__ void operator()(int64_t row) const {
    apply(nvforest::infer_kind::default_kind, sums + (row * outputs),
          static_cast<uint32_t>(outputs), base_scores, out + (row * outputs));
  }
};

}  // namespace

template <typename T>
void number_leaves(const raft::handle_t& handle, const T* written, int64_t rows,
                   int64_t trees, const uint8_t* one_node, int32_t* ids) {
  each(handle, rows * trees, number_leaf<T>{written, trees, one_node, ids});
}

template <typename T>
void gather_leaves(const raft::handle_t& handle, const leaf_values<T>& forest,
                   const int32_t* ids, int64_t rows, T* out) {
  each(handle, rows * forest.trees * forest.leaf_size,
       gather_leaf<T>{forest, ids, out});
}

template <typename T>
void sum_leaves(const raft::handle_t& handle, const leaf_values<T>& forest,
                const aggregation<T>& how, const int32_t* ids, int64_t rows,
                T* out) {
  rmm::device_uvector<T> sums(rows * how.outputs,
                              raft::resource::get_cuda_stream(handle));
  each(handle, rows * how.outputs,
       sum_output<T>{forest, how.outputs, ids, sums.data()});
  each(handle, rows,
       postprocess_row<T>{
           nvforest::postprocessor<T>(how.row, how.element, how.average_factor,
                                      how.constant),
           how.base_scores, how.outputs, sums.data(), out});
}

template void number_leaves<float>(const raft::handle_t&, const float*, int64_t,
                                   int64_t, const uint8_t*, int32_t*);
template void number_leaves<double>(const raft::handle_t&, const double*,
                                    int64_t, int64_t, const uint8_t*, int32_t*);
template void gather_leaves<float>(const raft::handle_t&,
                                   const leaf_values<float>&, const int32_t*,
                                   int64_t, float*);
template void gather_leaves<double>(const raft::handle_t&,
                                    const leaf_values<double>&, const int32_t*,
                                    int64_t, double*);
template void sum_leaves<float>(const raft::handle_t&,
                                const leaf_values<float>&,
                                const aggregation<float>&, const int32_t*,
                                int64_t, float*);
template void sum_leaves<double>(const raft::handle_t&,
                                 const leaf_values<double>&,
                                 const aggregation<double>&, const int32_t*,
                                 int64_t, double*);

}  // namespace cumlrkt::ensemble
