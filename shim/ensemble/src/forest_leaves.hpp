#pragma once

#include <cstdint>
#include <nvforest/postproc_ops.hpp>
#include <raft/core/handle.hpp>

namespace cumlrkt::ensemble {

// Leaf ids as nvForest writes them, made int32. A tree of one node has the
// only leaf 0; nvForest splits that node in two and numbers the halves.
template <typename T>
void number_leaves(const raft::handle_t& handle, const T* written, int64_t rows,
                   int64_t trees, const uint8_t* one_node, int32_t* ids);

// Tree t's node n is node roots[t] + n of the forest; its leaf's values start
// at leaves[roots[t] + n].
template <typename T>
struct leaf_values {
  const int64_t* roots;
  const int64_t* leaves;
  const T* values;
  int64_t trees;
  int64_t leaf_size;
};

template <typename T>
void gather_leaves(const raft::handle_t& handle, const leaf_values<T>& forest,
                   const int32_t* ids, int64_t rows, T* out);

template <typename T>
struct aggregation {
  const T* base_scores;
  int64_t outputs;
  T average_factor;
  T constant;
  nvforest::row_op row;
  nvforest::element_op element;
};

template <typename T>
void sum_leaves(const raft::handle_t& handle, const leaf_values<T>& forest,
                const aggregation<T>& how, const int32_t* ids, int64_t rows,
                T* out);

}  // namespace cumlrkt::ensemble
