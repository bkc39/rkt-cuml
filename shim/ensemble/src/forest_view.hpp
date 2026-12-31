#pragma once

#include <treelite/tree.h>

#include <cstdint>
#include <variant>

#include "forest_scan.hpp"

namespace cumlrkt::ensemble {

template <typename T>
elements<T> view_of(const treelite::ContiguousArray<T>& array) {
  return {array.Data(), array.Size()};
}

inline model_view view_of(const treelite::Model& model) {
  return {.threshold_type = static_cast<int>(model.GetThresholdType()),
          .leaf_type = static_cast<int>(model.GetLeafOutputType()),
          .n_trees = model.GetNumTree(),
          .n_features = model.num_feature,
          .task = static_cast<int>(model.task_type),
          .averages = model.average_tree_output,
          .n_targets = model.num_target,
          .num_class = view_of(model.num_class),
          .leaf_vector_shape = view_of(model.leaf_vector_shape),
          .target_id = view_of(model.target_id),
          .class_id = view_of(model.class_id),
          .postprocessor = model.postprocessor,
          .base_scores = view_of(model.base_scores)};
}

template <typename T>
tree_view<T> view_of_tree(treelite::Model& model, uint64_t tree) {
  const auto field = [&]<typename E>(elements<E>& into, const char* name) {
    const treelite::PyBufferFrame frame = model.GetTreeField(tree, name);
    into = elements<E>(frame.buf, frame.nitem);
  };
  elements<int32_t> n_nodes;
  field(n_nodes, "num_nodes");
  tree_view<T> view;
  view.n_nodes = n_nodes[0];
  field(view.node_type, "node_type");
  field(view.left, "cleft");
  field(view.right, "cright");
  field(view.feature, "split_index");
  field(view.default_left, "default_left");
  field(view.leaf_value, "leaf_value");
  field(view.threshold, "threshold");
  field(view.op, "cmp");
  field(view.category_list_right_child, "category_list_right_child");
  field(view.leaf_vector, "leaf_vector");
  field(view.leaf_vector_begin, "leaf_vector_begin");
  field(view.leaf_vector_end, "leaf_vector_end");
  field(view.category_list, "category_list");
  field(view.category_list_begin, "category_list_begin");
  field(view.category_list_end, "category_list_end");
  field(view.data_count, "data_count");
  field(view.data_count_present, "data_count_present");
  field(view.sum_hess, "sum_hess");
  field(view.sum_hess_present, "sum_hess_present");
  field(view.gain, "gain");
  field(view.gain_present, "gain_present");
  return view;
}

// For a model that Treelite parsed itself; Treelite's accessors are not const.
inline forest_shape check_forest(const char* name, treelite::Model& model) {
  structure checks(name, view_of(model));
  const uint64_t n_trees = model.GetNumTree();
  for (uint64_t tree = 0; tree < n_trees; ++tree) {
    if (checks.shape().dtype == RR_DTYPE_FLOAT32) {
      checks.check_tree(view_of_tree<float>(model, tree));
    } else {
      checks.check_tree(view_of_tree<double>(model, tree));
    }
  }
  return checks.shape();
}

}  // namespace cumlrkt::ensemble
