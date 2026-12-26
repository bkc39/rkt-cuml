#include <treelite/enum/operator.h>
#include <treelite/enum/task_type.h>
#include <treelite/enum/tree_node_type.h>
#include <treelite/enum/typeinfo.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>

#include "cumlrkt/common.hpp"
#include "forest_scan.hpp"

namespace cumlrkt::ensemble {

namespace {

constexpr int32_t no_node = -1;
constexpr int32_t every_output = -1;
constexpr int32_t most_features = int32_t{1} << 29;
constexpr uint32_t most_category = std::numeric_limits<int32_t>::max() - 1;
constexpr uint32_t category_word_bits = 32;
constexpr uint64_t most_category_words = uint64_t{1} << 28;
constexpr uint64_t most_nodes = std::numeric_limits<uint32_t>::max();

// max_index is left out: nvForest then writes one output per row and leaves
// the others uninitialised.
constexpr std::array<std::string_view, 10> postprocessors{
    "identity",
    "identity_multiclass",
    "signed_square",
    "hinge",
    "sigmoid",
    "exponential",
    "exponential_standard_ratio",
    "logarithm_one_plus_exp",
    "softmax",
    "multiclass_ova"};

constexpr int code(treelite::TaskType task) {
  return static_cast<int>(task);
}
constexpr int code(treelite::TypeInfo type) {
  return static_cast<int>(type);
}
constexpr int code(treelite::TreeNodeType type) {
  return static_cast<int>(type);
}
constexpr int code(treelite::Operator op) {
  return static_cast<int>(op);
}

bool classifies(int task) {
  return task == code(treelite::TaskType::kBinaryClf) ||
         task == code(treelite::TaskType::kMultiClf);
}

bool takes_vector_leaves(int task) {
  return task == code(treelite::TaskType::kRegressor) ||
         task == code(treelite::TaskType::kMultiClf);
}

std::string counted(uint64_t n, std::string_view one) {
  return std::format("{} {}{}", n, one, n == 1 ? "" : "s");
}

}  // namespace

void structure::refuse(const std::string& why) const {
  throw logic_error(std::format("{}: {}", name_, why));
}

void structure::refuse_tree(const std::string& why) const {
  refuse(std::format("tree {}: {}", tree_, why));
}

void structure::refuse_node(int32_t node, const std::string& why) const {
  refuse(std::format("tree {}, node {}: {}", tree_, node, why));
}

structure::structure(const char* name, const model_view& model) : name_(name) {
  if (model.threshold_type != model.leaf_type ||
      (model.threshold_type != code(treelite::TypeInfo::kFloat32) &&
       model.threshold_type != code(treelite::TypeInfo::kFloat64))) {
    refuse("expected thresholds and leaves both float32 or both float64");
  }
  if (model.n_trees < 1) {
    refuse("expected at least 1 tree, got 0");
  }
  if (model.n_features < 1 || model.n_features > most_features) {
    refuse(std::format("expected 1 to {} features, got {}", most_features,
                       model.n_features));
  }
  if (model.task < code(treelite::TaskType::kBinaryClf) ||
      model.task > code(treelite::TaskType::kIsolationForest)) {
    refuse(std::format("unknown task type {}", model.task));
  }
  if (std::ranges::find(postprocessors, model.postprocessor) ==
      postprocessors.end()) {
    refuse("its postprocessor is not one this library can apply");
  }
  shape_.dtype = model.threshold_type == code(treelite::TypeInfo::kFloat32)
                     ? RR_DTYPE_FLOAT32
                     : RR_DTYPE_FLOAT64;
  shape_.task = model.task;
  shape_.n_trees = static_cast<int64_t>(model.n_trees);
  shape_.n_features = model.n_features;
  check_outputs(model);
  check_tree_ids(model);
}

void structure::check_outputs(const model_view& model) {
  if (model.n_targets < 1 ||
      model.num_class.size() != static_cast<uint64_t>(model.n_targets)) {
    refuse(std::format("{} targets have {} class counts", model.n_targets,
                       model.num_class.size()));
  }
  for (uint64_t i = 0; i < model.num_class.size(); ++i) {
    if (model.num_class[i] < 1) {
      refuse(
          std::format("target {} has {} classes, expected "
                      "at least 1",
                      i, model.num_class[i]));
    }
  }
  if (classifies(model.task) && model.n_targets != 1) {
    refuse(
        std::format("a classifier of {} targets; expected a single "
                    "target",
                    model.n_targets));
  }
  if (model.task == code(treelite::TaskType::kBinaryClf) &&
      model.num_class[0] != 1) {
    refuse(
        std::format("a binary classifier of {} classes; expected 1, or the "
                    "multi-class task",
                    model.num_class[0]));
  }
  shape_.n_outputs =
      classifies(model.task) ? model.num_class[0] : model.n_targets;

  if (model.leaf_vector_shape.size() != 2) {
    refuse("expected a leaf shape of 2 sizes");
  }
  const int64_t rows = model.leaf_vector_shape[0];
  const int64_t cols = model.leaf_vector_shape[1];
  const bool regresses = model.task == code(treelite::TaskType::kRegressor);
  const bool scalar = rows == 1 && cols == 1;
  const bool vector = takes_vector_leaves(model.task) &&
                      rows == (regresses ? shape_.n_outputs : 1) &&
                      cols == (regresses ? 1 : shape_.n_outputs);
  if (!scalar && !vector) {
    refuse(std::format(
        "leaves of shape {}x{} do not fit a forest of {}", rows, cols,
        counted(static_cast<uint64_t>(shape_.n_outputs), "output")));
  }
  shape_.leaf_size = rows * cols;

  if (model.base_scores.size() < static_cast<uint64_t>(shape_.n_outputs)) {
    refuse(std::format(
        "{} for {}", counted(model.base_scores.size(), "base score"),
        counted(static_cast<uint64_t>(shape_.n_outputs), "output")));
  }
}

// nvForest adds tree i to output i mod n_outputs whatever the ids say.
void structure::check_tree_ids(const model_view& model) const {
  if (model.target_id.size() != model.n_trees ||
      model.class_id.size() != model.n_trees) {
    refuse(std::format("{} target ids and {} class ids for {}",
                       model.target_id.size(), model.class_id.size(),
                       counted(model.n_trees, "tree")));
  }
  const auto n_outputs = static_cast<uint64_t>(shape_.n_outputs);
  const bool scalar = shape_.leaf_size == 1;
  const bool by_class = classifies(shape_.task);
  const bool every_allowed =
      n_outputs == 1 && shape_.task != code(treelite::TaskType::kMultiClf);
  const elements<int32_t>& outputs =
      by_class ? model.class_id : model.target_id;
  const elements<int32_t>& others = by_class ? model.target_id : model.class_id;
  for (uint64_t i = 0; i < model.n_trees; ++i) {
    const int32_t expected =
        scalar ? static_cast<int32_t>(i % n_outputs) : every_output;
    const int32_t got = outputs[i];
    if (got != expected && (!every_allowed || got != every_output)) {
      refuse(std::format("tree {} belongs to output {}, expected {}", i, got,
                         expected));
    }
    if (others[i] != 0 && others[i] != every_output) {
      refuse(std::format("tree {} belongs to {} {}, expected 0", i,
                         by_class ? "target" : "class", others[i]));
    }
  }
  if (scalar && model.averages && model.n_trees % n_outputs != 0) {
    refuse(std::format("{} cannot average evenly over {}",
                       counted(model.n_trees, "tree"),
                       counted(n_outputs, "output")));
  }
}

template <typename T>
void structure::check_arrays(const tree_view<T>& tree) const {
  const auto n = static_cast<uint64_t>(tree.n_nodes);
  const auto whole = [&](const char* what, const auto& array) {
    if (array.size() != n) {
      refuse_tree(std::format("{} of {} for {}", counted(array.size(), "value"),
                              what, counted(n, "node")));
    }
  };
  const auto statistic = [&](const char* what, const auto& values,
                             const auto& present) {
    if (values.size() != 0 || present.size() != 0) {
      whole(what, values);
      whole(what, present);
    }
  };
  whole("node type", tree.node_type);
  whole("left child", tree.left);
  whole("right child", tree.right);
  whole("feature", tree.feature);
  whole("default direction", tree.default_left);
  whole("leaf value", tree.leaf_value);
  whole("threshold", tree.threshold);
  whole("operator", tree.op);
  whole("category direction", tree.category_list_right_child);
  whole("leaf vector start", tree.leaf_vector_begin);
  whole("leaf vector end", tree.leaf_vector_end);
  whole("category list start", tree.category_list_begin);
  whole("category list end", tree.category_list_end);
  statistic("data count", tree.data_count, tree.data_count_present);
  statistic("hessian sum", tree.sum_hess, tree.sum_hess_present);
  statistic("gain", tree.gain, tree.gain_present);
}

// Lists that overlap would let a small file ask for quadratic work.
template <typename T>
void structure::check_ranges(const tree_view<T>& tree) const {
  const auto disjoint = [&](const char* what, uint64_t size,
                            const elements<uint64_t>& begin,
                            const elements<uint64_t>& end) {
    uint64_t left = size;
    for (int32_t node = 0; node < tree.n_nodes; ++node) {
      const uint64_t from = begin[static_cast<uint64_t>(node)];
      const uint64_t to = end[static_cast<uint64_t>(node)];
      if (from > to || to > size) {
        refuse_node(node, std::format("its {} is {} to {} of {}", what, from,
                                      to, size));
      }
      if (to - from > left) {
        refuse_node(node, std::format("its {} overlaps another node's", what));
      }
      left -= to - from;
    }
  };
  disjoint("leaf vector", tree.leaf_vector.size(), tree.leaf_vector_begin,
           tree.leaf_vector_end);
  disjoint("category list", tree.category_list.size(), tree.category_list_begin,
           tree.category_list_end);
}

void structure::reach(int32_t node, const char* side, int32_t child) {
  if (child < 0 || child >= tree_nodes_) {
    refuse_node(node, std::format("{} child {} is not a node of this tree",
                                  side, child));
  }
  if (reached_[static_cast<std::size_t>(child)]) {
    refuse_node(node,
                std::format("{} child {} already has a parent", side, child));
  }
  reached_[static_cast<std::size_t>(child)] = true;
  pending_.push_back(child);
}

template <typename T>
void structure::check_leaf(const tree_view<T>& tree, int32_t node) {
  const auto i = static_cast<uint64_t>(node);
  if (tree.left[i] != no_node || tree.right[i] != no_node) {
    refuse_node(node, "a leaf has children");
  }
  const uint64_t length = tree.leaf_vector_end[i] - tree.leaf_vector_begin[i];
  const auto expected = static_cast<uint64_t>(shape_.leaf_size);
  const bool scalar_allowed = expected == 1;
  const bool vector_allowed = expected == 1 ? shape_.n_outputs == 1 : true;
  if (!(length == 0 ? scalar_allowed : vector_allowed && length == expected)) {
    refuse_node(
        node,
        std::format("its leaf has {}, expected {}",
                    counted(std::max<uint64_t>(length, 1), "value"), expected));
  }
  ++leaves_;
  vector_leaves_ += length == 0 ? 0 : 1;
  if (vector_leaves_ != 0 && vector_leaves_ != leaves_) {
    refuse_node(node, "a forest cannot mix scalar and vector leaves");
  }
}

template <typename T>
void structure::check_numerical(const tree_view<T>& tree, int32_t node) const {
  const auto i = static_cast<uint64_t>(node);
  const int op = tree.op[i];
  if (op < code(treelite::Operator::kLT) ||
      op > code(treelite::Operator::kGE)) {
    refuse_node(node, "expected the operator <, <=, > or >=");
  }
  const T threshold = tree.threshold[i];
  if (std::isnan(threshold)) {
    refuse_node(node, "its threshold is NaN");
  }
  // nvForest reads x <= t as x < nextafter(t, inf), which is x < t at +inf.
  const bool includes = op == code(treelite::Operator::kLE) ||
                        op == code(treelite::Operator::kGT);
  if (includes && threshold == std::numeric_limits<T>::infinity()) {
    refuse_node(node,
                "its threshold is +inf with <= or >; use the largest finite "
                "threshold");
  }
}

template <typename T>
void structure::check_categorical(const tree_view<T>& tree, int32_t node) {
  const auto i = static_cast<uint64_t>(node);
  const uint64_t end = tree.category_list_end[i];
  uint32_t largest = 0;
  if (tree.category_list_begin[i] != end) {
    lists_a_category_ = true;
  } else if (!empty_split_) {
    empty_split_ = {.tree = tree_, .node = node};
  }
  for (uint64_t k = tree.category_list_begin[i]; k < end; ++k) {
    largest = std::max(largest, tree.category_list[k]);
  }
  if (largest > most_category) {
    refuse_node(node, std::format("category {} is more than {}", largest,
                                  most_category));
  }
  category_words_ += (largest / category_word_bits) + 1;
  if (category_words_ > most_category_words) {
    refuse_node(node,
                "the forest's categories need more than 1 GiB; number them "
                "from 0");
  }
}

// nvForest takes a forest whose splits list no category for a numerical one.
void structure::check_categories() const {
  if (empty_split_ && !lists_a_category_) {
    refuse(
        std::format("tree {}, node {}: its category list is empty, and no "
                    "other split lists a category",
                    empty_split_->tree, empty_split_->node));
  }
}

template <typename T>
void structure::check_split(const tree_view<T>& tree, int32_t node) {
  const auto i = static_cast<uint64_t>(node);
  const int32_t feature = tree.feature[i];
  if (feature < 0 || feature >= shape_.n_features) {
    refuse_node(node, std::format("feature {} is not one of {}", feature,
                                  shape_.n_features));
  }
  if (tree.leaf_vector_begin[i] != tree.leaf_vector_end[i]) {
    refuse_node(node, "a split has a leaf vector");
  }
  if (tree.node_type[i] == code(treelite::TreeNodeType::kNumericalTestNode)) {
    check_numerical(tree, node);
  } else {
    check_categorical(tree, node);
  }
  reach(node, "right", tree.right[i]);
  reach(node, "left", tree.left[i]);
}

template <typename T>
void structure::check_tree(const tree_view<T>& tree) {
  if (tree.n_nodes < 1) {
    refuse_tree(std::format("expected at least 1 node, got {}", tree.n_nodes));
  }
  check_arrays(tree);
  check_ranges(tree);
  tree_nodes_ = tree.n_nodes;
  n_nodes_ += static_cast<uint64_t>(tree.n_nodes);
  if (n_nodes_ > most_nodes) {
    refuse_tree(std::format("the forest has more than {} nodes", most_nodes));
  }

  reached_.assign(static_cast<std::size_t>(tree.n_nodes), false);
  reached_[0] = true;
  pending_.assign(1, 0);
  int32_t visited = 0;
  while (!pending_.empty()) {
    const int32_t node = pending_.back();
    pending_.pop_back();
    ++visited;
    const int type = tree.node_type[static_cast<uint64_t>(node)];
    if (type == code(treelite::TreeNodeType::kLeafNode)) {
      check_leaf(tree, node);
    } else if (type == code(treelite::TreeNodeType::kNumericalTestNode) ||
               type == code(treelite::TreeNodeType::kCategoricalTestNode)) {
      check_split(tree, node);
    } else {
      refuse_node(node, std::format("unknown node type {}", type));
    }
  }
  if (visited != tree.n_nodes) {
    const auto lost = std::ranges::find(reached_, false) - reached_.begin();
    refuse_node(static_cast<int32_t>(lost), "no path from the root reaches it");
  }
  ++tree_;
  if (tree_ == static_cast<uint64_t>(shape_.n_trees)) {
    check_categories();
  }
}

template void structure::check_tree(const tree_view<float>&);
template void structure::check_tree(const tree_view<double>&);

}  // namespace cumlrkt::ensemble
