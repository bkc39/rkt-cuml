#pragma once

#include <treelite/enum/operator.h>
#include <treelite/enum/task_type.h>
#include <treelite/enum/tree_node_type.h>
#include <treelite/enum/typeinfo.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cumlrkt::test {

template <typename T>
struct node_spec {
  treelite::TreeNodeType type = treelite::TreeNodeType::kLeafNode;
  int32_t left = -1;
  int32_t right = -1;
  int32_t feature = -1;
  treelite::Operator op = treelite::Operator::kNone;
  T value{};
  bool default_left = true;
  std::vector<T> leaf_vector;
  std::vector<uint32_t> categories;
};

template <typename T>
node_spec<T> leaf(T value) {
  node_spec<T> node;
  node.value = value;
  return node;
}

template <typename T>
node_spec<T> leaf(std::vector<T> values) {
  node_spec<T> node;
  node.leaf_vector = std::move(values);
  return node;
}

template <typename T>
node_spec<T> test_node(treelite::TreeNodeType type, int32_t feature,
                       int32_t left, int32_t right) {
  node_spec<T> node;
  node.type = type;
  node.left = left;
  node.right = right;
  node.feature = feature;
  return node;
}

template <typename T>
node_spec<T> split(int32_t feature, treelite::Operator op, T threshold,
                   int32_t left, int32_t right) {
  auto node = test_node<T>(treelite::TreeNodeType::kNumericalTestNode, feature,
                           left, right);
  node.op = op;
  node.value = threshold;
  return node;
}

template <typename T>
node_spec<T> category_split(int32_t feature, std::vector<uint32_t> categories,
                            int32_t left, int32_t right) {
  auto node = test_node<T>(treelite::TreeNodeType::kCategoricalTestNode,
                           feature, left, right);
  node.categories = std::move(categories);
  return node;
}

template <typename T>
struct forest_spec {
  treelite::TaskType task = treelite::TaskType::kRegressor;
  int32_t n_features = 1;
  int32_t n_targets = 1;
  std::vector<int32_t> num_class{1};
  std::vector<int32_t> leaf_shape{1, 1};
  // The outputs that the trees add to, in turn; -1 is every one.
  std::vector<int32_t> output_ids{0};
  std::string postprocessor = "identity";
  std::vector<double> base_scores{0};
  bool statistics = false;
  std::vector<std::vector<node_spec<T>>> trees;
};

struct written_forest {
  std::string bytes;
  std::vector<std::size_t> counts;
};

class forest_writer {
 public:
  template <typename V>
  void put(V value) {
    out_.bytes.append(reinterpret_cast<const char*>(&value), sizeof(V));
  }
  template <typename Array>
  void put_array(const Array& values) {
    out_.counts.push_back(out_.bytes.size());
    put(static_cast<uint64_t>(values.size()));
    out_.bytes.append(reinterpret_cast<const char*>(values.data()),
                      values.size() * sizeof(typename Array::value_type));
  }
  template <typename V, typename Nodes, typename Of>
  void put_each(const Nodes& nodes, Of&& of) {
    std::vector<V> values;
    for (const auto& node : nodes) {
      values.push_back(static_cast<V>(of(node)));
    }
    put_array(values);
  }
  template <typename V, typename Nodes, typename Of>
  void put_lists(const Nodes& nodes, Of&& of) {
    std::vector<V> all;
    std::vector<uint64_t> begins;
    std::vector<uint64_t> ends;
    for (const auto& node : nodes) {
      const std::vector<V>& list = of(node);
      begins.push_back(all.size());
      all.insert(all.end(), list.begin(), list.end());
      ends.push_back(all.size());
    }
    put_array(all);
    put_array(begins);
    put_array(ends);
  }
  template <typename V>
  void put_statistic(std::size_t nodes) {
    put_array(std::vector<V>(nodes, V{3}));
    put_array(std::vector<uint8_t>(nodes, 1));
  }
  [[nodiscard]] written_forest finish() && {
    return std::move(out_);
  }

 private:
  written_forest out_;
};

template <typename T>
void put_tree(forest_writer& w, const std::vector<node_spec<T>>& nodes,
              bool statistics) {
  using node = node_spec<T>;
  bool categorical = false;
  for (const node& n : nodes) {
    categorical =
        categorical || n.type == treelite::TreeNodeType::kCategoricalTestNode;
  }
  const auto is_leaf = [](const node& n) {
    return n.type == treelite::TreeNodeType::kLeafNode;
  };
  w.put(static_cast<int32_t>(nodes.size()));
  w.put(static_cast<uint8_t>(categorical));
  w.put_each<int8_t>(nodes, [](const node& n) { return n.type; });
  w.put_each<int32_t>(nodes, [](const node& n) { return n.left; });
  w.put_each<int32_t>(nodes, [](const node& n) { return n.right; });
  w.put_each<int32_t>(nodes, [](const node& n) { return n.feature; });
  w.put_each<uint8_t>(
      nodes, [](const node& n) { return n.left > 0 && n.default_left; });
  w.put_each<T>(nodes, [&](const node& n) { return is_leaf(n) ? n.value : 0; });
  w.put_each<T>(nodes, [&](const node& n) { return is_leaf(n) ? 0 : n.value; });
  w.put_each<int8_t>(nodes, [](const node& n) { return n.op; });
  w.put_each<uint8_t>(nodes, [](const node& /*n*/) { return 0; });
  w.put_lists<T>(nodes, [](const node& n) -> auto& { return n.leaf_vector; });
  w.put_lists<uint32_t>(nodes,
                        [](const node& n) -> auto& { return n.categories; });
  const std::size_t counted = statistics ? nodes.size() : 0;
  w.put_statistic<uint64_t>(counted);
  w.put_statistic<double>(counted);
  w.put_statistic<double>(counted);
  w.put(int32_t{0});
  w.put(int32_t{0});
}

template <typename T>
written_forest write_forest(const forest_spec<T>& spec) {
  constexpr treelite::TypeInfo type = std::is_same_v<T, float>
                                          ? treelite::TypeInfo::kFloat32
                                          : treelite::TypeInfo::kFloat64;
  const bool classifies = spec.task == treelite::TaskType::kBinaryClf ||
                          spec.task == treelite::TaskType::kMultiClf;
  std::vector<int32_t> ids;
  for (std::size_t t = 0; t < spec.trees.size(); ++t) {
    ids.push_back(spec.output_ids[t % spec.output_ids.size()]);
  }
  const std::vector<int32_t> zeros(spec.trees.size(), 0);
  forest_writer w;
  for (const int32_t part : {4, 8, 1}) {
    w.put(part);
  }
  w.put(type);
  w.put(type);
  w.put(static_cast<uint64_t>(spec.trees.size()));
  w.put(spec.n_features);
  w.put(spec.task);
  w.put(uint8_t{1});
  w.put(spec.n_targets);
  w.put_array(spec.num_class);
  w.put_array(spec.leaf_shape);
  w.put_array(classifies ? zeros : ids);
  w.put_array(classifies ? ids : zeros);
  w.put_array(spec.postprocessor);
  w.put(1.0F);
  w.put(1.0F);
  w.put_array(spec.base_scores);
  w.put_array(std::string("{}"));
  w.put(int32_t{0});
  for (const auto& tree : spec.trees) {
    put_tree(w, tree, spec.statistics);
  }
  return std::move(w).finish();
}

}  // namespace cumlrkt::test
