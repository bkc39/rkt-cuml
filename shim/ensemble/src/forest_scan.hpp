#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "raftrkt/array.h"

namespace cumlrkt::ensemble {

// Bytes from a file have no alignment, so elements are copied out.
template <typename T>
class elements {
 public:
  elements() = default;
  elements(const void* data, uint64_t count) : data_(data), count_(count) {}

  [[nodiscard]] uint64_t size() const {
    return count_;
  }
  T operator[](uint64_t i) const {
    T value;
    std::memcpy(&value, static_cast<const std::byte*>(data_) + (i * sizeof(T)),
                sizeof(T));
    return value;
  }

 private:
  const void* data_ = nullptr;
  uint64_t count_ = 0;
};

struct model_view {
  int threshold_type = 0;
  int leaf_type = 0;
  uint64_t n_trees = 0;
  int32_t n_features = 0;
  int task = 0;
  bool averages = false;
  int32_t n_targets = 0;
  elements<int32_t> num_class;
  elements<int32_t> leaf_vector_shape;
  elements<int32_t> target_id;
  elements<int32_t> class_id;
  std::string_view postprocessor;
  elements<double> base_scores;
};

template <typename T>
struct tree_view {
  int32_t n_nodes = 0;
  elements<uint8_t> node_type;
  elements<int32_t> left;
  elements<int32_t> right;
  elements<int32_t> feature;
  elements<uint8_t> default_left;
  elements<T> leaf_value;
  elements<T> threshold;
  elements<uint8_t> op;
  elements<uint8_t> category_list_right_child;
  elements<T> leaf_vector;
  elements<uint64_t> leaf_vector_begin;
  elements<uint64_t> leaf_vector_end;
  elements<uint32_t> category_list;
  elements<uint64_t> category_list_begin;
  elements<uint64_t> category_list_end;
  elements<uint64_t> data_count;
  elements<uint8_t> data_count_present;
  elements<double> sum_hess;
  elements<uint8_t> sum_hess_present;
  elements<double> gain;
  elements<uint8_t> gain_present;
};

struct forest_shape {
  int32_t dtype;
  int32_t task;
  int64_t n_trees;
  int64_t n_features;
  int64_t n_outputs;
  int64_t leaf_size;

  [[nodiscard]] int64_t per_tree_outputs() const {
    return n_trees * leaf_size;
  }
  [[nodiscard]] int64_t value_bytes() const {
    return dtype == RR_DTYPE_FLOAT32 ? int64_t{sizeof(float)}
                                     : int64_t{sizeof(double)};
  }
};

// Treelite and nvForest trust every index in a model. The constructor checks
// the header; then each tree goes through check_tree, in order.
class structure {
 public:
  structure(const char* name, const model_view& model);

  [[nodiscard]] const forest_shape& shape() const {
    return shape_;
  }
  template <typename T>
  void check_tree(const tree_view<T>& tree);

 private:
  struct place {
    uint64_t tree;
    int32_t node;
  };

  [[noreturn]] void refuse(const std::string& why) const;
  [[noreturn]] void refuse_tree(const std::string& why) const;
  [[noreturn]] void refuse_node(int32_t node, const std::string& why) const;

  void check_outputs(const model_view& model);
  void check_tree_ids(const model_view& model) const;
  template <typename T>
  void check_arrays(const tree_view<T>& tree) const;
  template <typename T>
  void check_ranges(const tree_view<T>& tree) const;
  template <typename T>
  void check_leaf(const tree_view<T>& tree, int32_t node);
  template <typename T>
  void check_split(const tree_view<T>& tree, int32_t node);
  template <typename T>
  void check_numerical(const tree_view<T>& tree, int32_t node) const;
  template <typename T>
  void check_categorical(const tree_view<T>& tree, int32_t node);
  void check_categories() const;
  void reach(int32_t node, const char* side, int32_t child);

  const char* name_;
  forest_shape shape_{};
  uint64_t tree_ = 0;
  uint64_t n_nodes_ = 0;
  uint64_t category_words_ = 0;
  std::optional<place> empty_split_;
  bool lists_a_category_ = false;
  uint64_t vector_leaves_ = 0;
  uint64_t leaves_ = 0;
  int32_t tree_nodes_ = 0;
  std::vector<bool> reached_;
  std::vector<int32_t> pending_;
};

extern template void structure::check_tree(const tree_view<float>&);
extern template void structure::check_tree(const tree_view<double>&);

// Accepts only bytes that Treelite's reader and nvForest's importer can take:
// neither checks a size or an index.
forest_shape scan_forest(const char* name, std::span<const char> bytes);

}  // namespace cumlrkt::ensemble
