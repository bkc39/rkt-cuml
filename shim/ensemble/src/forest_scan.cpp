#include "forest_scan.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "cumlrkt/common.hpp"

namespace cumlrkt::ensemble {

namespace {

constexpr int32_t readable_major = 4;
constexpr int32_t newest_minor = 8;
constexpr int32_t most_version_part = 99;

class walker {
 public:
  walker(const char* name, std::span<const char> bytes)
      : name_(name), bytes_(bytes) {}

  [[nodiscard]] std::size_t remaining() const {
    return bytes_.size() - at_;
  }
  void enter_tree(uint64_t tree) {
    tree_ = tree;
  }

  [[noreturn]] void refuse(const std::string& why) const {
    throw logic_error(std::format("{}: {}", name_, why));
  }
  [[noreturn]] void refuse_here(const std::string& why) const {
    refuse(tree_ ? std::format("tree {}: {}", *tree_, why) : why);
  }

  template <typename T>
  T scalar() {
    return take<T>(1)[0];
  }
  template <typename T>
  elements<T> array() {
    return take<T>(scalar<uint64_t>());
  }
  std::string_view text() {
    const auto length = scalar<uint64_t>();
    const char* const from = bytes_.data() + at_;
    static_cast<void>(take<char>(length));
    return {from, static_cast<std::size_t>(length)};
  }
  bool flag(const char* what) {
    return checked(take<uint8_t>(1), what)[0] != 0;
  }
  elements<uint8_t> flags(const char* what) {
    return checked(array<uint8_t>(), what);
  }
  void expect_no_optional_fields() {
    if (scalar<int32_t>() != 0) {
      refuse_here("carries optional fields this library does not know");
    }
  }

 private:
  template <typename T>
  elements<T> take(uint64_t count) {
    if (count > remaining() / sizeof(T)) {
      const std::string where =
          tree_ ? std::format("tree {}", *tree_) : std::string("its header");
      refuse(std::format("ends at byte {}, inside {}; pass the whole model",
                         bytes_.size(), where));
    }
    const elements<T> taken(bytes_.data() + at_, count);
    at_ += static_cast<std::size_t>(count) * sizeof(T);
    return taken;
  }
  [[nodiscard]] elements<uint8_t> checked(elements<uint8_t> values,
                                          const char* what) const {
    for (uint64_t i = 0; i < values.size(); ++i) {
      if (values[i] > 1) {
        refuse_here(std::format("{} {} is neither true nor false", what, i));
      }
    }
    return values;
  }

  const char* name_;
  std::span<const char> bytes_;
  std::size_t at_ = 0;
  std::optional<uint64_t> tree_;
};

bool plausible(int32_t part) {
  return part >= 0 && part <= most_version_part;
}

void check_version(walker& in) {
  if (in.remaining() < 3 * sizeof(int32_t)) {
    in.refuse("not a Treelite model");
  }
  const auto major = in.scalar<int32_t>();
  const auto minor = in.scalar<int32_t>();
  const auto patch = in.scalar<int32_t>();
  if (major == 0 || !plausible(major) || !plausible(minor) ||
      !plausible(patch)) {
    in.refuse("not a Treelite model");
  }
  if (major != readable_major || minor > newest_minor) {
    in.refuse(std::format(
        "written by Treelite {}.{}.{}, expected {}.0 to {}.{}", major, minor,
        patch, readable_major, readable_major, newest_minor));
  }
}

model_view read_header(walker& in) {
  model_view model;
  model.threshold_type = in.scalar<uint8_t>();
  model.leaf_type = in.scalar<uint8_t>();
  model.n_trees = in.scalar<uint64_t>();
  model.n_features = in.scalar<int32_t>();
  model.task = in.scalar<uint8_t>();
  model.averages = in.flag("average_tree_output");
  model.n_targets = in.scalar<int32_t>();
  model.num_class = in.array<int32_t>();
  model.leaf_vector_shape = in.array<int32_t>();
  model.target_id = in.array<int32_t>();
  model.class_id = in.array<int32_t>();
  model.postprocessor = in.text();
  static_cast<void>(in.scalar<float>());
  static_cast<void>(in.scalar<float>());
  model.base_scores = in.array<double>();
  static_cast<void>(in.text());
  in.expect_no_optional_fields();
  return model;
}

template <typename T>
tree_view<T> read_tree(walker& in) {
  tree_view<T> tree;
  tree.n_nodes = in.scalar<int32_t>();
  static_cast<void>(in.flag("has_categorical_split"));
  tree.node_type = in.array<uint8_t>();
  tree.left = in.array<int32_t>();
  tree.right = in.array<int32_t>();
  tree.feature = in.array<int32_t>();
  tree.default_left = in.flags("default direction");
  tree.leaf_value = in.array<T>();
  tree.threshold = in.array<T>();
  tree.op = in.array<uint8_t>();
  tree.category_list_right_child = in.flags("category direction");
  tree.leaf_vector = in.array<T>();
  tree.leaf_vector_begin = in.array<uint64_t>();
  tree.leaf_vector_end = in.array<uint64_t>();
  tree.category_list = in.array<uint32_t>();
  tree.category_list_begin = in.array<uint64_t>();
  tree.category_list_end = in.array<uint64_t>();
  tree.data_count = in.array<uint64_t>();
  tree.data_count_present = in.flags("data count flag");
  tree.sum_hess = in.array<double>();
  tree.sum_hess_present = in.flags("hessian sum flag");
  tree.gain = in.array<double>();
  tree.gain_present = in.flags("gain flag");
  in.expect_no_optional_fields();
  in.expect_no_optional_fields();
  return tree;
}

template <typename T>
void scan_trees(walker& in, structure& checks) {
  for (uint64_t i = 0; std::cmp_less(i, checks.shape().n_trees); ++i) {
    in.enter_tree(i);
    checks.check_tree(read_tree<T>(in));
  }
}

}  // namespace

forest_shape scan_forest(const char* name, std::span<const char> bytes) {
  walker in(name, bytes);
  check_version(in);
  const model_view model = read_header(in);
  structure checks(name, model);
  if (checks.shape().dtype == RR_DTYPE_FLOAT32) {
    scan_trees<float>(in, checks);
  } else {
    scan_trees<double>(in, checks);
  }
  if (const std::size_t extra = in.remaining(); extra != 0) {
    in.refuse(std::format("{} the last tree",
                          extra == 1 ? std::string("1 byte follows")
                                     : std::format("{} bytes follow", extra)));
  }
  return checks.shape();
}

}  // namespace cumlrkt::ensemble
