#include <gtest/gtest.h>
#include <treelite/gtil.h>
#include <treelite/tree.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <nvforest/treelite_importer.hpp>
#include <optional>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_reader.hpp"
#include "forest_writer.hpp"

namespace cumlrkt::test {
namespace {

using treelite::Operator;

template <typename T>
constexpr T inf = std::numeric_limits<T>::infinity();
template <typename T>
constexpr T nan = std::numeric_limits<T>::quiet_NaN();

// Both answers come from the bytes as written: the scanner does not run.
template <typename T>
class both {
 public:
  explicit both(const forest_spec<T>& spec)
      : model_(ensemble::read_scanned_forest(write_forest(spec).bytes)) {}

  [[nodiscard]] std::vector<T> by_treelite(const std::vector<T>& x) const {
    std::vector<T> out(x.size());
    treelite::gtil::Configuration config;
    config.nthread = 1;
    treelite::gtil::Predict(*model_, x.data(), x.size(), out.data(), config);
    return out;
  }
  [[nodiscard]] std::vector<T> by_nvforest(const raft::handle_t& handle,
                                           const std::vector<T>& x) const {
    const cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    auto imported = nvforest::import_from_treelite_model(
        *model_, nvforest::preferred_tree_layout, 0, std::nullopt,
        nvforest::device_type::gpu, 0, stream);
    auto in = on_device(handle, x);
    auto out = on_device(handle, std::vector<T>(x.size(), T{0}));
    imported.predict(stream, out.data(), in.data(), x.size(),
                     nvforest::device_type::gpu, nvforest::device_type::gpu);
    return on_host(handle, out);
  }

 private:
  std::unique_ptr<treelite::Model> model_;
};

template <typename T>
class Agreement : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(Agreement, floats);

template <typename T>
forest_spec<T> stump(node_spec<T> root, bool default_left) {
  root.default_left = default_left;
  forest_spec<T> spec;
  spec.trees = {{root, leaf(T{1}), leaf(T{2})}};
  return spec;
}

template <typename T>
forest_spec<T> category_stump(std::vector<uint32_t> categories,
                              bool default_left) {
  return stump(category_split<T>(0, std::move(categories), 1, 2), default_left);
}

TYPED_TEST(Agreement, AnEmptyCategoryListIsReadRightBesideOneThatIsNot) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr uint32_t in_a_second_word = 100;
  const std::vector<T> x{T{0},  T{1},  T{3}, static_cast<T>(in_a_second_word),
                         T{-2}, nan<T>};
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  for (const uint32_t listed : {uint32_t{0}, uint32_t{3}, in_a_second_word}) {
    for (const bool default_left : {true, false}) {
      forest_spec<T> spec = category_stump<T>({}, default_left);
      spec.trees.push_back(category_stump<T>({listed}, default_left).trees[0]);
      const both<T> f(spec);
      EXPECT_EQ(f.by_nvforest(handle, x), f.by_treelite(x))
          << listed << " " << default_left;
    }
  }
}

// The scanner refuses such a forest; when this fails, it can take it.
TYPED_TEST(Agreement, AForestThatListsNoCategoryIsReadAsNumerical) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const std::vector<T> x{T{-2}};
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const both<T> f(category_stump<T>({}, false));
  EXPECT_EQ(f.by_treelite(x), std::vector<T>{2});
  EXPECT_EQ(f.by_nvforest(handle, x), std::vector<T>{1});
}

// The scanner refuses these thresholds; when this fails, nvForest reads them
// correctly and the scanner can take them.
TYPED_TEST(Agreement, PositiveInfinityPassesAnInclusiveInfiniteSplit) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const std::vector<T> x{inf<T>};
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  for (const Operator op :
       {Operator::kLT, Operator::kLE, Operator::kGT, Operator::kGE}) {
    const both<T> f(stump(split(0, op, inf<T>, 1, 2), true));
    const bool inclusive = op == Operator::kLE || op == Operator::kGT;
    EXPECT_EQ(f.by_nvforest(handle, x) == f.by_treelite(x), !inclusive)
        << static_cast<int>(op);
  }
}

}  // namespace
}  // namespace cumlrkt::test
