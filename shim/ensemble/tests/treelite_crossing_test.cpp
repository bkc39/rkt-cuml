#include <gtest/gtest.h>
#include <treelite/c_api.h>
#include <treelite/tree.h>
#include <treelite/version.h>

#include <algorithm>
#include <cstddef>
#include <cuml/explainer/tree_shap.hpp>
#include <iterator>
#include <string>
#include <variant>
#include <vector>

#include "ensemble_fixture.hpp"

namespace cumlrkt::test {
namespace {

template <typename Problem>
class Crossing : public testing::Test {};

using problems = testing::Types<problem<float, int>, problem<double, int>,
                                problem<float, float>, problem<double, double>>;
TYPED_TEST_SUITE(Crossing, problems);

template <typename Problem>
std::vector<typename Problem::y_type> as_targets(
    const std::vector<typename Problem::x_type>& scores) {
  if constexpr (Problem::classification) {
    std::vector<int> labels;
    for (auto row = scores.begin(); row != scores.end();
         std::advance(row, n_groups)) {
      labels.push_back(static_cast<int>(
          std::max_element(row, std::next(row, n_groups)) - row));
    }
    return labels;
  } else {
    return scores;
  }
}

void reload(const std::string& bytes, forest& out) {
  ASSERT_EQ(
      TreeliteDeserializeModelFromBytes(bytes.data(), bytes.size(), out.out()),
      0)
      << TreeliteGetLastError();
}

void expect_our_version_and_shape(const treelite::Model& model) {
  const auto version = model.GetVersion();
  EXPECT_EQ(version.major_ver, TREELITE_VER_MAJOR);
  EXPECT_EQ(version.minor_ver, TREELITE_VER_MINOR);
  EXPECT_EQ(version.patch_ver, TREELITE_VER_PATCH);
  EXPECT_EQ(model.GetNumTree(), n_trees);
  EXPECT_EQ(model.num_feature, n_cols);
}

TYPED_TEST(Crossing, LibcumlsForestIsReadFreedAndReloadedByTheLinkedTreelite) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const auto p = steps<TypeParam>();
  forest fitted;
  fit(handle, p, fitted);

  expect_our_version_and_shape(fitted.model());

  const auto direct = predictions(handle, fitted, p.x);
  const std::string bytes = bytes_of(fitted);
  fitted.reset();

  forest reloaded;
  reload(bytes, reloaded);
  EXPECT_EQ(bytes_of(reloaded), bytes);
  const auto after = predictions(handle, reloaded, p.x);
  EXPECT_EQ(after, direct);
  EXPECT_EQ(as_targets<TypeParam>(after), p.y);
}

TYPED_TEST(Crossing, LibcumlExplainsAForestTheLinkedTreeliteReloaded) {
  CUMLRKT_REQUIRE_GPU();
  using x_type = typename TypeParam::x_type;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const auto p = steps<TypeParam>();
  forest fitted;
  fit(handle, p, fitted);
  forest reloaded;
  reload(bytes_of(fitted), reloaded);
  fitted.reset();

  const auto scores = predictions(handle, reloaded, p.x);
  constexpr std::size_t terms = n_cols + 1;
  auto x = on_device(handle, p.x);
  auto shap =
      on_device(handle, std::vector<x_type>(scores.size() * terms, x_type{0}));
  ML::Explainer::gpu_treeshap(ML::Explainer::extract_path_info(reloaded.get()),
                              x.data(), n_rows, n_cols, shap.data(),
                              shap.size());
  const auto contributions = on_host(handle, shap);
  constexpr double tolerance = 1e-5;
  for (std::size_t i = 0; i < scores.size(); ++i) {
    double total = 0;
    for (std::size_t j = 0; j < terms; ++j) {
      total += contributions[(i * terms) + j];
    }
    ASSERT_NEAR(total, scores[i], tolerance) << "output " << i;
  }
}

template <typename T>
class SingleLeaf : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(SingleLeaf, floats);

// nvForest rebuilds a forest that holds a tree without splits through
// treelite::ConcatenateModelObjects, a C++ entry of the linked Treelite.
TYPED_TEST(SingleLeaf, AForestOfSingleLeavesPredictsItsConstantTarget) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  auto p = steps<problem<TypeParam, TypeParam>>();
  constexpr TypeParam constant{2.5};
  p.y.assign(n_rows, constant);
  forest fitted;
  fit(handle, p, fitted);
  std::visit(
      [](const auto& trees) { EXPECT_EQ(trees.trees.at(0).num_nodes, 1); },
      fitted.model().variant_);
  forest reloaded;
  reload(bytes_of(fitted), reloaded);
  fitted.reset();
  EXPECT_EQ(predictions(handle, reloaded, p.x), p.y);
}

}  // namespace
}  // namespace cumlrkt::test
