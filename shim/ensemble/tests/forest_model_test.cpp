#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <treelite/tree.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <nvforest/treelite_importer.hpp>
#include <optional>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_reader.hpp"
#include "forest_writer.hpp"

namespace cumlrkt::test {
namespace {

using treelite::Operator;

struct loaded {
  explicit loaded(const resources& res) : handle(res.handle) {
    r.handle = res.handle;
    r.device = 0;
    r.state = RR_DEPOSIT_OPEN;
  }
  ~loaded() {
    if (r.state == RR_DEPOSIT_FILLED) {
      r.release(r.owner);
    }
  }
  loaded(const loaded&) = delete;
  loaded& operator=(const loaded&) = delete;
  loaded(loaded&&) = delete;
  loaded& operator=(loaded&&) = delete;

  std::string load(const std::string& bytes) {
    const host_bytes held(bytes);
    return recorded(cuml_ensemble_forest_load(
        handle, held.ticket(), &r, &dtype, &task, &n_trees, &n_features,
        &n_outputs, &leaf_size, &opaque_bytes));
  }
  std::string dump(std::string& into) {
    const host_bytes held(0);
    std::string result =
        recorded(cuml_ensemble_forest_dump(handle, r.regions, held.ticket()));
    into = held.read();
    return result;
  }
  [[nodiscard]] std::vector<int64_t> shape() const {
    return {dtype, n_trees, n_features, n_outputs, leaf_size};
  }
  std::string release() {
    return recorded(cuml_ensemble_model_release(handle, r.regions));
  }
  // Freeing the bytes clears the call's error.
  std::string recorded(int status) {
    error_kind = cuml_ensemble_last_error_kind();
    return outcome(status);
  }

  void* handle;
  int error_kind = 0;
  rr_deposit r{};
  int32_t dtype = 0;
  int32_t task = 0;
  int64_t n_trees = 0;
  int64_t n_features = 0;
  int64_t n_outputs = 0;
  int64_t leaf_size = 0;
  int64_t opaque_bytes = 0;
};

std::string wide_forest(int trees) {
  constexpr int32_t depth = 2000;
  std::vector<node_spec<float>> chain;
  for (int32_t i = 0; i < depth; ++i) {
    chain.push_back(split(0, Operator::kLE, static_cast<float>(i), (2 * i) + 1,
                          (2 * i) + 2));
    chain.push_back(leaf(static_cast<float>(i)));
  }
  chain.push_back(leaf(0.0F));
  forest_spec<float> spec;
  spec.trees.assign(static_cast<std::size_t>(trees), chain);
  return write_forest(spec).bytes;
}

uint64_t default_pool_reserved() {
  cudaMemPool_t pool = nullptr;
  uint64_t reserved = 0;
  EXPECT_EQ(cudaDeviceGetDefaultMemPool(&pool, 0), cudaSuccess);
  EXPECT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                                    &reserved),
            cudaSuccess);
  return reserved;
}

TEST(ForestModel, ALoadedForestReportsItsShapeAndGivesItsBytesBack) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  loaded model(res);
  const std::string bytes = wide_forest(3);
  ASSERT_EQ(model.load(bytes), "accepted");
  EXPECT_EQ(model.shape(),
            (std::vector<int64_t>{RR_DTYPE_FLOAT32, 3, 1, 1, 1}));
  EXPECT_GT(model.opaque_bytes, static_cast<int64_t>(bytes.size()));
  std::string again;
  EXPECT_EQ(model.dump(again), "accepted");
  EXPECT_EQ(again, bytes);
}

TEST(ForestModel, ReleaseReturnsCudasDefaultPool) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int trees = 16;
  const resources res;
  loaded model(res);
  const uint64_t before = default_pool_reserved();
  ASSERT_EQ(model.load(wide_forest(trees)), "accepted");
  EXPECT_GT(default_pool_reserved(), before);
  EXPECT_EQ(model.release(), "accepted");
  EXPECT_LE(default_pool_reserved(), before);
}

TEST(ForestModel, AReleasedModelIsRefusedAndCanBeReleasedAgain) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  loaded model(res);
  ASSERT_EQ(model.load(wide_forest(1)), "accepted");
  EXPECT_EQ(model.release(), "accepted");
  EXPECT_EQ(model.release(), "accepted");
  std::string into;
  EXPECT_EQ(model.dump(into),
            "model: expected a live model, got a released one");
}

TEST(ForestModel, ARefusedLoadPublishesNothingAndAllocatesNothing) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  loaded model(res);
  const uint64_t before = default_pool_reserved();
  EXPECT_EQ(model.load(wide_forest(1).substr(0, 1000)),
            "bytes: ends at byte 1000, inside tree 0; pass the whole model");
  EXPECT_EQ(model.error_kind, RR_ERROR_LOGIC);
  EXPECT_EQ(model.r.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(default_pool_reserved(), before);
}

// The scanner refuses these thresholds; when this fails, nvForest reads them
// correctly and the scanner can take them.
TEST(ForestModel, NvforestSendsPositiveInfinityPastAnInclusiveInfiniteSplit) {
  CUMLRKT_REQUIRE_GPU();
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float smaller = 1;
  constexpr float greater = 2;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const auto at_infinity = [&](Operator op) {
    forest_spec<float> spec;
    spec.trees = {{split(0, op, inf, 1, 2), leaf(smaller), leaf(greater)}};
    const std::string bytes = write_forest(spec).bytes;
    const auto model = ensemble::read_scanned_forest(bytes);
    const cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    auto imported = nvforest::import_from_treelite_model(
        *model, nvforest::preferred_tree_layout, 0, std::nullopt,
        nvforest::device_type::gpu, 0, stream);
    auto x = on_device(handle, std::vector<float>{inf});
    auto out = on_device(handle, std::vector<float>{0});
    imported.predict(stream, out.data(), x.data(), 1,
                     nvforest::device_type::gpu, nvforest::device_type::gpu);
    return on_host(handle, out)[0];
  };
  EXPECT_EQ(at_infinity(Operator::kLT), greater);
  EXPECT_EQ(at_infinity(Operator::kGE), smaller);
  EXPECT_EQ(at_infinity(Operator::kLE), greater);
  EXPECT_EQ(at_infinity(Operator::kGT), smaller);
}

}  // namespace
}  // namespace cumlrkt::test
