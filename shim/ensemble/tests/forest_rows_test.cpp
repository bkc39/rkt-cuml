#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "forest_reader.hpp"
#include "forest_writer.hpp"

namespace cumlrkt::test {
namespace {

using ensemble::predictor;
using treelite::Operator;

constexpr float left = 10;
constexpr float right = 20;
constexpr float past_the_split = 2;

template <typename Fn>
Fn driver(const char* name) {
  void* found = nullptr;
  EXPECT_EQ(cudaGetDriverEntryPointByVersion(name, &found, CUDA_VERSION,
                                             cudaEnableDefault, nullptr),
            cudaSuccess)
      << name;
  return reinterpret_cast<Fn>(found);
}

#define CUMLRKT_DRIVER(f) driver<decltype(&(f))>(#f)

// A matrix of more elements than uint32 counts, whose rows are one piece of
// memory except the last: 16 GiB of addresses on 8 MiB.
class tall_matrix {
 public:
  static constexpr std::size_t columns = std::size_t{1} << 20;
  static constexpr std::size_t rows = (std::size_t{1} << 12) + 1;

  tall_matrix() {
    CUmemAllocationProp kind{};
    kind.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    kind.location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0};
    CUmemAccessDesc access{};
    access.location = kind.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    EXPECT_EQ(CUMLRKT_DRIVER(cuMemAddressReserve)(&base_, bytes, 0, 0, 0),
              CUDA_SUCCESS);
    for (CUmemGenericAllocationHandle& block : blocks_) {
      EXPECT_EQ(CUMLRKT_DRIVER(cuMemCreate)(&block, row_bytes, &kind, 0),
                CUDA_SUCCESS);
    }
    const auto map = CUMLRKT_DRIVER(cuMemMap);
    for (std::size_t i = 0; i < rows; ++i) {
      EXPECT_EQ(map(base_ + (i * row_bytes), row_bytes, 0,
                    blocks_[i + 1 == rows ? 1 : 0], 0),
                CUDA_SUCCESS);
    }
    EXPECT_EQ(CUMLRKT_DRIVER(cuMemSetAccess)(base_, bytes, &access, 1),
              CUDA_SUCCESS);
  }
  ~tall_matrix() {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(CUMLRKT_DRIVER(cuMemUnmap)(base_, bytes), CUDA_SUCCESS);
    for (const CUmemGenericAllocationHandle block : blocks_) {
      EXPECT_EQ(CUMLRKT_DRIVER(cuMemRelease)(block), CUDA_SUCCESS);
    }
    EXPECT_EQ(CUMLRKT_DRIVER(cuMemAddressFree)(base_, bytes), CUDA_SUCCESS);
  }
  tall_matrix(const tall_matrix&) = delete;
  tall_matrix& operator=(const tall_matrix&) = delete;
  tall_matrix(tall_matrix&&) = delete;
  tall_matrix& operator=(tall_matrix&&) = delete;

  [[nodiscard]] float* row(std::size_t i) const {
    return std::bit_cast<float*>(base_) + (i * columns);
  }

 private:
  static constexpr std::size_t row_bytes = columns * sizeof(float);
  static constexpr std::size_t bytes = rows * row_bytes;
  CUdeviceptr base_ = 0;
  std::vector<CUmemGenericAllocationHandle> blocks_{0, 0};
};

TEST(ForestRows, ARowPastTheThirtyTwoBitIndexIsNotReadAsAnEarlierOne) {
  CUMLRKT_REQUIRE_GPU();
  constexpr auto features = static_cast<int32_t>(tall_matrix::columns);
  constexpr auto rows = static_cast<int64_t>(tall_matrix::rows);
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const tall_matrix x;
  ASSERT_EQ(cudaMemset(x.row(0), 0, tall_matrix::columns * sizeof(float)),
            cudaSuccess);
  const std::vector<float> last(tall_matrix::columns, past_the_split);
  ASSERT_EQ(cudaMemcpy(x.row(tall_matrix::rows - 1), last.data(),
                       last.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  forest_spec<float> spec;
  spec.n_features = features;
  spec.trees = {{split(0, Operator::kLT, 1.0F, 1, 2), leaf(left), leaf(right)}};
  ensemble::forest f(handle,
                     ensemble::read_scanned_forest(write_forest(spec).bytes));
  const predictor<float> by(handle, f, {x.row(0), rows, features});
  std::vector<float> want(tall_matrix::rows, left);
  want.back() = right;
  std::vector<int32_t> want_ids(tall_matrix::rows, 1);
  want_ids.back() = 2;
  EXPECT_EQ(on_host(handle, by.values()), want);
  EXPECT_EQ(on_host(handle, by.per_tree()), want);
  EXPECT_EQ(on_host(handle, by.leaf_ids()), want_ids);
}

TEST(ForestRows, MoreRowsThanOneCallOfNvforestTakesAreAllPredicted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int32_t targets = 512;
  constexpr std::size_t trees = 8;
  constexpr int64_t rows = 1'048'600;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  std::vector<float> x(static_cast<std::size_t>(rows), 0.0F);
  x.back() = past_the_split;
  auto in = on_device(handle, x);
  forest_spec<float> spec;
  spec.n_targets = targets;
  spec.num_class.assign(targets, 1);
  spec.leaf_shape = {targets, 1};
  spec.output_ids = {-1};
  spec.base_scores.assign(targets, 0);
  spec.trees.assign(trees, {split(0, Operator::kLT, 1.0F, 1, 2),
                            leaf(std::vector<float>(targets, left)),
                            leaf(std::vector<float>(targets, right))});
  ensemble::forest f(handle,
                     ensemble::read_scanned_forest(write_forest(spec).bytes));
  const auto out = predictor<float>(handle, f, {in.data(), rows, 1}).values();
  const auto at = [&](int64_t row) {
    return read_one(out.data(), (row * targets) + targets - 1,
                    stream_of(handle));
  };
  EXPECT_EQ(at(0), left);
  EXPECT_EQ(at(rows - 2), left);
  EXPECT_EQ(at(rows - 1), right);
}

}  // namespace
}  // namespace cumlrkt::test
