#include <gtest/gtest.h>
#include <treelite/gtil.h>

#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <latch>
#include <raft/core/handle.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <thread>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_footprint.hpp"
#include "forest_model.hpp"
#include "forest_predict.hpp"
#include "forest_subject.hpp"

namespace cumlrkt::test {
namespace {

using treelite::gtil::PredictKind;
using any_resource = cuda::mr::any_resource<cuda::mr::device_accessible>;

constexpr int32_t classes = 1000;
constexpr int few_rows = 10;

any_resource current_resource() {
  return any_resource{rmm::mr::get_current_device_resource_ref()};
}

class resource_scope {
 public:
  explicit resource_scope(any_resource r)
      : previous_(rmm::mr::set_current_device_resource(std::move(r))) {}
  ~resource_scope() {
    rmm::mr::set_current_device_resource(std::move(previous_));
  }
  resource_scope(const resource_scope&) = delete;
  resource_scope& operator=(const resource_scope&) = delete;
  resource_scope(resource_scope&&) = delete;
  resource_scope& operator=(resource_scope&&) = delete;

 private:
  any_resource previous_;
};

class allocation_meter {
 public:
  allocation_meter() : stats_(current_resource()), scope_(stats_) {}

  [[nodiscard]] int64_t held() const {
    return stats_.get_bytes_counter().value;
  }
  template <typename Fn>
  int64_t allocated_by(Fn&& fn) const {
    const int64_t before = stats_.get_bytes_counter().total;
    std::forward<Fn>(fn)();
    return stats_.get_bytes_counter().total - before;
  }

 private:
  rmm::mr::statistics_resource_adaptor stats_;
  resource_scope scope_;
};

template <typename T>
subject<T> wide_forest(const raft::handle_t& handle) {
  grower random;
  constexpr int trees = 32;
  constexpr int depth = 6;
  auto spec = grown<T>(random, {.trees = trees,
                                .depth = depth,
                                .outputs = classes,
                                .vector_leaves = true});
  return {handle, spec, random.rows<T>(few_rows)};
}

template <typename T>
int64_t leaves_of(subject<T>& f) {
  ensemble::forest& model = f.model();
  return model.read_host([&](const treelite::Model& host) {
    return ensemble::device_leaves_footprint(host, model.shape());
  });
}

template <typename T>
class ForestLeaves : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestLeaves, floats);

TYPED_TEST(ForestLeaves, OnlyTheFirstWidePredictionUploadsThem) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const allocation_meter meter;
  subject<T> f = wide_forest<T>(handle);
  const auto values = [&] { static_cast<void>(f.by().values()); };
  const auto per_tree = [&] { static_cast<void>(f.by().per_tree()); };
  const int64_t loaded = meter.held();
  const int64_t first = meter.allocated_by(values);
  EXPECT_EQ(meter.held() - loaded, leaves_of(f));
  EXPECT_EQ(first - meter.allocated_by(values), leaves_of(f));
  constexpr int64_t id_bytes = sizeof(T) + sizeof(int32_t);
  EXPECT_EQ(meter.allocated_by(per_tree),
            few_rows * f.model().shape().n_trees *
                (id_bytes + (classes * static_cast<int64_t>(sizeof(T)))));
  EXPECT_EQ(meter.held() - loaded, leaves_of(f));
}

TYPED_TEST(ForestLeaves, AForestThatNvforestSumsUploadsNone) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const allocation_meter meter;
  grower random;
  subject<T> f(handle, grown<T>(random, {.trees = 3, .depth = 3}),
               random.rows<T>(few_rows));
  const int64_t loaded = meter.held();
  static_cast<void>(f.by().values());
  static_cast<void>(f.by().per_tree());
  static_cast<void>(f.by().leaf_ids());
  EXPECT_EQ(meter.held(), loaded);
  ensemble::forest& model = f.model();
  EXPECT_EQ(model.opaque_bytes(),
            model.read_host([&](const treelite::Model& host) {
              return ensemble::footprint(host, model.shape());
            }));
}

TYPED_TEST(ForestLeaves, TheCollectorCountsThemFromTheLoad) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  subject<T> f = wide_forest<T>(handle);
  ensemble::forest& model = f.model();
  EXPECT_EQ(model.opaque_bytes(),
            leaves_of(f) + model.read_host([&](const treelite::Model& host) {
              return ensemble::footprint(host, model.shape());
            }));
}

TYPED_TEST(ForestLeaves, AReleaseReturnsThem) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const allocation_meter meter;
  subject<T> f = wide_forest<T>(handle);
  const int64_t loaded = meter.held();
  const int64_t trees = f.model().shape().n_trees;
  static_cast<void>(f.by().values());
  EXPECT_GT(meter.held(), loaded);
  EXPECT_TRUE(f.model().release());
  EXPECT_EQ(meter.held(), loaded - trees);
}

TYPED_TEST(ForestLeaves, ThreadsThatPredictFirstAtOnceShareOneUpload) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr int threads = 4;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  const allocation_meter meter;
  subject<T> f = wide_forest<T>(handle);
  const int64_t loaded = meter.held();
  std::vector<std::vector<T>> answers(threads);
  std::latch start{threads};
  const int64_t allocated = meter.allocated_by([&] {
    std::vector<std::jthread> running;
    running.reserve(threads);
    for (std::vector<T>& answer : answers) {
      running.emplace_back([&] {
        const resources own;
        const raft::handle_t mine = with_stream_pool(own);
        start.arrive_and_wait();
        answer = on_host(mine, f.on(mine).values());
      });
    }
  });
  const int64_t scratch =
      threads * meter.allocated_by([&] { static_cast<void>(f.by().values()); });
  EXPECT_EQ(allocated - scratch, leaves_of(f));
  EXPECT_EQ(meter.held() - loaded, leaves_of(f));
  const std::vector<T> expected =
      f.by_treelite(PredictKind::kPredictDefault, classes);
  for (const std::vector<T>& answer : answers) {
    EXPECT_EQ(answer, expected);
  }
}

template <typename T>
bool runs_out_of_memory(subject<T>& f) {
  try {
    static_cast<void>(f.by().values());
    return false;
  } catch (const rmm::out_of_memory&) {
    return true;
  }
}

TYPED_TEST(ForestLeaves, AFailedUploadLeavesTheModelUsable) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  subject<T> f = wide_forest<T>(handle);
  {
    const rmm::mr::limiting_resource_adaptor small(
        current_resource(), static_cast<std::size_t>(leaves_of(f) / 2));
    const resource_scope scope(small);
    EXPECT_TRUE(runs_out_of_memory(f));
    EXPECT_EQ(small.get_allocated_bytes(), 0);
    EXPECT_EQ(on_host(handle, f.by().leaf_ids()),
              f.leaves_by_treelite(f.model().shape().n_trees));
  }
  EXPECT_EQ(on_host(handle, f.by().values()),
            f.by_treelite(PredictKind::kPredictDefault, classes));
}

}  // namespace
}  // namespace cumlrkt::test
