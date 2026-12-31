#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <raft/core/handle.hpp>
#include <random>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <string>
#include <thread>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/support.hpp"
#include "ensemble_fixture.hpp"
#include "fit_turn.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_trial.hpp"
#include "forest_memory_fixture.hpp"
#include "raftrkt/view.hpp"
#include "trimmed_when_full.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t columns = 4;

struct question {
  int64_t rows;
  int32_t classes;
};

void leave_some_to_spare(const raft::handle_t& handle) {
  constexpr std::size_t spare = std::size_t{64} << 20;
  static_cast<void>(rmm::device_buffer(spare, stream_of(handle)));
  settle(handle);
}

// What the pool has with nothing to spare. It then gets some to spare.
int64_t reserved_when_idle(const raft::handle_t& handle) {
  settle(handle);
  ensemble::trim_pool();
  const int64_t before = reserved();
  leave_some_to_spare(handle);
  EXPECT_GT(reserved(), before);
  return before;
}

// A forest and an X that it did not see.
template <typename T>
class asked {
 public:
  explicit asked(const question& q)
      : call_(res_, {.d = columns, .k = q.classes, .learnable = false}),
        forest_(res_, call_),
        x_(on_device(call_.handle(), drawn(q.rows))),
        view_(device_view(x_, {q.rows, columns})) {}

  template <typename V>
  std::vector<V> answered(int32_t mode) {
    answer into(res_);
    EXPECT_EQ(ask(mode, into), "accepted");
    return into.values<V>();
  }
  std::string ask(int32_t mode, answer& into) {
    return forest_.ask(view_, mode, nullptr, into.out());
  }
  std::string classified_or(int32_t mode) {
    answer into(res_);
    return ask(mode, into);
  }
  std::string predicted_or(int32_t output) {
    answer into(res_);
    return outcome(cuml_ensemble_forest_predict(
        res_.handle, call_.model.regions, &view_, into.out(), output));
  }
  // Puts the leaves on the device, where they stay with the forest.
  void prime() {
    static_cast<void>(
        forest_.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA));
  }
  [[nodiscard]] const raft::handle_t& handle() const {
    return call_.handle();
  }

 private:
  static std::vector<T> drawn(int64_t n) {
    std::mt19937 random(2);
    constexpr uint32_t values = 97;
    constexpr T grid = 8;
    std::vector<T> x(static_cast<std::size_t>(n * columns));
    for (T& v : x) {
      v = static_cast<T>(random() % values) / grid;
    }
    return x;
  }

  resources res_;
  fit_call<T> call_;
  classified<T> forest_;
  rmm::device_uvector<T> x_;
  rr_view view_;
};

template <typename T>
class ForestClassifyMemory : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestClassifyMemory, floats);

// Several batches each, by nvForest for 3 classes and by leaves for 1,000.
TYPED_TEST(ForestClassifyMemory, LabelsTakeLessThanEveryShare) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  for (const question& q : {question{3'000'000, 3}, question{10'000, 1000}}) {
    SCOPED_TRACE(q.classes);
    asked<T> rows(q);
    const std::vector<int32_t> wanted = first_maxima(
        rows.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA), q.classes);
    const std::size_t shares =
        static_cast<std::size_t>(q.rows * q.classes) * sizeof(T);
    const capped cap(shares - 1);
    EXPECT_TRUE(rows.template answered<int32_t>(
                    CUML_ENSEMBLE_CLASSIFY_LABELS) == wanted);
  }
}

// Refuses a block of every row's leaves, as a full GPU would, and leaves raft's
// pool in place for what follows.
class full {
 public:
  full()
      : pool_(rmm::mr::get_current_device_resource_ref()),
        watch_({.before =
                    [this](std::size_t asked_for) {
                      if (asked_for >= leaves) {
                        rmm::mr::set_current_device_resource(pool_);
                        throw rmm::out_of_memory("full");
                      }
                    },
                .after = [](std::size_t) {},
                .freed = [](std::size_t, cuda::stream_ref) {}}) {}

 private:
  static constexpr std::size_t leaves = 2'000'000;

  device_resource pool_;
  watched watch_;
};

constexpr question many{.rows = 200'000, .classes = 1000};

TYPED_TEST(ForestClassifyMemory, ARefusalGivesThePoolsMemoryBack) {
  CUMLRKT_REQUIRE_GPU();
  asked<TypeParam> rows(many);
  rows.prime();
  const auto gives_back = [&](auto ask) {
    const int64_t before = reserved_when_idle(rows.handle());
    std::string refused;
    {
      const full gpu;
      refused = ask();
    }
    EXPECT_TRUE(refused.ends_with("full")) << refused;
    EXPECT_EQ(reserved(), before);
  };
  for (const int32_t what : {0, 1, 2}) {
    SCOPED_TRACE(what);
    gives_back([&] { return rows.classified_or(what); });
    gives_back([&] { return rows.predicted_or(what); });
  }
}

TYPED_TEST(ForestClassifyMemory, ARefusedRegressionGivesItsMemoryBackToo) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int64_t rows = 2'000'000;
  const resources res;
  constexpr fit_shape many_targets{.d = columns, .k = 64};
  regression_call<TypeParam> call(res, many_targets);
  ASSERT_EQ(call.run(), "accepted");
  auto x = on_device(call.handle(),
                     std::vector<TypeParam>(rows * columns, TypeParam{1}));
  const rr_view view = device_view(x, {rows, columns});
  const auto ask = [&] {
    answer into(res);
    return outcome(cuml_ensemble_forest_regress(res.handle, call.model.regions,
                                                &view, into.out()));
  };
  ASSERT_EQ(ask(), "accepted");
  const int64_t before = reserved_when_idle(call.handle());
  std::string refused;
  {
    const full gpu;
    refused = ask();
  }
  EXPECT_TRUE(refused.ends_with("full")) << refused;
  EXPECT_EQ(reserved(), before);
}

void refuse(const raft::handle_t& handle) {
  EXPECT_THROW(ensemble::trimmed_when_full(
                   handle, [] { throw rmm::out_of_memory("full"); }),
               rmm::out_of_memory);
}

TEST(TrimmedWhenFull, AFitThatRunsKeepsThePoolsMemoryToItsEnd) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<float> call(res, {});
  const raft::handle_t& handle = call.handle();
  const int64_t before = reserved_when_idle(handle);
  {
    const ensemble::fitting fit(raftrkt::device_of(handle));
    refuse(handle);
    EXPECT_GT(reserved(), before);
  }
  EXPECT_EQ(reserved(), before);
  leave_some_to_spare(handle);
  {
    const ensemble::fitting no_trim_due(raftrkt::device_of(handle));
  }
  EXPECT_GT(reserved(), before);
  refuse(handle);
  EXPECT_EQ(reserved(), before);
}

// The fit has trimmed the pool by then, and still has its turn.
TEST(TrimmedWhenFull, ARefusalWhileAForestIsPublishedIsTrimmedToo) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<float> call(res, {});
  const raft::handle_t& handle = call.handle();
  const int64_t before = reserved_when_idle(handle);
  ensemble::fit_alone(
      handle, [&] { return call.checked(); },
      [&](ensemble::fitted<float>&& /*forest*/) {
        EXPECT_EQ(reserved(), before);
        leave_some_to_spare(handle);
        std::thread([&] { refuse(handle); }).join();
        EXPECT_GT(reserved(), before);
      });
  EXPECT_EQ(reserved(), before);
}

}  // namespace
}  // namespace cumlrkt::test
