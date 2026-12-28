#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <ostream>
#include <raft/core/handle.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_footprint.hpp"
#include "forest_fit_trial.hpp"
#include "forest_model.hpp"
#include "raftrkt/core.h"

namespace cumlrkt::test {
namespace {

using ensemble::memory;
using ensemble::total;
using device_resource = cuda::mr::any_resource<cuda::mr::device_accessible>;

// Puts an adaptor over the resource that the fits really use.
template <typename Adaptor>
class adapted {
 public:
  template <typename... Args>
  explicit adapted(Args... args)
      : previous_(rmm::mr::get_current_device_resource_ref()),
        adaptor(previous_, args...) {
    rmm::mr::set_current_device_resource(adaptor);
  }
  ~adapted() {
    rmm::mr::set_current_device_resource(std::move(previous_));
  }
  adapted(const adapted&) = delete;
  adapted& operator=(const adapted&) = delete;
  adapted(adapted&&) = delete;
  adapted& operator=(adapted&&) = delete;

 private:
  device_resource previous_;

 public:
  Adaptor adaptor;
};

using metered = adapted<rmm::mr::statistics_resource_adaptor>;
using capped = adapted<rmm::mr::limiting_resource_adaptor>;

template <typename Run>
int64_t peak_of(Run&& run) {
  const metered meter;
  std::forward<Run>(run)();
  return meter.adaptor.get_bytes_counter().peak;
}

template <typename T>
int64_t estimate(const ensemble::training<T, int32_t>& t) {
  return total(ensemble::fit_blocks(t.size), memory::device);
}

template <typename T>
int64_t fitted_peak(const fit_call<T>& call,
                    const ensemble::training<T, int32_t>& checked) {
  const raft::handle_t handle =
      ensemble::with_streams(call.handle(), checked.size.streams);
  std::vector<T> importances(static_cast<std::size_t>(call.shape.d));
  forest model;
  return peak_of([&] {
    ensemble::run_region(handle, checked, model.out(), importances.data());
  });
}

struct problem_kind {
  bool wide;
  bool weighted;
  bool bootstrap;
  int32_t classes;
  int32_t bins;
};

void PrintTo(const problem_kind& p, std::ostream* out) {
  *out << (p.wide ? "float64" : "float32") << (p.weighted ? ", weighted" : "")
       << (p.bootstrap ? ", bootstrap" : "") << ", " << p.classes
       << " classes, " << p.bins << " bins";
}

std::vector<problem_kind> every_kind() {
  std::vector<problem_kind> kinds;
  for (const bool wide : {false, true}) {
    for (const bool weighted : {false, true}) {
      for (const bool bootstrap : {false, true}) {
        for (const int32_t classes : {2, 50}) {
          for (const int32_t bins : {2, 128}) {
            kinds.push_back({wide, weighted, bootstrap, classes, bins});
          }
        }
      }
    }
  }
  return kinds;
}

class ForestFitMemory : public ::testing::TestWithParam<problem_kind> {
 protected:
  template <typename Check>
  static void over(Check&& check) {
    if (GetParam().wide) {
      over_values<double>(check);
    } else {
      over_values<float>(check);
    }
  }

 private:
  template <typename T, typename Check>
  static void over_values(Check&& check) {
    constexpr int32_t shallow = 6;
    constexpr double half = 0.5;
    const problem_kind& p = GetParam();
    const resources res;
    const fit_shape noise{
        .n = 2000, .d = 8, .k = p.classes, .learnable = false};
    fit_call<T> call(res, noise);
    if (p.weighted) {
      call.weigh(dyadic_weights<T>(call.shape.n));
    }
    call.options.bootstrap = p.bootstrap;
    call.options.max_features = half;
    call.options.n_bins = p.bins;
    call.options.max_depth = shallow;
    for (const int32_t batch : {1, 64}) {
      for (const int32_t streams : {1, 3}) {
        for (const int32_t leaves : {-1, 8}) {
          SCOPED_TRACE(::testing::Message()
                       << "batch " << batch << ", " << streams << " streams, "
                       << leaves << " leaves");
          call.options.max_batch_size = batch;
          call.options.n_streams = streams;
          call.options.n_estimators = streams;
          call.options.max_leaf_nodes = leaves;
          check(call);
        }
      }
    }
  }
};

INSTANTIATE_TEST_SUITE_P(Grid, ForestFitMemory,
                         ::testing::ValuesIn(every_kind()));

template <typename T>
int64_t trial_peak(const fit_call<T>& call, const ensemble::forest_size& size) {
  const raft::handle_t handle =
      ensemble::with_streams(call.handle(), size.streams);
  return peak_of([&] { ensemble::require_room(handle, size); });
}

TEST_P(ForestFitMemory, TheFitsPeakIsAtMostTheEstimateWhichIsTheTrials) {
  CUMLRKT_REQUIRE_GPU();
  over([](const auto& call) {
    const auto checked = call.checked();
    const int64_t estimated = estimate(checked);
    EXPECT_EQ(trial_peak(call, checked.size), estimated);
    const int64_t fitted = fitted_peak(call, checked);
    EXPECT_LE(fitted, estimated);
    EXPECT_GT(fitted, 0);
  });
}

template <typename T>
bool fits_within(const fit_call<T>& call,
                 const ensemble::training<T, int32_t>& checked, int64_t bytes) {
  const capped cap(static_cast<std::size_t>(bytes));
  try {
    static_cast<void>(ensemble::grow(call.handle(), checked));
    return true;
  } catch (const ensemble::no_room&) {
    return false;
  }
}

TEST_P(ForestFitMemory, ItFitsInTheEstimateAndIsRefusedOneBlockBelow) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int64_t one_block = 512;
  over([&](const auto& call) {
    const auto checked = call.checked();
    const int64_t estimated = estimate(checked);
    EXPECT_TRUE(fits_within(call, checked, estimated));
    EXPECT_FALSE(fits_within(call, checked, estimated - one_block));
  });
}

// Our arithmetic, not cuML's: its pinned vectors make a resource of their own,
// which no counter sees.
TEST_P(ForestFitMemory, OurPinnedBlocksAreTheFormulas) {
  CUMLRKT_REQUIRE_GPU();
  over([](const auto& call) {
    const ensemble::forest_size s = call.checked().size;
    const auto rounded = [](int64_t bytes) {
      constexpr int64_t block = 512;
      return ((bytes + block - 1) / block) * block;
    };
    const int64_t each = rounded(24 * (1 + s.batch + (s.rows / 128))) +
                         rounded(64 * s.batch) + rounded(32 * s.batch);
    EXPECT_EQ(total(ensemble::fit_blocks(s), memory::pinned), s.streams * each);
  });
}

struct histogram {
  int32_t classes;
  int32_t bins;
  bool weighted;
};

template <typename T>
void expect_a_close_estimate(const histogram& h) {
  const resources res;
  const fit_shape noise{.n = 2000, .d = 12, .k = h.classes, .learnable = false};
  fit_call<T> call(res, noise);
  call.options.n_bins = h.bins;
  call.options.n_streams = 1;
  if (h.weighted) {
    call.weigh(dyadic_weights<T>(call.shape.n));
    call.options.bootstrap = false;
  }
  const auto checked = call.checked();
  const ensemble::forest_size& s = checked.size;
  const int64_t estimated = estimate(checked);
  EXPECT_GT(s.bin_bytes * 10 * s.batch * s.bins * s.outputs,
            estimated * 8 / 10);
  EXPECT_LE(static_cast<double>(estimated),
            1.25 * static_cast<double>(fitted_peak(call, checked)));
}

TEST(ForestFitEstimate, IsWithinAQuarterOfThePeakWhereHistogramsDominate) {
  CUMLRKT_REQUIRE_GPU();
  for (const bool weighted : {false, true}) {
    for (const histogram& h :
         {histogram{10, 64, weighted}, histogram{3, 128, !weighted}}) {
      expect_a_close_estimate<float>(h);
      expect_a_close_estimate<double>(h);
    }
  }
}

// cuML gives its row buffer room for every row and then keeps those of
// positive weight.
TEST(ForestFitZeroWeights, TheRowsLeftOutAreCounted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t kept = 100;
  constexpr fit_shape many_rows{.n = 50'000, .d = 2, .k = 2};
  const resources res;
  fit_call<float> call(res, many_rows);
  std::vector<float> w(many_rows.n, 0);
  std::fill_n(w.begin(), kept, 1.0F);
  call.weigh(w);
  call.options.bootstrap = false;
  call.options.n_bins = 4;
  const auto checked = call.checked();
  EXPECT_LE(fitted_peak(call, checked), estimate(checked));
}

// The cumulative weights, and each stream's draws against them.
TEST(ForestFitWeightedDraws, TheyAreCounted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int32_t shallow = 3;
  constexpr fit_shape many_rows{.n = 100'000, .d = 2, .k = 2};
  const resources res;
  fit_call<float> call(res, many_rows);
  call.weigh(dyadic_weights<float>(call.shape.n));
  call.options.n_bins = 4;
  call.options.max_batch_size = 1;
  call.options.max_depth = shallow;
  for (const int32_t streams : {1, 3}) {
    call.options.n_streams = streams;
    call.options.n_estimators = streams;
    const auto checked = call.checked();
    const int64_t fitted = fitted_peak(call, checked);
    EXPECT_LE(fitted, estimate(checked));
    EXPECT_GT(fitted, estimate(checked) * 9 / 10);
  }
}

// With many columns and few nodes the quantiles need more than the trees.
TEST(ForestFitQuantiles, TheirScratchIsCounted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_columns{.n = 600, .d = 500, .k = 2};
  const resources res;
  fit_call<float> call(res, many_columns);
  call.options.max_batch_size = 1;
  call.options.max_depth = 4;
  const auto checked = call.checked();
  const int64_t estimated = estimate(checked);
  const int64_t fitted = fitted_peak(call, checked);
  EXPECT_LE(fitted, estimated);
  EXPECT_GT(fitted, estimated * 9 / 10);
  EXPECT_TRUE(fits_within(call, checked, estimated));
}

TEST(ForestFitBatch, RunsNoLargerThanItIsCounted) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_classes{.k = 50};
  const resources res;
  fit_call<float> call(res, many_classes);
  const auto checked = call.checked();
  EXPECT_EQ(checked.size.batch, 128);
  EXPECT_LE(fitted_peak(call, checked), estimate(checked));
}

TEST(ForestFitRefusal, TooLittleMemoryIsAnOutOfMemoryAndTheNextFitWorks) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_classes{.n = 2000, .d = 8, .k = 50};
  constexpr int32_t batch = 64;
  const resources res;
  fit_call<float> call(res, many_classes);
  call.options.max_batch_size = batch;
  {
    // Room for the checks and not for the fit.
    const capped cap(std::size_t{1} << 20);
    EXPECT_EQ(call.run(),
              "needs about 64.6 MiB of GPU memory for 2 streams, batches of 64 "
              "nodes, 50 classes and 128 bins; lower #:n-streams, "
              "#:max-batch-size below 64, or #:n-bins");
    EXPECT_EQ(call.kind, RR_ERROR_OOM);
  }
  EXPECT_EQ(call.run(), "accepted");
}

TEST(ForestFitRefusal, MoreThanTheDeviceHoldsIsRefusedWithoutATrial) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape large{.n = 8192, .d = 4, .k = 1000};
  constexpr int32_t most_bins = 1024;
  const resources res;
  fit_call<float> call(res, large);
  call.options.n_bins = most_bins;
  call.options.n_streams = 1;
  const auto checked = call.checked();
  const raft::handle_t handle = ensemble::with_streams(call.handle(), 1);
  EXPECT_EQ(peak_of([&] {
              EXPECT_THROW(ensemble::require_room(handle, checked.size),
                           ensemble::no_room);
            }),
            0);
  EXPECT_EQ(call.run(),
            "needs about 312.6 GiB of GPU memory for 1 stream, batches of 4096 "
            "nodes, 1000 classes and 1024 bins; lower #:max-batch-size below "
            "4096 or #:n-bins");
}

TEST(ForestFitRefusal, TooLittlePinnedMemoryIsNamed) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<float> call(res, {});
  const auto checked = call.checked();
  const raft::handle_t handle =
      ensemble::with_streams(call.handle(), checked.size.streams);
  const int64_t pinned =
      total(ensemble::fit_blocks(checked.size), memory::pinned);
  const auto within = [&](int64_t bytes) -> std::string {
    try {
      ensemble::require_room(handle, checked.size,
                             rmm::mr::limiting_resource_adaptor(
                                 rmm::mr::pinned_host_memory_resource{},
                                 static_cast<std::size_t>(bytes)));
      return "accepted";
    } catch (const ensemble::no_room& e) {
      return e.what();
    }
  };
  EXPECT_EQ(within(pinned), "accepted");
  const std::string refusal = within(pinned - 1);
  EXPECT_NE(refusal.find("of pinned host memory for 2 streams"),
            std::string::npos)
      << refusal;
}

// Without the lock both trials pass or one is refused.
TEST(ForestFitLock, TwoThreadsFitWhereThereIsRoomForOne) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int rounds = 4;
  constexpr fit_shape shape{.n = 2000, .d = 8, .k = 20};
  const resources first;
  const resources second;
  const fit_call<float> one(first, shape);
  const fit_call<float> two(second, shape);
  const auto checked_one = one.checked();
  const auto checked_two = two.checked();
  const capped cap(static_cast<std::size_t>(estimate(checked_one)));
  const auto refusals = [](const fit_call<float>& call,
                           const ensemble::training<float, int32_t>& checked) {
    int refused = 0;
    for (int i = 0; i < rounds; ++i) {
      try {
        static_cast<void>(ensemble::grow(call.handle(), checked));
      } catch (const ensemble::no_room&) {
        ++refused;
      }
    }
    return refused;
  };
  int refused_two = 0;
  std::thread other([&] { refused_two = refusals(two, checked_two); });
  const int refused_one = refusals(one, checked_one);
  other.join();
  EXPECT_EQ(refused_one, 0);
  EXPECT_EQ(refused_two, 0);
}

}  // namespace
}  // namespace cumlrkt::test
