#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_footprint.hpp"
#include "forest_memory_fixture.hpp"
#include "forest_oob_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int32_t no_classes = 0;

struct marked_kind {
  bool wide;
  bool by_columns;
  // Or none, for a regression.
  int32_t classes;
  int64_t rows;
};

void PrintTo(const marked_kind& p, std::ostream* out) {
  *out << (p.wide ? "float64" : "float32")
       << (p.by_columns ? " columns" : " rows") << ", " << p.classes
       << " classes, " << p.rows << " rows";
}

std::vector<marked_kind> every_kind() {
  std::vector<marked_kind> kinds;
  for (const bool wide : {false, true}) {
    for (const bool by_columns : {false, true}) {
      for (const int32_t classes : {no_classes, 2, 50}) {
        for (const int64_t rows : {200, 20'000}) {
          kinds.push_back({wide, by_columns, classes, rows});
        }
      }
    }
  }
  return kinds;
}

class ForestOobMemory : public ::testing::TestWithParam<marked_kind> {
 protected:
  template <typename Check>
  static void over(Check&& check) {
    if (GetParam().wide) {
      over_tasks<double>(check);
    } else {
      over_tasks<float>(check);
    }
  }

 private:
  template <typename T, typename Check>
  static void over_tasks(Check&& check) {
    if (GetParam().classes == no_classes) {
      over_trees<T, T>(check);
    } else {
      over_trees<T, int32_t>(check);
    }
  }
  template <typename T, typename L, typename Check>
  static void over_trees(Check&& check) {
    constexpr int32_t shallow = 4;
    constexpr int32_t few_bins = 16;
    constexpr int32_t distinct_targets = 50;
    const marked_kind& p = GetParam();
    const resources res;
    const fit_shape noise{
        .n = p.rows,
        .d = 8,
        .k = p.classes == no_classes ? distinct_targets : p.classes,
        .learnable = false};
    fit_call<T, L> call(res, noise);
    if (p.by_columns) {
      call.features_like(std::vector<T>(call.features), true);
    }
    for (const int32_t trees : {2, 40}) {
      for (const int32_t batch : {1, 64}) {
        SCOPED_TRACE(::testing::Message()
                     << trees << " trees, batches of " << batch);
        bag(call, {.trees = trees, .max_samples = half});
        call.options.max_batch_size = batch;
        // NVIDIA's memcheck sometimes crashes where two threads grow trees.
        call.options.n_streams = 1;
        call.options.n_bins = few_bins;
        call.options.max_depth = shallow;
        check(call);
      }
    }
  }
  static constexpr double half = 0.5;
};

INSTANTIATE_TEST_SUITE_P(Grid, ForestOobMemory,
                         ::testing::ValuesIn(every_kind()));

TEST_P(ForestOobMemory, TheRegionWithItsMarksPeaksAtMostAtTheEstimate) {
  CUMLRKT_REQUIRE_GPU();
  over([](const auto& call) {
    const auto checked = call.checked();
    const int64_t marks = call.options.n_estimators * call.shape.n;
    const int64_t fitted = fitted_peak(call, checked);
    EXPECT_LE(fitted, estimate(checked));
    EXPECT_GT(fitted, marks);
  });
}

// From the checks to the deposits.
TEST_P(ForestOobMemory, TheWholeCallPeaksAtMostAtTheEstimate) {
  CUMLRKT_REQUIRE_GPU();
  over([](auto& call) {
    const int64_t estimated = estimate(call.checked());
    call.reset();
    int64_t used = 0;
    {
      const metered meter;
      EXPECT_EQ(call.run(), "accepted");
      used = meter.adaptor.get_bytes_counter().peak;
      call.reset();
    }
    EXPECT_LE(used, estimated);
  });
}

template <typename T, typename L>
std::string run_within(fit_call<T, L>& call, int64_t bytes) {
  const capped cap(static_cast<std::size_t>(bytes));
  return call.run();
}

template <typename T, typename L>
void expect_the_estimate_is_the_least(fit_call<T, L>& call) {
  constexpr int64_t one_block = 512;
  const int64_t estimated = estimate(call.checked());
  EXPECT_EQ(run_within(call, estimated), "accepted");
  call.reset();
  const std::string refusal = run_within(call, estimated - one_block);
  EXPECT_NE(refusal.find("bins and out-of-bag marks for "), std::string::npos);
  EXPECT_EQ(call.kind, RR_ERROR_OOM);
  EXPECT_EQ(call.oob.state, RR_DEPOSIT_OPEN);
}

TEST_P(ForestOobMemory, ItFitsInTheEstimateAndIsRefusedOneBlockBelow) {
  CUMLRKT_REQUIRE_GPU();
  over([](auto& call) { expect_the_estimate_is_the_least(call); });
}

template <typename T>
class ForestOobEstimate : public ::testing::Test {
 protected:
  // Of a fit whose out-of-bag answers take more than its trees.
  static void expect_the_least(const fit_shape& shape, const bag_shape& bags) {
    constexpr int32_t few_bins = 8;
    constexpr int32_t shallow = 4;
    const resources res;
    fit_call<T, T> call(res, shape);
    bag(call, bags);
    call.options.max_batch_size = 1;
    call.options.n_streams = 1;
    call.options.n_bins = few_bins;
    call.options.max_depth = shallow;
    expect_the_estimate_is_the_least(call);
  }
};
using value_types = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ForestOobEstimate, value_types);

TYPED_TEST(ForestOobEstimate, CountsTheRowsThatAreScored) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_rows{
      .n = 20'000, .d = 2, .k = 50, .learnable = false};
  constexpr bag_shape few_drawn{.trees = 1, .max_samples = 0.01};
  this->expect_the_least(many_rows, few_drawn);
}

TYPED_TEST(ForestOobEstimate, CountsACopyOfABatchOfColumns) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_columns{
      .n = 8192, .d = 1024, .k = 50, .learnable = false};
  constexpr bag_shape by_columns{.trees = 2, .by_columns = true};
  this->expect_the_least(many_columns, by_columns);
}

}  // namespace
}  // namespace cumlrkt::test
