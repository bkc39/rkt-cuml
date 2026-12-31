#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <raft/core/resource/device_id.hpp>
#include <string>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_footprint.hpp"
#include "forest_footprint.hpp"
#include "forest_limits.hpp"
#include "forest_memory_fixture.hpp"
#include "forest_model.hpp"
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
  // Of 2 and of 40 trees, with batches of 1 and of 64 nodes.
  template <typename Check>
  static void over(const bag_shape& bags, Check&& check) {
    if (GetParam().wide) {
      over_tasks<double>(bags, check);
    } else {
      over_tasks<float>(bags, check);
    }
  }
  static constexpr bag_shape halves{.trees = 2, .max_samples = 0.5};

 private:
  template <typename T, typename Check>
  static void over_tasks(const bag_shape& bags, Check&& check) {
    if (GetParam().classes == no_classes) {
      over_trees<T, T>(bags, check);
    } else {
      over_trees<T, int32_t>(bags, check);
    }
  }
  template <typename T, typename L, typename Check>
  static void over_trees(bag_shape bags, Check&& check) {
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
        bags.trees = trees;
        bag(call, bags);
        call.options.max_batch_size = batch;
        call.options.n_bins = few_bins;
        call.options.max_depth = shallow;
        check(call);
      }
    }
  }
};

INSTANTIATE_TEST_SUITE_P(Grid, ForestOobMemory,
                         ::testing::ValuesIn(every_kind()));

template <typename T, typename L>
void expect_the_region_within_the_estimate(const fit_call<T, L>& call) {
  const auto checked = call.checked();
  const int64_t marks = call.options.n_estimators * call.shape.n;
  const int64_t fitted = fitted_peak(call, checked);
  EXPECT_LE(fitted, estimate(checked));
  EXPECT_GT(fitted, marks);
}

// From the checks to the deposits.
template <typename T, typename L>
int64_t whole_peak(fit_call<T, L>& call) {
  call.reset();
  return peak_of([&] {
    EXPECT_EQ(call.run(), "accepted");
    call.reset();
  });
}

TEST_P(ForestOobMemory, TheRegionWithItsMarksPeaksAtMostAtTheEstimate) {
  CUMLRKT_REQUIRE_GPU();
  over(halves, [](auto& call) { expect_the_region_within_the_estimate(call); });
}

TEST_P(ForestOobMemory, TheWholeCallPeaksAtMostAtTheEstimate) {
  CUMLRKT_REQUIRE_GPU();
  over(halves, [](auto& call) {
    EXPECT_LE(whole_peak(call), estimate(call.checked()));
  });
}

// The checks leave the weights on the device before the estimate is tried.
TEST_P(ForestOobMemory, SoDoTwoStreamsOfWeightedDraws) {
  CUMLRKT_REQUIRE_GPU();
  constexpr bag_shape weighted_pairs{
      .trees = 2, .max_samples = 0.5, .weighted = true, .streams = 2};
  over(weighted_pairs, [](auto& call) {
    const int64_t weights = int64_t{sizeof(double)} * call.shape.n;
    expect_the_region_within_the_estimate(call);
    EXPECT_LE(whole_peak(call), estimate(call.checked()) + weights);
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
  over(halves, [](auto& call) { expect_the_estimate_is_the_least(call); });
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

// What the finished forest alone can tell, and so no estimate counts.
template <typename T>
int64_t table_of_leaves(const fit_call<T>& call) {
  auto grown = ensemble::grow(call.handle(), call.checked());
  ensemble::forest f(call.handle(), std::move(grown.model));
  return f.read_host([&](const treelite::Model& host) {
    return ensemble::device_leaves_footprint(host, f.shape());
  });
}

// Too many for nvForest, and of so many trees that their leaves' numbers show.
TYPED_TEST(ForestOobEstimate, CountsTheNumbersOfTheLeavesOfWideAnswers) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_rows{.n = 500, .d = 2, .k = 50};
  constexpr int32_t shallow = 3;
  constexpr int32_t few_bins = 8;
  constexpr int32_t few_nodes = 8;
  const resources res;
  fit_call<TypeParam> call(res, many_rows);
  const int64_t shared = ensemble::shared_values<TypeParam>(
      raft::resource::get_device_id(call.handle()));
  bag(call, {.trees = static_cast<int32_t>((shared / many_rows.k) + 1)});
  call.options.max_batch_size = few_nodes;
  call.options.n_bins = few_bins;
  call.options.max_depth = shallow;
  EXPECT_LE(whole_peak(call), estimate(call.checked()) + table_of_leaves(call));
}

}  // namespace
}  // namespace cumlrkt::test
