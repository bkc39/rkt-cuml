#include "forest_fit_footprint.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

namespace cumlrkt::ensemble {
namespace {

// 1,000 rows and 100 classes at cuML's defaults.
constexpr forest_size defaults{.n = 1000,
                               .d = 20,
                               .outputs = 100,
                               .rows = 1000,
                               .rows_held = 1000,
                               .columns = 4,
                               .bins = 128,
                               .batch = 500,
                               .streams = 4,
                               .leaves = 1000,
                               .value_bytes = 4,
                               .bin_bytes = count_bytes,
                               .weighted_draws = false,
                               .shared_values = 25'344};

forest_size with(int64_t forest_size::* field, int64_t value) {
  forest_size s = defaults;
  s.*field = value;
  return s;
}

TEST(ForestFitFootprint, TheMessageNamesTheSizeAndWhatLowersIt) {
  EXPECT_EQ(shortfall(defaults, memory::device),
            "needs about 1.9 GiB of GPU memory for 4 streams, batches of 500 "
            "nodes, 100 classes and 128 bins; lower #:n-streams, "
            "#:max-batch-size below 500, or #:n-bins");
  EXPECT_EQ(shortfall(defaults, memory::pinned),
            "needs about 238.0 KiB of pinned host memory for 4 streams, "
            "batches of 500 nodes, 100 classes and 128 bins; lower "
            "#:n-streams or #:max-batch-size below 500");
}

TEST(ForestFitFootprint, TheMessageOffersNothingThatWouldNotHelp) {
  const auto message = [](const forest_size& s) {
    return shortfall(s, memory::device);
  };
  EXPECT_EQ(message(with(&forest_size::streams, 1)).find("#:n-streams"),
            std::string::npos);
  EXPECT_EQ(message(with(&forest_size::batch, 1)).find("#:max-batch-size"),
            std::string::npos);
  EXPECT_EQ(message(with(&forest_size::bins, 2)).find("#:n-bins"),
            std::string::npos);
  forest_size least = defaults;
  least.streams = 1;
  least.batch = 1;
  least.bins = 1;
  EXPECT_EQ(message(least),
            "needs about 97.0 KiB of GPU memory for 1 stream, batches of 1 "
            "node, 100 classes and 1 bin");
}

forest_size marked(int64_t trees) {
  forest_size s = with(&forest_size::outputs, 1);
  s.marked_trees = trees;
  return s;
}

TEST(ForestFitFootprint, TheMessageNamesTheMarks) {
  constexpr int64_t many = 1'000'000;
  forest_size s = marked(many);
  s.shared_values = many;
  EXPECT_EQ(shortfall(s, memory::device),
            "needs about 974.3 MiB of GPU memory for 4 streams, batches of 500 "
            "nodes, 128 bins and out-of-bag marks for 1000000 trees; lower "
            "#:n-streams, #:max-batch-size below 500, #:n-bins, or "
            "#:n-estimators, or leave out #:oob-score");
  forest_size classes = defaults;
  classes.marked_trees = many;
  EXPECT_NE(shortfall(classes, memory::device)
                .find("batches of 500 nodes, 100 classes, 128 bins and "
                      "out-of-bag marks for 1000000 trees; "),
            std::string::npos);
  EXPECT_EQ(shortfall(classes, memory::pinned),
            shortfall(defaults, memory::pinned));
  forest_size least = marked(1);
  least.streams = 1;
  least.batch = 1;
  least.bins = 1;
  EXPECT_TRUE(shortfall(least, memory::device)
                  .ends_with("1 bin and out-of-bag marks for 1 tree; leave out "
                             "#:oob-score"));
}

// Beside the trees' memory or, of many columns, that of drawing up the bins.
TEST(ForestFitFootprint, MarksAreAByteForEachRowAndTree) {
  constexpr int64_t many_columns = 10'000;
  constexpr int64_t trees = 512;
  for (const int64_t columns : {defaults.d, many_columns}) {
    forest_size without = marked(0);
    without.d = columns;
    forest_size with_marks = marked(trees);
    with_marks.d = columns;
    EXPECT_EQ(total(fit_blocks(with_marks), memory::device) -
                  total(fit_blocks(without), memory::device),
              trees * 1000)
        << columns;
  }
}

// 100 rows' answers of 10 million trees are too many to hold at once.
TEST(ForestFitFootprint, AnswersAreReadInBatchesOfRows) {
  constexpr int64_t many = 10'000'000;
  constexpr int64_t a_million = int64_t{1} << 20U;
  EXPECT_EQ(oob_batch(marked(1)), 1000);
  EXPECT_EQ(oob_batch(marked(a_million)), 4);
  EXPECT_EQ(oob_batch(marked(many)), 1);
  forest_size columns = marked(1);
  columns.d = a_million;
  EXPECT_EQ(oob_batch(columns), 1000);
  columns.by_columns = true;
  EXPECT_EQ(oob_batch(columns), 4);
}

// The numbers of a batch's leaves, as X's type and as int32, where a block's
// shared memory does not hold a row's answers.
TEST(ForestFitFootprint, WideAnswersAlsoCountTheirLeavesNumbers) {
  constexpr int64_t trees = 1024;
  constexpr int64_t rows = 512;
  constexpr int64_t float64_bytes = 8;
  forest_size s = marked(trees);
  s.n = rows;
  s.shared_values = trees;
  const int64_t narrow = oob_bytes(s);
  s.shared_values = trees - 1;
  EXPECT_EQ(oob_bytes(s) - narrow, (4 + 4) * rows * trees);
  s.value_bytes = float64_bytes;
  const int64_t wide = oob_bytes(s);
  s.shared_values = trees;
  EXPECT_EQ(wide - oob_bytes(s), (float64_bytes + 4) * rows * trees);
}

TEST(ForestFitFootprint, ATotalPastInt64Saturates) {
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  forest_size s = defaults;
  s.outputs = most / 4;
  EXPECT_EQ(total(fit_blocks(s), memory::device), most);
  EXPECT_EQ(total(fit_blocks(marked(most / 4)), memory::device), most);
  EXPECT_EQ(product({most, 2}), most);
  EXPECT_EQ(sum({most, 1}), most);
  EXPECT_EQ(aligned(most - 1), most);
}

TEST(ForestFitFootprint, ABatchsLeavesAreAsManyAsATreeHas) {
  EXPECT_EQ(leaf_batch(defaults), 1999);
  EXPECT_EQ(leaf_batch(with(&forest_size::leaves, 1)), 1);
  EXPECT_EQ(leaf_batch(with(&forest_size::leaves, 1'000'000)), 100'000);
  forest_size s = with(&forest_size::batch, 1);
  s.bins = 2;
  EXPECT_EQ(leaf_batch(s), 20);
}

}  // namespace
}  // namespace cumlrkt::ensemble
