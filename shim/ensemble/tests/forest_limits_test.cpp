#include "forest_limits.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "cumlrkt/common.hpp"

namespace cumlrkt::test {
namespace {

using ensemble::fits_shared_memory;
using ensemble::most_rows;
using ensemble::row_width;
using ensemble::tree_size;
using nvforest::infer_kind;

constexpr int64_t two32 = int64_t{1} << 32;

TEST(ForestLimits, ABatchIsTheLargestWhoseIndicesFitIn32Bits) {
  constexpr int64_t threads = 256;
  constexpr int64_t spare = 3;
  for (const int64_t columns :
       {int64_t{1}, int64_t{7}, int64_t{1000}, int64_t{1} << 20}) {
    for (const int64_t outputs : {int64_t{1}, int64_t{10}, int64_t{25344}}) {
      const auto fits = [&](int64_t rows) {
        return rows * columns < two32 &&
               (rows + spare) * outputs * threads < two32;
      };
      const int64_t rows = most_rows({columns, outputs});
      EXPECT_TRUE(fits(rows)) << columns << " " << outputs;
      EXPECT_FALSE(fits(rows + 1)) << columns << " " << outputs;
    }
  }
}

TEST(ForestLimits, ABatchHasARowHoweverWideTheRow) {
  constexpr int64_t widest = (int64_t{1} << 31) - 1;
  EXPECT_EQ(most_rows({widest, 1}), 2);
  EXPECT_EQ(most_rows({1, widest}), 1);
}

std::string refusal(const tree_size& tree, bool single) {
  try {
    if (single) {
      ensemble::require_exact_ids<float>("model", tree);
    } else {
      ensemble::require_exact_ids<double>("model", tree);
    }
    return "accepted";
  } catch (const logic_error& e) {
    return e.what();
  }
}

TEST(ForestLimits, LeavesPastWhatAFloatNumbersAreRefused) {
  constexpr int64_t exact = int64_t{1} << 24;
  constexpr int64_t exact_double = int64_t{1} << 53;
  EXPECT_EQ(refusal({.tree = 0, .nodes = exact + 1}, true), "accepted");
  EXPECT_EQ(refusal({.tree = 3, .nodes = exact + 3}, true),
            "model: tree 3 has 16777219 nodes; nvForest tells a float32 tree's "
            "leaves apart only up to node 16777216");
  EXPECT_EQ(refusal({.tree = 0, .nodes = exact + 3}, false), "accepted");
  EXPECT_EQ(
      refusal({.tree = 0, .nodes = exact_double + 3}, false),
      "model: tree 0 has 9007199254740995 nodes; nvForest tells a float64 "
      "tree's leaves apart only up to node 9007199254740992");
}

bool fits(infer_kind kind, const row_width& row) {
  constexpr int64_t shared = 25344;
  return fits_shared_memory(kind, row, shared);
}

TEST(ForestLimits, OnlySumsKeepACopyOfTheOutputsForEachThread) {
  EXPECT_TRUE(fits(infer_kind::default_kind, {1, 792}));
  EXPECT_FALSE(fits(infer_kind::default_kind, {1, 793}));
  EXPECT_TRUE(fits(infer_kind::per_tree, {1, 25344}));
  EXPECT_FALSE(fits(infer_kind::per_tree, {1, 25345}));
  EXPECT_TRUE(fits(infer_kind::leaf_id, {1, 25344}));
  EXPECT_FALSE(fits(infer_kind::leaf_id, {1, 25345}));
}

TEST(ForestLimits, ARowOfXLargerThanSharedMemoryKeepsEveryThreadsCopy) {
  EXPECT_TRUE(fits(infer_kind::default_kind, {25344, 100}));
  EXPECT_FALSE(fits(infer_kind::default_kind, {25345, 100}));
  EXPECT_TRUE(fits(infer_kind::default_kind, {25345, 99}));
}

}  // namespace
}  // namespace cumlrkt::test
