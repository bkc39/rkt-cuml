#include "forest_scan.hpp"

#include <gtest/gtest.h>
#include <treelite/tree.h>
#include <treelite/version.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <nvforest/treelite_importer.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cumlrkt/common.hpp"
#include "forest_footprint.hpp"
#include "forest_infinity.hpp"
#include "forest_reader.hpp"
#include "forest_view.hpp"
#include "forest_writer.hpp"

namespace {

thread_local std::size_t allocated = 0;

}  // namespace

// ASAN pairs its own operators, so there `allocated` stays 0.
#ifndef __SANITIZE_ADDRESS__
// gcc 15 inlines only one of the pair and then takes them for mismatched.
[[gnu::noinline]] void* operator new(std::size_t size) {
  allocated += size;
  if (void* const block = std::malloc(size == 0 ? 1 : size)) {
    return block;
  }
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* block) noexcept {
  std::free(block);
}
[[gnu::noinline]] void operator delete(void* block,
                                       std::size_t /*size*/) noexcept {
  std::free(block);
}
#endif

namespace cumlrkt::test {
namespace {

using treelite::Operator;
using treelite::TaskType;

constexpr std::size_t version_bytes = 3 * sizeof(int32_t);
constexpr std::size_t message_allowance = 2048;
constexpr uint32_t in_a_second_word = 40;
constexpr int every_bit = 0xFF;

forest_spec<float> classifier() {
  using list = std::vector<float>;
  return {.task = TaskType::kMultiClf,
          .n_features = 3,
          .num_class = {2},
          .leaf_shape = {1, 2},
          .output_ids = {-1},
          .base_scores = {0, 0},
          .statistics = true,
          .trees = {{split(0, Operator::kLE, 1.0F, 1, 2), leaf(list{1, 3}),
                     split(2, Operator::kGE, -1.0F, 3, 4), leaf(list{1, 0}),
                     leaf(list{2, 2})},
                    {leaf(list{0, 1})}}};
}

forest_spec<double> regressor() {
  return {
      .n_features = 2,
      .postprocessor = "sigmoid",
      .trees = {{split(1, Operator::kLT, 1.0, 1, 2), leaf(1.0),
                 category_split<double>(0, {1, in_a_second_word}, 4, 3),
                 leaf(double{2}), leaf(double{3})},
                {split(0, Operator::kGT, 0.0, 2, 1), leaf(-1.0), leaf(0.0)}}};
}

std::vector<written_forest> samples() {
  return {write_forest(classifier()), write_forest(regressor())};
}

struct verdict {
  std::string refusal;
  std::size_t allocated = 0;
};

verdict scanned(const std::string& bytes) {
  const std::vector<char> exact(bytes.begin(), bytes.end());
  const std::size_t before = allocated;
  try {
    static_cast<void>(ensemble::scan_forest("bytes", exact));
    return {.refusal = "", .allocated = allocated - before};
  } catch (const cumlrkt::logic_error& e) {
    const std::size_t used = allocated - before;
    return {.refusal = e.what(), .allocated = used};
  }
}

void expect_usable(const std::string& bytes) {
  const std::unique_ptr<treelite::Model> model =
      ensemble::read_scanned_forest(bytes);
  static_cast<void>(ensemble::check_forest("model", *model));
  const std::vector<char> again = model->SerializeToBuffer();
  EXPECT_EQ(std::string(again.begin(), again.end()).substr(version_bytes),
            bytes.substr(version_bytes));
  static_cast<void>(nvforest::import_from_treelite_model(
      *model, nvforest::preferred_tree_layout));
}

void expect_refused_or_usable(const std::string& bytes) {
  const verdict v = scanned(bytes);
  if (v.refusal.empty()) {
    expect_usable(bytes);
  } else {
    EXPECT_LE(v.allocated, (2 * bytes.size()) + message_allowance);
    EXPECT_EQ(v.refusal.rfind("bytes: ", 0), 0) << v.refusal;
  }
}

TEST(ForestScan, AWellFormedForestIsUsableAndKeepsItsBytes) {
  for (const written_forest& f : samples()) {
    EXPECT_EQ(scanned(f.bytes).refusal, "");
    expect_usable(f.bytes);
  }
}

TEST(ForestScan, EveryPrefixIsRefused) {
  for (const written_forest& f : samples()) {
    for (std::size_t length = 0; length < f.bytes.size(); ++length) {
      const verdict v = scanned(f.bytes.substr(0, length));
      const std::string expected =
          length < version_bytes
              ? "bytes: not a Treelite model"
              : "bytes: ends at byte " + std::to_string(length) + ", inside ";
      EXPECT_EQ(v.refusal.rfind(expected, 0), 0) << length << ": " << v.refusal;
      EXPECT_LE(v.allocated, (2 * length) + message_allowance);
    }
  }
}

TEST(ForestScan, EveryHostileLengthIsRefused) {
  for (const written_forest& f : samples()) {
    for (const std::size_t at : f.counts) {
      uint64_t count = 0;
      std::memcpy(&count, f.bytes.data() + at, sizeof(count));
      for (const uint64_t hostile :
           {uint64_t{0}, count + 1, uint64_t{1} << 33, uint64_t{1} << 61,
            (uint64_t{1} << 63) + 1, ~uint64_t{0}}) {
        if (hostile != count) {
          std::string bytes = f.bytes;
          std::memcpy(bytes.data() + at, &hostile, sizeof(hostile));
          EXPECT_NE(scanned(bytes).refusal, "") << at << " " << hostile;
          expect_refused_or_usable(bytes);
        }
      }
    }
  }
}

template <typename Value>
void change_every_byte(Value value) {
  for (const written_forest& f : samples()) {
    for (std::size_t at = 0; at < f.bytes.size(); ++at) {
      const int changed = value();
      std::string bytes = f.bytes;
      bytes[at] = static_cast<char>(changed);
      SCOPED_TRACE(std::to_string(at) + " <- " + std::to_string(changed));
      expect_refused_or_usable(bytes);
    }
  }
}

TEST(ForestScan, AByteClearedIsRefusedOrLeavesAUsableForest) {
  change_every_byte([] { return 0; });
}

TEST(ForestScan, AByteFilledIsRefusedOrLeavesAUsableForest) {
  change_every_byte([] { return every_bit; });
}

TEST(ForestScan, AByteChangedAtRandomIsRefusedOrLeavesAUsableForest) {
  constexpr int seed = 197;
  std::mt19937 random(seed);
  std::uniform_int_distribution<int> any_byte(0, every_bit);
  change_every_byte([&] { return any_byte(random); });
}

TEST(ForestScan, EveryRewiredChildIsRefused) {
  const forest_spec<double> whole = regressor();
  const auto n_nodes = static_cast<int32_t>(whole.trees[0].size());
  for (std::size_t node = 0; node < whole.trees[0].size(); ++node) {
    for (int32_t child = -2; child <= n_nodes; ++child) {
      for (const auto side :
           {&node_spec<double>::left, &node_spec<double>::right}) {
        forest_spec<double> rewired = whole;
        int32_t& wire = rewired.trees[0][node].*side;
        if (wire != child) {
          wire = child;
          EXPECT_NE(scanned(write_forest(rewired).bytes).refusal, "")
              << node << " -> " << child;
        }
      }
    }
  }
}

TEST(ForestScan, NodesOffTheRootsPathAreRefused) {
  forest_spec<double> spec = regressor();
  spec.trees[1].push_back(leaf(1.0));
  EXPECT_EQ(scanned(write_forest(spec).bytes).refusal,
            "bytes: tree 1, node 3: no path from the root reaches it");
  spec = regressor();
  const auto first = static_cast<int32_t>(spec.trees[1].size());
  spec.trees[1].push_back(split(0, Operator::kLT, 1.0, first + 1, first + 2));
  spec.trees[1].push_back(leaf(1.0));
  spec.trees[1].push_back(split(0, Operator::kLT, 1.0, first, first + 1));
  EXPECT_EQ(scanned(write_forest(spec).bytes).refusal,
            "bytes: tree 1, node 3: no path from the root reaches it");
}

TEST(ForestScan, BytesAfterTheLastTreeAreRefused) {
  const std::string bytes = samples()[0].bytes;
  EXPECT_EQ(scanned(bytes + "abc").refusal,
            "bytes: 3 bytes follow the last tree");
  EXPECT_EQ(scanned(bytes + "a").refusal,
            "bytes: 1 byte follows the last tree");
}

forest_spec<float> categorical(
    const std::vector<std::vector<uint32_t>>& categories) {
  forest_spec<float> spec;
  for (const std::vector<uint32_t>& listed : categories) {
    spec.trees.push_back(
        {category_split<float>(0, listed, 1, 2), leaf(1.0F), leaf(float{2})});
  }
  return spec;
}

TEST(ForestScan, OnlyAForestThatListsNoCategoryIsRefusedForAnEmptyList) {
  EXPECT_EQ(scanned(write_forest(categorical({{}, {0}})).bytes).refusal, "");
  EXPECT_EQ(scanned(write_forest(categorical({{5}, {}})).bytes).refusal, "");
  EXPECT_EQ(scanned(write_forest(categorical({{}, {}})).bytes).refusal,
            "bytes: tree 0, node 0: its category list is empty, and no other "
            "split lists a category");
}

std::string bytes_splitting_at(Operator op, float threshold) {
  forest_spec<float> spec = categorical({{0}});
  spec.trees.push_back({split(0, Operator::kLE, 0.0F, 1, 2), leaf(1.0F),
                        split(0, op, threshold, 3, 4), leaf(float{2}),
                        leaf(float{3})});
  return write_forest(spec).bytes;
}

TEST(ForestScan, AnInfiniteThresholdIsAcceptedAndFoundInAnyTree) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  for (const Operator op :
       {Operator::kLT, Operator::kLE, Operator::kGT, Operator::kGE}) {
    const bool inclusive = op == Operator::kLE || op == Operator::kGT;
    for (const float threshold : {inf, -inf}) {
      const std::string bytes = bytes_splitting_at(op, threshold);
      ASSERT_EQ(scanned(bytes).refusal, "");
      EXPECT_EQ(
          ensemble::splits_at_infinity(*ensemble::read_scanned_forest(bytes)),
          inclusive && threshold > 0);
    }
  }
}

template <typename T>
std::string refusal_of_features(int32_t n) {
  forest_spec<T> spec;
  spec.n_features = n;
  spec.trees = {{leaf(T{1})}};
  return scanned(write_forest(spec).bytes).refusal;
}

TEST(ForestScan, ARowOfXHasAtMostTwoToTheThirtyOneBytes) {
  constexpr int32_t most32 = int32_t{1} << 29;
  constexpr int32_t most64 = int32_t{1} << 28;
  EXPECT_EQ(refusal_of_features<float>(most32), "");
  EXPECT_EQ(refusal_of_features<float>(most32 + 1),
            "bytes: expected 1 to 536870912 features, got 536870913");
  EXPECT_EQ(refusal_of_features<double>(most64), "");
  EXPECT_EQ(refusal_of_features<double>(most64 + 1),
            "bytes: expected 1 to 268435456 features, got 268435457");
}

TEST(ForestScan, CategoriesMayNeedOneGibibyteAndNoMore) {
  constexpr uint32_t largest = std::numeric_limits<int32_t>::max() - 1;
  std::vector<std::vector<uint32_t>> categories(4, {largest});
  EXPECT_EQ(scanned(write_forest(categorical(categories)).bytes).refusal, "");
  categories.push_back({0});
  EXPECT_EQ(scanned(write_forest(categorical(categories)).bytes).refusal,
            "bytes: tree 4, node 0: the forest's categories need more than 1 "
            "GiB; number them from 0");
}

int64_t footprint_of(const std::vector<uint32_t>& categories) {
  const std::string bytes = write_forest(categorical({categories})).bytes;
  return ensemble::footprint(*ensemble::read_scanned_forest(bytes),
                             ensemble::scan_forest("bytes", bytes));
}

TEST(ForestScan, AFootprintCountsTheCategoriesAndTheirBits) {
  constexpr uint32_t many = 100000;
  constexpr uint32_t word_bits = 32;
  std::vector<uint32_t> listed(many);
  std::iota(listed.begin(), listed.end(), 0);
  const int64_t least = footprint_of({0});
  EXPECT_EQ(footprint_of({many - 1}) - least, ((many - 1) / word_bits) * 4);
  EXPECT_EQ(footprint_of(listed) - footprint_of({many - 1}), (many - 1) * 4);
}

TEST(ForestScan, ASerializedForestCarriesTheHeadersTreeliteVersion) {
  std::string bytes = samples()[0].bytes;
  const std::array<int32_t, 3> older{4, 0, 0};
  std::memcpy(bytes.data(), older.data(), version_bytes);
  ASSERT_EQ(scanned(bytes).refusal, "");
  const std::vector<char> again =
      ensemble::read_scanned_forest(bytes)->SerializeToBuffer();
  std::array<int32_t, 3> version{};
  std::memcpy(version.data(), again.data(), version_bytes);
  EXPECT_EQ(version,
            (std::array<int32_t, 3>{TREELITE_VER_MAJOR, TREELITE_VER_MINOR,
                                    TREELITE_VER_PATCH}));
}

TEST(ForestScan, AModelThatTreeliteHoldsIsCheckedWithoutItsBytes) {
  const std::unique_ptr<treelite::Model> model =
      ensemble::read_scanned_forest(samples()[1].bytes);
  EXPECT_EQ(ensemble::check_forest("model", *model).n_trees, 2);
  model->num_feature = 1;
  try {
    static_cast<void>(ensemble::check_forest("model", *model));
    FAIL() << "accepted";
  } catch (const cumlrkt::logic_error& e) {
    EXPECT_STREQ(e.what(), "model: tree 0, node 0: feature 1 is not one of 1");
  }
}

}  // namespace
}  // namespace cumlrkt::test
