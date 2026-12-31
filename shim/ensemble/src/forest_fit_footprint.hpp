#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <nvforest/infer_kind.hpp>
#include <string>
#include <utility>
#include <vector>

#include "cumlrkt/support.hpp"
#include "forest_limits.hpp"

namespace cumlrkt::ensemble {

// What a fit's memory depends on. rows are those a tree trains on; rows_held
// those its row buffer has room for.
struct forest_size {
  int64_t n;
  int64_t d;
  int64_t outputs;
  int64_t rows;
  int64_t rows_held;
  int64_t columns;
  int64_t bins;
  int64_t batch;
  int64_t streams;
  int64_t leaves;
  int64_t value_bytes;
  int64_t bin_bytes;
  bool weighted_draws;
  // Whether the fit grows from a copy of its targets.
  bool copied_targets = false;
  // The trees whose draws are marked, for the out-of-bag answers, or 0.
  int64_t marked_trees = 0;
  // Whether X is column-major.
  bool by_columns = false;
  // How many of X's values the shared memory of a block holds.
  int64_t shared_values = 0;
};

// What cuML adds up in each bin of each output (bins.cuh).
inline constexpr int64_t count_bytes = 8;
inline constexpr int64_t count_and_weight_bytes = 16;
inline constexpr int64_t target_sum_bytes = 16;
inline constexpr int64_t target_sum_and_weight_bytes = 24;

inline int64_t product(std::initializer_list<int64_t> factors) {
  int64_t all = 1;
  for (const int64_t f : factors) {
    if (__builtin_mul_overflow(all, f, &all)) {
      return std::numeric_limits<int64_t>::max();
    }
  }
  return all;
}

inline int64_t sum(std::initializer_list<int64_t> terms) {
  int64_t all = 0;
  for (const int64_t t : terms) {
    if (__builtin_add_overflow(all, t, &all)) {
      return std::numeric_limits<int64_t>::max();
    }
  }
  return all;
}

inline int64_t aligned(int64_t bytes) {
  constexpr int64_t alignment = 512;
  return bytes > std::numeric_limits<int64_t>::max() - alignment
             ? std::numeric_limits<int64_t>::max()
             : (bytes + alignment - 1) / alignment * alignment;
}

inline constexpr int64_t histogram_columns = 10;

// Of a block of a kernel that visits the rows of a batch.
inline constexpr int64_t threads = 128;

// The most nodes whose leaf values cuML computes at once.
inline int64_t leaf_batch(const forest_size& s) {
  constexpr int64_t most_leaf_batch = 100000;
  return std::min({most_leaf_batch, (2 * s.leaves) - 1,
                   product({histogram_columns, s.batch, s.bins})});
}

enum class memory : uint8_t { device, pinned };

inline constexpr int64_t on_handle = -1;

struct block {
  memory where;
  int64_t stream;
  int64_t bytes;
};

inline int64_t total(const std::vector<block>& blocks, memory where) {
  int64_t bytes = 0;
  for (const block& b : blocks) {
    if (b.where == where) {
      bytes = sum({bytes, b.bytes});
    }
  }
  return bytes;
}

// What finding the quantiles holds beside them (quantiles.cuh): a sample of X,
// its sorted copy and the sort's own. All of it is freed before a tree grows.
inline int64_t quantile_scratch(const forest_size& s) {
  constexpr int64_t copies = 3;
  constexpr int64_t rows_per_bin = 4;
  constexpr int64_t small_buffers = 2048;
  return sum({product({copies, s.value_bytes,
                       std::min(s.n, rows_per_bin * s.bins), s.d}),
              small_buffers});
}

// Thrust's while a tree grows, at the most: the row sampler copies from every
// row, and the partition scans a whole block of threads for the last rows of
// each node.
inline int64_t tree_scratch(const forest_size& s) {
  constexpr int64_t slots_per_byte = 4;
  constexpr int64_t least = int64_t{64} * 1024;
  const int64_t slots = sum({s.rows_held, product({threads, s.batch})});
  return (slots / slots_per_byte) + least;
}

// A byte for each row and tree.
inline int64_t marks(const forest_size& s) {
  return product({s.marked_trees, s.n});
}

// The rows that the out-of-bag answers read at once.
inline int64_t oob_batch(const forest_size& s) {
  const int64_t answers = product({s.marked_trees, s.outputs});
  return std::min(s.n, rows_at_once(std::max(answers, s.by_columns ? s.d : 1)));
}

// Answers too many for nvForest come from the leaves (predictor): their numbers
// as nvForest writes them, and as the shim reads them.
inline int64_t leaf_number_bytes(const forest_size& s, int64_t rows) {
  const row_width answers{.columns = s.d,
                          .outputs = product({s.marked_trees, s.outputs})};
  if (fits_shared_memory(nvforest::infer_kind::per_tree, answers,
                         s.shared_values)) {
    return 0;
  }
  constexpr int64_t number_bytes = sizeof(int32_t);
  return sum({aligned(product({s.value_bytes, rows, s.marked_trees})),
              aligned(product({number_bytes, rows, s.marked_trees}))});
}

// What follows the trees where their draws are marked: the answers of a batch
// beside the marks, then a regression's targets and answers without the rows
// that every tree drew. Only the finished forest tells the size of its table of
// leaves, which answers too many for nvForest need as well.
inline int64_t oob_bytes(const forest_size& s) {
  constexpr int64_t answer_bytes = 8;
  constexpr int64_t rows_per_byte = 4;
  constexpr int64_t small_buffers = int64_t{64} * 1024;
  if (s.marked_trees == 0) {
    return 0;
  }
  const int64_t rows = oob_batch(s);
  const int64_t batch =
      sum({aligned(marks(s)),
           aligned(s.by_columns ? s.value_bytes * rows * s.d : 0),
           aligned(product({s.value_bytes, rows, s.marked_trees, s.outputs})),
           leaf_number_bytes(s, rows)});
  const int64_t kept = sum({aligned(s.value_bytes * s.n),
                            aligned(answer_bytes * s.n), s.n / rows_per_byte});
  return sum({aligned(product({answer_bytes, s.n, s.outputs})),
              std::max(batch, kept), aligned(s.marked_trees),
              aligned(s.value_bytes * s.d), small_buffers});
}

// cuML 26.12's allocations (builder.cuh, randomforest.cuh, quantiles.cuh), in
// the order that it makes them, each rounded up to 512 bytes.
inline std::vector<block> fit_blocks(const forest_size& s) {
  constexpr int64_t mutex_bytes = 4;
  constexpr int64_t split_bytes = 64;
  constexpr int64_t work_item_bytes = 32;
  constexpr int64_t workload_bytes = 24;
  constexpr int64_t index_bytes = 8;
  constexpr int64_t range_bytes = 16;
  constexpr int64_t node_header_bytes = 24;

  const int64_t workload =
      aligned(product({workload_bytes, 1 + s.batch + (s.rows / threads)}));
  const int64_t splits = aligned(product({split_bytes, s.batch}));
  const int64_t work_items = aligned(product({work_item_bytes, s.batch}));
  const int64_t workspace =
      sum({aligned(product(
               {s.bin_bytes, histogram_columns, s.batch, s.bins, s.outputs})),
           aligned(product({mutex_bytes, s.batch})), splits, work_items,
           workload, aligned(product({index_bytes, s.batch, s.columns})),
           aligned(product({index_bytes, s.rows}))});
  const int64_t nodes = leaf_batch(s);

  std::vector<block> blocks;
  const auto add = [&](memory where, int64_t stream, int64_t bytes) {
    blocks.push_back({where, stream, aligned(bytes)});
  };
  const int64_t quantiles =
      sum({aligned(product({s.value_bytes, s.d, s.bins})),
           aligned(product({int64_t{sizeof(int32_t)}, s.d}))});
  const int64_t copy =
      s.copied_targets ? aligned(product({s.value_bytes, s.n})) : 0;
  if (s.copied_targets) {
    add(memory::device, on_handle, copy);
  }
  if (s.marked_trees > 0) {
    add(memory::device, on_handle, marks(s));
  }
  add(memory::device, on_handle, quantiles);
  if (s.weighted_draws) {
    add(memory::device, on_handle, product({index_bytes, s.n}));
  }
  for (int64_t stream = 0; stream < s.streams; ++stream) {
    add(memory::device, stream, product({index_bytes, s.rows_held}));
    if (s.weighted_draws) {
      add(memory::device, stream, product({index_bytes, s.rows}));
    }
    add(memory::device, stream, workspace);
    add(memory::pinned, stream, sum({workload, splits, work_items}));
    add(memory::device, stream,
        product({node_header_bytes + (2 * s.value_bytes), nodes}));
    add(memory::device, stream, product({range_bytes, nodes}));
    add(memory::device, stream, product({s.value_bytes, nodes, s.outputs}));
    add(memory::device, stream, tree_scratch(s));
  }
  const int64_t reused =
      total(blocks, memory::device) - quantiles - copy - aligned(marks(s));
  if (quantile_scratch(s) > reused) {
    add(memory::device, on_handle, quantile_scratch(s) - reused);
  }
  const int64_t grown = total(blocks, memory::device);
  if (oob_bytes(s) > grown) {
    add(memory::device, on_handle, oob_bytes(s) - grown);
  }
  return blocks;
}

inline std::string printed_bytes(int64_t bytes) {
  constexpr double step = 1024;
  constexpr double mib = step * step;
  const auto b = static_cast<double>(bytes);
  if (b >= mib * step) {
    return std::format("{:.1f} GiB", b / (mib * step));
  }
  return b >= mib ? std::format("{:.1f} MiB", b / mib)
                  : std::format("{:.1f} KiB", b / step);
}

inline std::string counted_as(int64_t count, const char* one,
                              const char* many) {
  return std::format("{} {}", count, count == 1 ? one : many);
}

inline std::string alternatives(std::vector<std::string> names) {
  if (names.size() > 1) {
    names.back() = "or " + names.back();
  }
  return joined(names, names.size() > 2 ? ", " : " ");
}

// Names only the options whose lowering lowers the total.
inline std::string remedies(const forest_size& s, memory where) {
  const int64_t bytes = total(fit_blocks(s), where);
  std::vector<std::string> names;
  const auto offer = [&](int64_t forest_size::* field, int64_t least,
                         std::string name) {
    forest_size lowered = s;
    lowered.*field = std::min(s.*field, least);
    if (total(fit_blocks(lowered), where) < bytes) {
      names.push_back(std::move(name));
    }
  };
  offer(&forest_size::streams, 1, "#:n-streams");
  offer(&forest_size::batch, 1,
        std::format("#:max-batch-size below {}", s.batch));
  offer(&forest_size::bins, 2, "#:n-bins");
  offer(&forest_size::marked_trees, 1, "#:n-estimators");
  std::string lower =
      names.empty() ? "" : "lower " + alternatives(std::move(names));
  forest_size unmarked = s;
  unmarked.marked_trees = 0;
  if (total(fit_blocks(unmarked), where) == bytes) {
    return lower;
  }
  return lower + (lower.empty() ? "" : ", or ") + "leave out #:oob-score";
}

inline std::string shortfall(const forest_size& s, memory where) {
  std::vector<std::string> counts;
  if (s.outputs != 1) {
    counts.push_back(std::format("{} classes", s.outputs));
  }
  counts.push_back(counted_as(s.bins, "bin", "bins"));
  if (s.marked_trees > 0 && where == memory::device) {
    counts.push_back("out-of-bag marks for " +
                     counted_as(s.marked_trees, "tree", "trees"));
  }
  const std::string last = counts.back();
  counts.pop_back();
  const std::string others = joined(counts, ", ");
  const std::string advice = remedies(s, where);
  return std::format(
      "needs about {} of {} memory for {}, batches of {}{}{} and {}{}{}",
      printed_bytes(total(fit_blocks(s), where)),
      where == memory::device ? "GPU" : "pinned host",
      counted_as(s.streams, "stream", "streams"),
      counted_as(s.batch, "node", "nodes"), others.empty() ? "" : ", ", others,
      last, advice.empty() ? "" : "; ", advice);
}

}  // namespace cumlrkt::ensemble
