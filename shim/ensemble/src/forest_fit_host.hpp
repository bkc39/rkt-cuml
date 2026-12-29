#pragma once

#include <cuml/tree/flatnode.h>
#include <treelite/tree.h>
#include <unistd.h>

#include <cstdint>
#include <cuml/tree/decisiontree.hpp>
#include <format>
#include <memory>

#include "forest_fit_footprint.hpp"
#include "forest_fit_trial.hpp"

namespace cumlrkt::ensemble {

struct host_forest {
  int64_t trees;
  int64_t outputs;
};

// What the host holds at least when cuML turns its forest into Treelite's
// (randomforest.cu): both of them, with a node and its values in every tree.
template <typename T, typename L>
int64_t least_host_bytes(const host_forest& f) {
  using tree = ML::DT::TreeMetaDataNode<T, L>;
  constexpr int64_t values_apart = sizeof(std::shared_ptr<tree>) +
                                   sizeof(tree) + sizeof(SparseTreeNode<T, L>) +
                                   sizeof(treelite::Tree<T, T>);
  return product(
      {f.trees, sum({values_apart, product({int64_t{sizeof(T)}, f.outputs})})});
}

inline int64_t host_memory() {
  return product({sysconf(_SC_PHYS_PAGES), sysconf(_SC_PAGE_SIZE)});
}

// Linux grants more than there is and then kills the process, so nothing here
// can wait for an allocation to fail.
template <typename T, typename L>
void require_host_room(const host_forest& f,
                       int64_t available = host_memory()) {
  const int64_t bytes = least_host_bytes<T, L>(f);
  if (bytes > available) {
    throw no_room(std::format(
        "needs at least {} of host memory for {}; lower #:n-estimators",
        printed_bytes(bytes), counted_as(f.trees, "tree", "trees")));
  }
}

}  // namespace cumlrkt::ensemble
