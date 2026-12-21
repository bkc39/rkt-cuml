#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <raft/core/handle.hpp>
#include <string>
#include <vector>

#include "../src/approximate.hpp"
#include "cumlrkt/neighbors.h"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {

inline const raft::handle_t& handle_of(const resources& res) {
  return *static_cast<const raft::handle_t*>(res.handle);
}

inline std::vector<float> lcg_rows(int64_t n, int64_t d, uint32_t seed) {
  constexpr uint32_t multiplier = 1664525U;
  constexpr uint32_t increment = 1013904223U;
  constexpr float scale = 0x1p-32F;
  std::vector<float> x(static_cast<std::size_t>(n * d));
  uint32_t state = seed;
  for (float& v : x) {
    state = (multiplier * state) + increment;
    v = static_cast<float>(state) * scale;
  }
  return x;
}

inline neighbors::index_options ivf_options(int32_t algorithm, int32_t nlist,
                                            int32_t nprobe) {
  constexpr int32_t n_bits = 8;
  return {.algorithm = algorithm,
          .metric = CUML_NEIGHBORS_METRIC_EUCLIDEAN,
          .p = 0.0,
          .nlist = nlist,
          .nprobe = nprobe,
          .pq_dim = 0,
          .n_bits = n_bits};
}

inline std::string refusal_of(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "accepted";
}

}  // namespace cumlrkt::test
