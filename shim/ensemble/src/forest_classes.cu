#include <cstdint>
#include <raft/core/handle.hpp>

#include "cumlrkt/device.cuh"
#include "forest_classes.hpp"
#include "forest_maximum.cuh"

namespace cumlrkt::ensemble {

namespace {

template <typename T, typename L>
struct label_of_row {
  const T* values;
  int64_t k;
  const L* classes;
  L* out;

  __device__ void operator()(int64_t i) const {
    const int64_t best = first_maximum(values + (i * k), k);
    out[i] = classes == nullptr ? static_cast<L>(best) : classes[best];
  }
};

template <typename T>
struct logarithm {
  T* values;

  __device__ void operator()(int64_t i) const {
    values[i] = log(values[i]);
  }
};

}  // namespace

template <typename T, typename L>
void label_rows(const raft::handle_t& handle, const T* values, int64_t n,
                int64_t k, const L* classes, L* out) {
  each(handle, n, label_of_row<T, L>{values, k, classes, out});
}

template <typename T>
void take_logarithms(const raft::handle_t& handle, T* values, int64_t count) {
  each(handle, count, logarithm<T>{values});
}

#define CUMLRKT_LABEL_ROWS(T, L)                                           \
  template void label_rows<T, L>(const raft::handle_t&, const T*, int64_t, \
                                 int64_t, const L*, L*);
#define CUMLRKT_CLASSES(T)       \
  CUMLRKT_LABEL_ROWS(T, int32_t) \
  CUMLRKT_LABEL_ROWS(T, int64_t) \
  CUMLRKT_LABEL_ROWS(T, float)   \
  CUMLRKT_LABEL_ROWS(T, double)  \
  template void take_logarithms<T>(const raft::handle_t&, T*, int64_t);

CUMLRKT_CLASSES(float)
CUMLRKT_CLASSES(double)

}  // namespace cumlrkt::ensemble
