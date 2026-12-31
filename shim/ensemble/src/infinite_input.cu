#include <thrust/find.h>

#include <cstdint>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/exec_policy.hpp>

#include "infinite_input.hpp"

namespace cumlrkt::ensemble {

namespace {

template <typename T>
struct positive_infinity {
  __device__ bool operator()(T v) const {
    return isinf(v) && v > 0;
  }
};

}  // namespace

template <typename T>
int64_t first_positive_infinity(const raft::handle_t& handle, const T* x,
                                int64_t count) {
  const rmm::exec_policy policy(raft::resource::get_cuda_stream(handle));
  const int64_t i =
      thrust::find_if(policy, x, x + count, positive_infinity<T>{}) - x;
  return i == count ? -1 : i;
}

template int64_t first_positive_infinity<float>(const raft::handle_t&,
                                                const float*, int64_t);
template int64_t first_positive_infinity<double>(const raft::handle_t&,
                                                 const double*, int64_t);

}  // namespace cumlrkt::ensemble
