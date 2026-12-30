#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuda/stream>
#include <format>
#include <initializer_list>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "cumlrkt/common.hpp"
#include "cumlrkt/limits.hpp"
#include "cumlrkt/rows.hpp"
#include "raftrkt/array.h"
#include "raftrkt/error.hpp"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt {

template <typename T, typename Index = int>
struct matrix {
  T* data;
  Index n;
  Index d;
};

template <typename T, typename Index = int>
matrix<T, Index> rows_of(const rr_view* view, const char* name, int64_t rows,
                         int64_t cols) {
  rr_view v = *raftrkt::require(view, name);
  if (v.rank == 2 && (v.shape[0] == 0 || v.shape[1] == 0)) {
    v.strides[0] = 0;
    v.strides[1] = 0;
  }
  T* data = raftrkt::matrix_data<T, Index>(&v, name, raftrkt::layout::row_major,
                                           rows, cols);
  return {data, static_cast<Index>(v.shape[0]), static_cast<Index>(v.shape[1])};
}

inline void require_at_least(const std::string& what, int64_t got,
                             int64_t least) {
  if (got < least) {
    throw logic_error(what + ": expected at least " + std::to_string(least) +
                      ", got " + std::to_string(got));
  }
}

template <typename T = double>
std::string printed(std::type_identity_t<T> got) {
  if (std::isnan(got)) {
    return "nan";
  }
  if (got == 0) {
    return "0";
  }
  return std::format("{}", got);
}

template <std::integral I>
std::string printed(I got) {
  return std::format("{}", got);
}

inline std::string joined(const std::vector<std::string>& parts,
                          std::string_view separator) {
  std::string out;
  for (const std::string& part : parts) {
    out += out.empty() ? part : std::string(separator) + part;
  }
  return out;
}

template <typename T = double>
void require_positive(const char* what, double got) {
  if (!(static_cast<T>(got) > 0)) {
    throw logic_error(
        std::format("{}: expected greater than 0, got {}", what, printed(got)));
  }
}

inline void require_non_negative(const char* what, double got) {
  if (!(got >= 0)) {
    throw logic_error(
        std::format("{}: expected at least 0, got {}", what, printed(got)));
  }
}

inline void require_finite_non_negative(const char* what, double got) {
  if (!std::isfinite(got) || got < 0) {
    throw logic_error(
        std::format("{}: expected a finite value of at least 0, got {}", what,
                    printed(got)));
  }
}

inline void require_at_most(const char* what, int64_t got, int64_t most) {
  if (got > most) {
    throw logic_error(
        std::format("{}: expected at most {}, got {}", what, most, got));
  }
}

inline void require_float(const char* what, double got) {
  if (got > most_float) {
    throw logic_error(std::format("{}: expected at most {}, got {}", what,
                                  printed(most_float), printed(got)));
  }
}

inline void require_index(const char* name, int64_t rows, int64_t cols) {
  if (cols > 0 && rows > most_index / cols) {
    throw logic_error(std::format(
        "{}: {}x{} elements do not fit the index type", name, rows, cols));
  }
}

inline constexpr int64_t least_basis = 20;

inline void require_basis(int64_t n, int64_t nev, const char* subject,
                          const char* unit,
                          const char* vectors = "components") {
  const int64_t ncv = std::min(n - nev, std::max((2 * nev) + 1, least_basis));
  if (n * ncv > most_index) {
    throw logic_error(std::format(
        "{}: {} {} and {} {} need a {}x{} eigensolver basis, more than {} "
        "elements",
        subject, n, unit, nev, vectors, n, ncv, most_index));
  }
}

inline void require_lanczos_rows(int64_t n, int64_t nev, const char* subject,
                                 const char* unit, const std::string& text) {
  if (n < 2 * (nev + 1)) {
    throw logic_error(std::format("{}: {} at least {} {}, got {}", subject,
                                  text, 2 * (nev + 1), unit, n));
  }
}

inline cuda::stream_ref stream_of(const raft::handle_t& handle) {
  return raft::resource::get_cuda_stream(handle);
}

inline void settle(const raft::handle_t& handle) {
  raftrkt::cuda_check(cudaStreamSynchronize(stream_of(handle).get()),
                      "cudaStreamSynchronize");
}

template <typename T>
T read_one(const T* data, int64_t i, cuda::stream_ref stream) {
  T value{};
  raftrkt::cuda_check(cudaMemcpyAsync(&value, data + i, sizeof(T),
                                      cudaMemcpyDeviceToHost, stream.get()),
                      "cudaMemcpyAsync");
  raftrkt::cuda_check(cudaStreamSynchronize(stream.get()),
                      "cudaStreamSynchronize");
  return value;
}

template <typename T>
void require_bounded_rows(const char* name, const matrix<T, int64_t>& x,
                          cuda::stream_ref stream) {
  const double most = squared_norm_bound<T>;
  const auto [row, squared] = first_large_row(x.data, x.n, x.d, most, stream);
  if (row >= 0) {
    throw logic_error(
        std::format("{}: row {}: expected a squared norm of at most {}, got {}",
                    name, row, printed(most), printed(squared)));
  }
}

template <typename T, typename Index>
void require_finite(const char* name, const matrix<T, Index>& x,
                    cuda::stream_ref stream) {
  const int64_t i =
      first_non_finite(x.data, static_cast<int64_t>(x.n) * x.d, stream);
  if (i >= 0) {
    const T got = read_one(x.data, i, stream);
    throw logic_error(
        std::format("{}: row {}, column {}: expected a finite value, got {}",
                    name, i / x.d, i % x.d, printed(static_cast<double>(got))));
  }
}

template <typename T>
double require_magnitudes(const char* name, const matrix<T, int64_t>& x,
                          double most, cuda::stream_ref stream) {
  const double largest = largest_magnitude(x.data, x.n * x.d, stream);
  if (!(largest <= most)) {
    const int64_t i = first_large_element(x.data, x.n * x.d, most, stream);
    const T got = read_one(x.data, i, stream);
    throw logic_error(std::format(
        "{}: row {}, column {}: expected a magnitude of at most {}, got {}",
        name, i / x.d, i % x.d, printed(most), printed<T>(got)));
  }
  return largest;
}

template <typename T>
void require_unlike_first(const char* name, const T* x, int64_t n, int64_t d,
                          const char* why, cuda::stream_ref stream) {
  if (first_row_unlike_first(x, n, d, stream) < 0) {
    throw logic_error(std::format("{}: every row equals row 0; {}", name, why));
  }
}

template <typename T>
using buffer = rmm::device_uvector<T>;

template <typename T>
buffer<T> scratch(int64_t count, cuda::stream_ref stream) {
  return buffer<T>(static_cast<std::size_t>(count), stream);
}

inline void require_rows(int64_t n, const char* name = "X") {
  if (n > most_index) {
    throw logic_error(
        std::format("{}: {} rows do not fit the index type", name, n));
  }
}

inline void require_some(const char* name, const char* axis, int64_t extent,
                         int64_t least = 1) {
  if (extent < least) {
    throw logic_error(std::format("{}: expected at least {} {}{}, got {}", name,
                                  least, axis, least == 1 ? "" : "s", extent));
  }
}

// cuVS 26.12 launches its linked kernels through rtcx, whose RTCX_CUDA_TRY
// throws a CUDA error as a plain std::runtime_error (rtcx/macros.hpp,
// plans/upstream-bugs.md U-N31). raftrkt::classify gives an rmm::cuda_error the
// kind oom when its text names cudaErrorMemoryAllocation, else cuda.
template <typename Run>
void with_cuda_errors(Run&& run) {
  try {
    std::forward<Run>(run)();
  } catch (const std::runtime_error& e) {
    if (typeid(e) == typeid(std::runtime_error) &&
        std::string_view(e.what()).starts_with("CUDA error encountered at: ")) {
      throw rmm::cuda_error(e.what());
    }
    throw;
  }
}

template <typename Run>
void in_device_scope(
    void* handle,
    std::initializer_list<std::pair<const char*, const rr_view*>> views,
    Run&& run) {
  const raft::handle_t& h = raftrkt::handle_of(handle);
  const int device = raftrkt::device_of(h);
  const raftrkt::device_scope scope{device};
  raftrkt::require_on_device(device, views);
  raftrkt::sync_guard sync{raft::resource::get_cuda_stream(h)};
  with_cuda_errors([&] { run(h); });
  sync.finish();
}

template <typename Run>
int guarded(void* handle,
            std::initializer_list<std::pair<const char*, const rr_view*>> views,
            Run&& run) {
  return raftrkt::translate_exceptions(cumlrkt::last_error_slot(), [&] {
    in_device_scope(handle, views, std::forward<Run>(run));
  });
}

template <typename Fn>
void on_device(
    void* handle,
    std::initializer_list<std::pair<const char*, const rr_view*>> views,
    const rr_view* first, const char* first_name, Fn&& fn) {
  in_device_scope(handle, views, [&](const raft::handle_t& h) {
    cumlrkt::on_floats(first, first_name,
                       [&](auto tag) { fn(h, decltype(tag){}); });
  });
}

template <typename Fn>
void on_float32_device(
    void* handle,
    std::initializer_list<std::pair<const char*, const rr_view*>> views,
    const rr_view* first, const char* first_name, Fn&& fn) {
  in_device_scope(handle, views, [&](const raft::handle_t& h) {
    const rr_view& view = *raftrkt::require(first, first_name);
    if (view.dtype != RR_DTYPE_FLOAT32) {
      throw logic_error(std::string(first_name) + ": expected float32, got " +
                        raftrkt::dtype_name(view.dtype));
    }
    fn(h);
  });
}

}  // namespace cumlrkt

#define CUMLRKT_JOB(entry)                                                 \
  void entry##_job(void* args, size_t args_len, rr_job_outcome* outcome) { \
    raftrkt::run_job<&(entry)>(args, args_len, outcome,                    \
                               cumlrkt::last_error_slot());                \
  }
