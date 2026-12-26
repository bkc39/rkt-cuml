#pragma once

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <treelite/c_api.h>
#include <treelite/tree.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuml/ensemble/randomforest.hpp>
#include <memory>
#include <nvforest/treelite_importer.hpp>
#include <optional>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/device_uvector.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "raftrkt/c_api.h"

namespace cumlrkt::test {

inline std::string gpu_unavailable_reason() {
  int32_t count = 0;
  if (rr_device_count(&count) != RR_OK) {
    return std::string("no GPU: ") + rr_last_error();
  }
  return count == 0 ? "no GPU: no CUDA device" : "";
}

#define CUMLRKT_REQUIRE_GPU()                            \
  do {                                                   \
    const std::string cumlrkt_reason =                   \
        cumlrkt::test::gpu_unavailable_reason();         \
    if (!cumlrkt_reason.empty()) {                       \
      std::printf("SKIP: %s\n", cumlrkt_reason.c_str()); \
      GTEST_SKIP() << cumlrkt_reason;                    \
    }                                                    \
  } while (0)

inline std::string outcome(int status) {
  return status == RR_OK ? std::string("accepted")
                         : std::string(cuml_ensemble_last_error());
}

struct resources {
  resources() {
    EXPECT_EQ(rr_resources_create(0, &r), RR_OK) << rr_last_error();
    EXPECT_EQ(rr_resources_handle(r, &handle), RR_OK) << rr_last_error();
  }
  ~resources() {
    rr_resources_free(r);
  }
  resources(const resources&) = delete;
  resources& operator=(const resources&) = delete;
  resources(resources&&) = delete;
  resources& operator=(resources&&) = delete;
  rr_resources* r = nullptr;
  void* handle = nullptr;
};

class host_bytes {
 public:
  explicit host_bytes(int64_t length) {
    EXPECT_EQ(outcome(cuml_ensemble_bytes_create(length, &bytes_)), "accepted");
  }
  explicit host_bytes(const std::string& from)
      : host_bytes(static_cast<int64_t>(from.size())) {
    EXPECT_EQ(outcome(cuml_ensemble_bytes_write(
                  bytes_, 0, from.data(), static_cast<int64_t>(from.size()))),
              "accepted");
  }
  ~host_bytes() {
    cuml_ensemble_bytes_free(bytes_);
  }
  host_bytes(const host_bytes&) = delete;
  host_bytes& operator=(const host_bytes&) = delete;
  host_bytes(host_bytes&&) = delete;
  host_bytes& operator=(host_bytes&&) = delete;

  [[nodiscard]] cuml_ensemble_bytes* get() const {
    return bytes_;
  }
  [[nodiscard]] uint64_t ticket() const {
    return reinterpret_cast<uint64_t>(bytes_);
  }
  [[nodiscard]] std::string read() const {
    int64_t length = 0;
    EXPECT_EQ(outcome(cuml_ensemble_bytes_length(bytes_, &length)), "accepted");
    std::string into(static_cast<std::size_t>(length), '\0');
    EXPECT_EQ(outcome(cuml_ensemble_bytes_read(bytes_, 0, into.data(), length)),
              "accepted");
    return into;
  }

 private:
  cuml_ensemble_bytes* bytes_ = nullptr;
};

// libcuml grows trees in an OpenMP region that catches nothing, on streams of
// the handle's pool: without a pool the process ends in std::terminate.
inline raft::handle_t with_stream_pool(const resources& res) {
  raft::handle_t handle(*static_cast<const raft::handle_t*>(res.handle));
  raft::resource::set_cuda_stream_pool(
      handle, std::make_shared<rmm::cuda_stream_pool>(1));
  return handle;
}

class forest {
 public:
  forest() = default;
  ~forest() {
    reset();
  }
  forest(const forest&) = delete;
  forest& operator=(const forest&) = delete;
  forest(forest&&) = delete;
  forest& operator=(forest&&) = delete;

  void reset() {
    if (handle_ != nullptr) {
      EXPECT_EQ(TreeliteFreeModel(handle_), 0) << TreeliteGetLastError();
      handle_ = nullptr;
    }
  }
  [[nodiscard]] TreeliteModelHandle get() const {
    return handle_;
  }
  TreeliteModelHandle* out() {
    return &handle_;
  }
  [[nodiscard]] treelite::Model& model() const {
    return *static_cast<treelite::Model*>(handle_);
  }

 private:
  TreeliteModelHandle handle_ = nullptr;
};

inline std::string bytes_of(const forest& f) {
  const char* bytes = nullptr;
  std::size_t length = 0;
  EXPECT_EQ(TreeliteSerializeModelToBytes(f.get(), &bytes, &length), 0)
      << TreeliteGetLastError();
  return {bytes, length};
}

constexpr int n_rows = 256;
constexpr int n_cols = 4;
constexpr int n_trees = 3;
constexpr int n_groups = 3;

template <typename X, typename Y>
struct problem {
  using x_type = X;
  using y_type = Y;
  static constexpr bool classification = std::is_same_v<Y, int>;
  std::vector<X> x;
  std::vector<Y> y;
};

// Every column is a permutation of 0 .. 255, so each row can be told apart
// and a split on column 0 finds the target's steps.
template <typename Problem>
Problem steps() {
  constexpr int step = 16;
  constexpr double quarter = 0.25;
  Problem p;
  for (int i = 0; i < n_rows; ++i) {
    for (const int stride : {1, 37, 101, 203}) {
      p.x.push_back(
          static_cast<typename Problem::x_type>((i * stride) % n_rows));
    }
    const int group = (i / step) % n_groups;
    p.y.push_back(static_cast<typename Problem::y_type>(
        Problem::classification ? group : (group * quarter) - 1));
  }
  return p;
}

template <typename T>
rmm::device_uvector<T> on_device(const raft::handle_t& handle,
                                 const std::vector<T>& host) {
  rmm::device_uvector<T> device(host.size(),
                                raft::resource::get_cuda_stream(handle));
  EXPECT_EQ(cudaMemcpy(device.data(), host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return device;
}

template <typename T>
std::vector<T> on_host(const raft::handle_t& handle,
                       const rmm::device_uvector<T>& device) {
  handle.sync_stream();
  std::vector<T> host(device.size());
  EXPECT_EQ(cudaMemcpy(host.data(), device.data(), host.size() * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
}

template <typename Problem>
void fit(const raft::handle_t& handle, const Problem& p, forest& out,
         int trees = n_trees) {
  constexpr int max_depth = 16;
  constexpr int no_leaf_limit = -1;
  constexpr int bins = 256;
  constexpr int batch = 4096;
  auto x = on_device(handle, p.x);
  auto y = on_device(handle, p.y);
  std::vector<typename Problem::x_type> importances(n_cols);
  const ML::RF_params params = ML::set_rf_params(
      max_depth, no_leaf_limit, 1.0F, bins, 1, 2, 0.0F, false, trees, 1.0F, 0,
      Problem::classification ? ML::GINI : ML::MSE, 1, batch);
  if constexpr (Problem::classification) {
    ML::fit_treelite(handle, out.out(), x.data(), n_rows, n_cols, y.data(),
                     n_groups, params, nullptr, importances.data(),
                     rapids_logger::level_enum::warn, nullptr, true);
  } else {
    ML::fit_treelite(handle, out.out(), x.data(), n_rows, n_cols, y.data(),
                     params, nullptr, importances.data(),
                     rapids_logger::level_enum::warn, nullptr, true);
  }
}

template <typename T>
std::vector<T> predictions(const raft::handle_t& handle, const forest& f,
                           const std::vector<T>& x) {
  const cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto imported = nvforest::import_from_treelite_handle(
      f.get(), nvforest::tree_layout::depth_first, 0, std::nullopt,
      nvforest::device_type::gpu, 0, stream);
  EXPECT_EQ(imported.is_double_precision(), (std::is_same_v<T, double>));
  auto input = on_device(handle, x);
  rmm::device_uvector<T> output(n_rows * imported.num_outputs(),
                                raft::resource::get_cuda_stream(handle));
  imported.predict(stream, output.data(), input.data(), n_rows,
                   nvforest::device_type::gpu, nvforest::device_type::gpu);
  return on_host(handle, output);
}

}  // namespace cumlrkt::test
