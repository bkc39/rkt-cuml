#pragma once

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::test {

class answer {
 public:
  explicit answer(const resources& res) {
    out_.handle = res.handle;
    out_.state = RR_DEPOSIT_OPEN;
  }
  ~answer() {
    if (out_.state == RR_DEPOSIT_FILLED) {
      out_.release(out_.owner);
    }
  }
  answer(const answer&) = delete;
  answer& operator=(const answer&) = delete;
  answer(answer&&) = delete;
  answer& operator=(answer&&) = delete;

  rr_deposit* out() {
    return &out_;
  }
  [[nodiscard]] std::vector<int64_t> shape() const {
    const rr_view& region = out_.regions[0];
    return {region.shape, region.shape + region.rank};
  }
  template <typename V>
  [[nodiscard]] std::vector<V> values() const {
    const rr_view& region = out_.regions[0];
    EXPECT_EQ(region.dtype, raftrkt::dtype_code<V>);
    int64_t count = 1;
    for (const int64_t extent : shape()) {
      count *= extent;
    }
    std::vector<V> host(static_cast<std::size_t>(count));
    EXPECT_EQ(cudaMemcpy(host.data(), region.data, host.size() * sizeof(V),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

 private:
  rr_deposit out_{};
};

// A fitted forest and what it says of rows.
template <typename T>
class classified {
 public:
  classified(const resources& res, fit_call<T>& call) : res_(res), call_(call) {
    EXPECT_EQ(call.run(), "accepted");
  }

  std::string ask(int32_t mode, const rr_view* classes, answer& into) {
    return ask(call_.x, mode, classes, into.out());
  }
  std::string ask(const rr_view& x, int32_t mode, const rr_view* classes,
                  rr_deposit* into) {
    return outcome(cuml_ensemble_forest_classify(
        res_.handle, call_.model.regions, &x, classes, mode, into));
  }
  template <typename V>
  std::vector<V> answered(int32_t mode, const rr_view* classes = nullptr) {
    answer into(res_);
    EXPECT_EQ(ask(mode, classes, into), "accepted");
    return into.values<V>();
  }
  std::vector<T> predicted() {
    answer into(res_);
    EXPECT_EQ(outcome(cuml_ensemble_forest_predict(
                  res_.handle, call_.model.regions, &call_.x, into.out(),
                  CUML_ENSEMBLE_OUTPUT_VALUE)),
              "accepted");
    return into.values<T>();
  }

 private:
  const resources& res_;
  fit_call<T>& call_;
};

template <typename T>
std::vector<int32_t> first_maxima(const std::vector<T>& shares, int32_t k) {
  std::vector<int32_t> codes;
  codes.reserve(shares.size() / static_cast<std::size_t>(k));
  for (auto row = shares.begin(); row != shares.end(); row += k) {
    codes.push_back(static_cast<int32_t>(std::max_element(row, row + k) - row));
  }
  return codes;
}

}  // namespace cumlrkt::test
