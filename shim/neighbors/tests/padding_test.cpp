#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>
#include <vector>

#include "../src/knn_device.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

neighbors::padded_row padded(const std::vector<float>& d, int64_t m,
                             int64_t width) {
  const auto on = on_device(d);
  return neighbors::first_padded_row(on.data(), m, width,
                                     rmm::cuda_stream_default);
}

TEST(FirstPaddedRow, NamesTheFirstRowWithANonFiniteDistance) {
  CUMLRKT_REQUIRE_GPU();
  constexpr float inf = std::numeric_limits<float>::infinity();
  const neighbors::padded_row none =
      padded({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}, 2, 3);
  EXPECT_EQ(none.row, -1);
  const neighbors::padded_row second =
      padded({1.0F, 2.0F, 3.0F, 4.0F, inf, inf, 5.0F, inf, inf}, 3, 3);
  EXPECT_EQ(second.row, 1);
  EXPECT_EQ(second.held, 1);
  const neighbors::padded_row negative =
      padded({-inf, -inf, -inf, 1.0F, 2.0F, 3.0F}, 2, 3);
  EXPECT_EQ(negative.row, 0);
  EXPECT_EQ(negative.held, 0);
}

struct first_padding {
  int64_t row = -1;
  int64_t held = 0;
  float value = 0.0F;
};

first_padding raw_padding(const resources& res,
                          neighbors::neighbors_model& model, float* query,
                          int64_t m, int64_t k) {
  auto& handle = *static_cast<raft::handle_t*>(res.handle);
  rmm::device_uvector<float> distances(m * k, handle.get_stream());
  rmm::device_uvector<int64_t> indices(m * k, handle.get_stream());
  ML::approx_knn_search(handle, distances.data(), indices.data(),
                        model.ivf.get(), static_cast<int>(k), query,
                        static_cast<int>(m));
  handle.sync_stream();
  std::vector<float> host(static_cast<std::size_t>(m * k));
  EXPECT_EQ(cudaMemcpy(host.data(), distances.data(),
                       host.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int64_t i = 0; i < m; ++i) {
    first_padding found{.row = i};
    for (int64_t j = 0; j < k; ++j) {
      const float v = host[static_cast<std::size_t>((i * k) + j)];
      if (std::isfinite(v)) {
        ++found.held;
      } else {
        found.value = v;
      }
    }
    if (found.held < k) {
      return found;
    }
  }
  return {};
}

struct ivf_case {
  int32_t algorithm;
  int32_t metric;
};

void expect_padding_refused(const resources& res,
                            const matrix<float, int64_t>& x, ivf_case c) {
  constexpr int64_t k = 10;
  constexpr float inf = std::numeric_limits<float>::infinity();
  neighbors::index_options o =
      ivf_options(c.algorithm, static_cast<int32_t>(x.n), 1);
  o.metric = c.metric;
  auto model = neighbors::built_model(handle_of(res), x, o);
  const first_padding raw = raw_padding(res, *model, x.data, x.n, k);
  ASSERT_GE(raw.row, 0) << c.metric;
  EXPECT_EQ(raw.value,
            c.metric == CUML_NEIGHBORS_METRIC_INNER_PRODUCT ? -inf : inf)
      << c.metric;
  EXPECT_EQ(refusal_of([&] {
              static_cast<void>(neighbors::ivf_searched(handle_of(res), *model,
                                                        x.data, x.n, k, "X"));
            }),
            std::format("X: row {}: the probed lists hold {} rows, fewer than "
                        "10; raise #:nprobe or lower #:nlist",
                        raw.row, raw.held))
      << c.metric;
}

TEST(IvfPadding, ARowTheProbedListsCannotFillIsRefusedUnderEveryMetric) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 64;
  constexpr int64_t d = 4;
  auto x = on_device(lcg_rows(n, d, 3U));
  for (const int32_t algorithm :
       {CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_ALGORITHM_IVFPQ}) {
    for (const int32_t metric :
         {CUML_NEIGHBORS_METRIC_EUCLIDEAN, CUML_NEIGHBORS_METRIC_SQEUCLIDEAN,
          CUML_NEIGHBORS_METRIC_COSINE, CUML_NEIGHBORS_METRIC_INNER_PRODUCT}) {
      expect_padding_refused(res, {x.data(), n, d}, {algorithm, metric});
    }
  }
}

}  // namespace
}  // namespace cumlrkt::test
