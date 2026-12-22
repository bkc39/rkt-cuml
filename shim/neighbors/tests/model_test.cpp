#include "cumlrkt/model.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t n = 400;
constexpr int64_t d = 2;
constexpr int32_t nlist = 8;
constexpr int32_t nprobe = 8;
constexpr int32_t n_bits = 8;

std::vector<int32_t> algorithms() {
  return {CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_ALGORITHM_IVFPQ,
          CUML_NEIGHBORS_ALGORITHM_RBC};
}

void expect_release_twice(const resources& res, float* x, int32_t algorithm) {
  const std::size_t before = registered_models();
  auto model = neighbors::built_model(handle_of(res), {x, n, d},
                                      ivf_options(algorithm, nlist, nprobe));
  EXPECT_EQ(registered_models(), before + 1);
  EXPECT_GT(model->opaque_bytes(), 0);
  EXPECT_TRUE(model->release());
  EXPECT_FALSE(model->release());
  model.reset();
  EXPECT_EQ(registered_models(), before);
}

TEST(NeighborsModel, AReleaseAndASecondReleaseLeaveTheRegistryAtItsBaseline) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  auto x = on_device(lcg_rows(n, d, 1U));
  for (const int32_t algorithm : algorithms()) {
    expect_release_twice(res, x.data(), algorithm);
  }
}

std::string closed_publish(const resources& res, const std::vector<float>& host,
                           int32_t algorithm) {
  record out(res);
  record model_out(res);
  out.r.state = RR_DEPOSIT_CLOSED;
  auto copy = std::make_unique<buffer<float>>(on_device(host));
  int64_t bytes = -1;
  const std::string refusal = refusal_of([&] {
    bytes = neighbors::publish_fit(handle_of(res), std::move(copy), n, d,
                                   ivf_options(algorithm, nlist, nprobe),
                                   {.out = &out.r, .model_out = &model_out.r});
  });
  EXPECT_EQ(bytes, -1);
  expect_untouched(model_out);
  return refusal;
}

void expect_closed_publish_frees(const resources& res,
                                 const std::vector<float>& host,
                                 int32_t algorithm) {
  const allocation_meter meter;
  const std::size_t before = registered_models();
  EXPECT_EQ(closed_publish(res, host, algorithm), "out: closed");
  EXPECT_EQ(registered_models(), before);
  EXPECT_GT(meter.peak(), 0);
  EXPECT_EQ(meter.current(), 0) << neighbors::kind_of(algorithm).name;
}

TEST(NeighborsModel, AThrowBetweenBuildAndPublishFreesTheIndex) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<float> host = lcg_rows(n, d, 2U);
  auto x = on_device(host);
  for (const int32_t algorithm : algorithms()) {
    static_cast<void>(
        neighbors::built_model(handle_of(res), {x.data(), n, d},
                               ivf_options(algorithm, nlist, nprobe)));
  }
  for (const int32_t algorithm : algorithms()) {
    expect_closed_publish_frees(res, host, algorithm);
  }
}

struct fitted {
  explicit fitted(const resources& res) : out(res), model(res) {}
  record out;
  record model;
  int64_t opaque_bytes = 0;
};

int fit(const resources& res, const rr_view* x, fitted& into, int32_t algorithm,
        int32_t metric = CUML_NEIGHBORS_METRIC_EUCLIDEAN) {
  return cuml_neighbors_fit(res.handle, x, &into.out.r, &into.model.r, metric,
                            0.0, algorithm, nlist, nprobe, 0, n_bits,
                            &into.opaque_bytes);
}

std::string searched(const resources& res, const rr_view* x,
                     const rr_view* model, int32_t algorithm,
                     int32_t metric = CUML_NEIGHBORS_METRIC_EUCLIDEAN,
                     int64_t k = 3) {
  record out(res);
  return outcome(cuml_neighbors_kneighbors(
      res.handle, x, model, nullptr, &out.r, static_cast<int32_t>(k), metric,
      0.0, CUML_NEIGHBORS_LAYOUT_MATRICES, algorithm));
}

TEST(NeighborsModel, TheCApiChecksTheModelAgainstTheResult) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, lcg_rows(n, d, 3U), {n, d});
  const filled<float> other(res, lcg_rows(n - 1, d, 4U), {n - 1, d});
  const filled<float> same_shape(res, lcg_rows(n, d, 3U), {n, d});
  fitted ivfflat(res);
  fitted rbc(res);
  ASSERT_EQ(fit(res, x.view(), ivfflat, CUML_NEIGHBORS_ALGORITHM_IVFFLAT),
            RR_OK)
      << cuml_neighbors_last_error();
  ASSERT_EQ(fit(res, x.view(), rbc, CUML_NEIGHBORS_ALGORITHM_RBC), RR_OK)
      << cuml_neighbors_last_error();
  EXPECT_GT(ivfflat.opaque_bytes, 0);
  const rr_view* fitted_x = &ivfflat.out.r.regions[0];
  const rr_view* anchor = &ivfflat.model.r.regions[0];
  const std::string fewer_rows =
      "result: expected the index's 400 rows of 2 columns, got 399 by 2";
  const std::vector<std::string> outcomes{
      searched(res, fitted_x, anchor, CUML_NEIGHBORS_ALGORITHM_IVFFLAT),
      searched(res, fitted_x, anchor, CUML_NEIGHBORS_ALGORITHM_BRUTE),
      searched(res, fitted_x, &rbc.model.r.regions[0],
               CUML_NEIGHBORS_ALGORITHM_IVFFLAT),
      searched(res, &rbc.out.r.regions[0], &rbc.model.r.regions[0],
               CUML_NEIGHBORS_ALGORITHM_RBC, CUML_NEIGHBORS_METRIC_EUCLIDEAN,
               neighbors::isqrt(n) + 1),
      searched(res, other.view(), anchor, CUML_NEIGHBORS_ALGORITHM_IVFFLAT),
      searched(res, fitted_x, anchor, CUML_NEIGHBORS_ALGORITHM_IVFFLAT,
               CUML_NEIGHBORS_METRIC_SQEUCLIDEAN),
      searched(res, same_shape.view(), anchor,
               CUML_NEIGHBORS_ALGORITHM_IVFFLAT),
      searched(res, &ivfflat.out.r.regions[0], &rbc.model.r.regions[0],
               CUML_NEIGHBORS_ALGORITHM_RBC),
      outcome(cuml_neighbors_model_release(res.handle, anchor)),
      outcome(cuml_neighbors_model_release(res.handle, anchor)),
      searched(res, fitted_x, anchor, CUML_NEIGHBORS_ALGORITHM_IVFFLAT)};
  EXPECT_EQ(outcomes,
            (std::vector<std::string>{
                "accepted",
                "model: expected none under brute force, got a model anchor",
                "model: expected a ivfflat model, got a rbc model", "accepted",
                fewer_rows, "result: expected the index's metric code 1, got 0",
                "result: expected the rows the index was built on, got other "
                "rows of 400 by 2",
                "result: expected the rows the index was built on, got other "
                "rows of 400 by 2",
                "accepted", "accepted",
                "model: expected a live model, got a released one"}));
}

TEST(NeighborsModel, AMetricTheIndexCannotServeIsRefusedBeforeTheBuild) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, lcg_rows(n, d, 5U), {n, d});
  const std::string ivf_metrics =
      "; expected 0 (sqeuclidean), 1 (euclidean), 2 (cosine) or 6 "
      "(inner-product)";
  const std::size_t before = registered_models();
  fitted flat(res);
  fitted pq(res);
  fitted rbc(res);
  EXPECT_EQ(outcome(fit(res, x.view(), flat, CUML_NEIGHBORS_ALGORITHM_IVFFLAT,
                        CUML_NEIGHBORS_METRIC_CORRELATION)),
            "metric: code 10 is not supported by ivfflat" + ivf_metrics);
  EXPECT_EQ(outcome(fit(res, x.view(), pq, CUML_NEIGHBORS_ALGORITHM_IVFPQ,
                        CUML_NEIGHBORS_METRIC_CORRELATION)),
            "metric: code 10 is not supported by ivfpq" + ivf_metrics);
  EXPECT_EQ(outcome(fit(res, x.view(), rbc, CUML_NEIGHBORS_ALGORITHM_RBC,
                        CUML_NEIGHBORS_METRIC_COSINE)),
            "metric: code 2 is not supported by rbc; expected 1 (euclidean) "
            "or 13 (haversine)");
  EXPECT_EQ(registered_models(), before);
  expect_untouched(flat.model);
  expect_untouched(pq.model);
  expect_untouched(rbc.model);
}

TEST(NeighborsModel, AnLpIndexIsCheckedForItsP) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr double index_p = 3.0;
  constexpr double other_p = 4.0;
  const neighbors::index_shape shape{n,
                                     d,
                                     CUML_NEIGHBORS_METRIC_MINKOWSKI,
                                     index_p,
                                     CUML_NEIGHBORS_ALGORITHM_IVFFLAT,
                                     nlist,
                                     0,
                                     n_bits,
                                     nullptr};
  const neighbors::neighbors_model lp(handle_of(res), shape,
                                      std::unique_ptr<ML::knnIndex>{});
  const matrix<float, int64_t> x{nullptr, n, d};
  EXPECT_EQ(refusal_of([&] {
              neighbors::require_model_matches(
                  lp, x, CUML_NEIGHBORS_METRIC_MINKOWSKI, index_p);
            }),
            "accepted");
  EXPECT_EQ(refusal_of([&] {
              neighbors::require_model_matches(
                  lp, x, CUML_NEIGHBORS_METRIC_MINKOWSKI, other_p);
            }),
            "result: expected the index's p 3, got 4");
}

}  // namespace
}  // namespace cumlrkt::test
