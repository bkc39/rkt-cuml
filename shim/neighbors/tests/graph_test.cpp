#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../src/knn_device.hpp"
#include "cumlrkt/neighbors.h"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t n = 6;
constexpr int64_t d = 2;
constexpr int32_t k = 2;

const std::vector<float>& points() {
  static const std::vector<float> x{0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 2.0F,
                                    5.0F, 5.0F, 6.0F, 5.0F, 5.0F, 7.0F};
  return x;
}

struct graph {
  int32_t count;
  std::vector<int32_t> dtypes;
  std::vector<int32_t> indptr;
  std::vector<int32_t> indices;
  std::vector<float> data;
};

struct matrices {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

matrices searched(const resources& res, const rr_view* x, const rr_view* q) {
  record out(res);
  EXPECT_EQ(cuml_neighbors_kneighbors(res.handle, x, q, &out.r, k,
                                      CUML_NEIGHBORS_METRIC_MANHATTAN, 0.0,
                                      CUML_NEIGHBORS_LAYOUT_MATRICES),
            RR_OK)
      << cuml_neighbors_last_error();
  return {out.read<float>(0), out.read<int64_t>(1)};
}

graph graphed(const resources& res, const rr_view* x, const rr_view* q,
              int32_t layout) {
  record out(res);
  EXPECT_EQ(
      cuml_neighbors_kneighbors(res.handle, x, q, &out.r, k,
                                CUML_NEIGHBORS_METRIC_MANHATTAN, 0.0, layout),
      RR_OK)
      << cuml_neighbors_last_error();
  return {
      out.r.count,
      {out.r.regions[0].dtype, out.r.regions[1].dtype, out.r.regions[2].dtype},
      out.read<int32_t>(0),
      out.read<int32_t>(1),
      out.read<float>(2)};
}

std::vector<int32_t> narrowed(const std::vector<int64_t>& wide) {
  return {wide.begin(), wide.end()};
}

void expect_graph(const graph& g, const matrices& m, int64_t rows,
                  bool weighted) {
  EXPECT_EQ(g.count, 3);
  EXPECT_EQ(g.dtypes, (std::vector<int32_t>{RR_DTYPE_INT32, RR_DTYPE_INT32,
                                            RR_DTYPE_FLOAT32}));
  std::vector<int32_t> starts;
  for (int64_t i = 0; i <= rows; ++i) {
    starts.push_back(static_cast<int32_t>(i * k));
  }
  EXPECT_EQ(g.indptr, starts);
  EXPECT_EQ(g.indices, narrowed(m.indices));
  EXPECT_EQ(g.data, weighted ? m.distances
                             : std::vector<float>(m.distances.size(), 1.0F));
}

TEST(Graph, EachLayoutIsTheMatricesSearchInCsr) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, points(), {n, d});
  const filled<float> q(res, {0.1F, 0.4F, 5.2F, 5.4F, 5.0F, 7.0F}, {3, d});
  for (const rr_view* query :
       {q.view(), static_cast<const rr_view*>(nullptr)}) {
    const int64_t rows = query == nullptr ? n : 3;
    const matrices m = searched(res, x.view(), query);
    expect_graph(
        graphed(res, x.view(), query, CUML_NEIGHBORS_LAYOUT_CONNECTIVITY), m,
        rows, false);
    expect_graph(graphed(res, x.view(), query, CUML_NEIGHBORS_LAYOUT_DISTANCE),
                 m, rows, true);
  }
}

TEST(Graph, AZeroDistanceIsStored) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, points(), {n, d});
  const filled<float> q(res, {5.0F, 7.0F}, {1, d});
  const graph g =
      graphed(res, x.view(), q.view(), CUML_NEIGHBORS_LAYOUT_DISTANCE);
  EXPECT_EQ(g.indptr, (std::vector<int32_t>{0, k}));
  EXPECT_EQ(g.indices.front(), 5);
  EXPECT_EQ(g.data.front(), 0.0F);
}

TEST(Graph, AnUnknownLayoutIsRefusedBeforeAnything) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, points(), {n, d});
  for (const int32_t layout : {-1, 3}) {
    record out(res);
    EXPECT_EQ(outcome(cuml_neighbors_kneighbors(res.handle, x.view(), nullptr,
                                                &out.r, k, -7, 0.0, layout)),
              "layout: expected 0 (matrices), 1 (connectivity) or 2 "
              "(distance), got " +
                  std::to_string(layout));
    expect_untouched(out);
  }
}

std::string narrowing(const std::vector<int64_t>& host, int64_t rows) {
  const std::vector<float> distances(host.size(), 0.5F);
  const auto dd = on_device(distances);
  const auto di = on_device(host);
  try {
    const neighbors::graph_parts g = neighbors::graph_of(
        dd.data(), di.data(), rows, static_cast<int64_t>(host.size()) / rows, 4,
        true, rmm::cuda_stream_default);
    const std::vector<int32_t> got =
        read_back(g.indices.data(), g.indices.size());
    return got == narrowed(host) ? "narrowed" : "changed";
  } catch (const std::exception& e) {
    return e.what();
  }
}

TEST(Graph, AnIndexOutsideTheFittedRowsIsRefusedBeforeNarrowing) {
  CUMLRKT_REQUIRE_GPU();
  EXPECT_EQ(narrowing({0, 1, 2, 3}, 2), "narrowed");
  EXPECT_EQ(narrowing({0, 4294967297, 2, 3}, 2),
            "the search returned index 4294967297 outside 0 to 3");
  EXPECT_EQ(narrowing({0, 1, 2, -4294967295}, 1),
            "the search returned index -4294967295 outside 0 to 3");
  EXPECT_EQ(narrowing({3, 4, 2, 1}, 4),
            "the search returned index 4 outside 0 to 3");
}

}  // namespace
}  // namespace cumlrkt::test
