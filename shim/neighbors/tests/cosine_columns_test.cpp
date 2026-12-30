#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "cumlrkt/model.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

struct columns_row {
  int32_t algorithm;
  int32_t metric;
  int64_t d;
  std::string outcome;
};

constexpr uint32_t seed = 11U;

std::vector<columns_row> columns_rows() {
  return {{CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_METRIC_COSINE, 1,
           "metric 'cosine: algorithm 'ivfflat: X: expected at least 2 "
           "columns, got 1"},
          {CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_METRIC_COSINE, 2,
           "accepted"},
          {CUML_NEIGHBORS_ALGORITHM_IVFPQ, CUML_NEIGHBORS_METRIC_COSINE, 1,
           "accepted"},
          {CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_METRIC_EUCLIDEAN, 1,
           "accepted"},
          {CUML_NEIGHBORS_ALGORITHM_IVFFLAT,
           CUML_NEIGHBORS_METRIC_INNER_PRODUCT, 1, "accepted"}};
}

TEST(IvfFlatCosine, OneColumnIsRefusedBeforeTheBuild) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 512;
  constexpr int32_t nlist = 4;
  for (const columns_row& row : columns_rows()) {
    auto x = on_device(lcg_rows(n, row.d, seed));
    neighbors::index_options o = ivf_options(row.algorithm, nlist, nlist);
    o.metric = row.metric;
    const std::size_t before = registered_models();
    EXPECT_EQ(refusal_of([&] {
                static_cast<void>(neighbors::built_model(
                    handle_of(res), {x.data(), n, row.d}, o));
              }),
              row.outcome)
        << row.algorithm << " " << row.metric << " " << row.d;
    EXPECT_EQ(registered_models(), before);
  }
}

}  // namespace
}  // namespace cumlrkt::test
