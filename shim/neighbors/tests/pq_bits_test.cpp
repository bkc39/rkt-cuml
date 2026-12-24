#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "cumlrkt/model.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

struct pq_row {
  int64_t d;
  int32_t pq_dim;
  int32_t n_bits;
  std::string outcome;
};

constexpr int32_t five = 5;
constexpr int32_t six = 6;
constexpr int32_t eight = 8;
constexpr int64_t sixteen = 16;
constexpr uint32_t seed = 7U;

std::vector<pq_row> pq_rows() {
  const std::string whole =
      "M: expected M times n-bits to be a multiple of 8, got ";
  return {{3, 0, five, whole + "2 (cuVS's choice for d = 3) times 5"},
          {3, 3, five, whole + "3 times 5"},
          {1, 0, six, whole + "1 (cuVS's choice for d = 1) times 6"},
          {1, 0, 4, whole + "1 (cuVS's choice for d = 1) times 4"},
          {4, 0, five, whole + "4 (cuVS's choice for d = 4) times 5"},
          {3, 0, 4, "accepted"},
          {sixteen, 0, five, "accepted"},
          {4, 0, six, "accepted"},
          {1, 0, eight, "accepted"},
          {3, 2, 4, "accepted"}};
}

TEST(IvfPqCodes, MTimesNBitsNotAWholeByteIsRefusedBeforeTheBuild) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 512;
  constexpr int32_t nlist = 4;
  for (const pq_row& row : pq_rows()) {
    auto x = on_device(lcg_rows(n, row.d, seed));
    neighbors::index_options o =
        ivf_options(CUML_NEIGHBORS_ALGORITHM_IVFPQ, nlist, nlist);
    o.pq_dim = row.pq_dim;
    o.n_bits = row.n_bits;
    const std::size_t before = registered_models();
    EXPECT_EQ(refusal_of([&] {
                static_cast<void>(neighbors::built_model(
                    handle_of(res), {x.data(), n, row.d}, o));
              }),
              row.outcome)
        << row.d << " " << row.pq_dim << " " << row.n_bits;
    EXPECT_EQ(registered_models(), before);
  }
}

}  // namespace
}  // namespace cumlrkt::test
