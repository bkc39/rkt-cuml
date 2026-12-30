#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <format>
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

struct least_row {
  int32_t n_bits;
  int32_t nlist;
  int64_t n;
  int64_t least;
};

constexpr std::array<least_row, 14> least_rows{{{4, 8, 31, 32},
                                                {4, 8, 32, 0},
                                                {5, 8, 63, 64},
                                                {5, 8, 64, 0},
                                                {8, 8, 511, 512},
                                                {8, 8, 512, 0},
                                                {8, 128, 511, 512},
                                                {8, 128, 512, 0},
                                                {8, 129, 255, 256},
                                                {8, 129, 256, 0},
                                                {8, 129, 257, 0},
                                                {8, 129, 258, 512},
                                                {8, 129, 511, 512},
                                                {8, 129, 512, 0}}};

TEST(IvfPqRows, TooFewForTheCodebooksIsRefusedBeforeTheBuild) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int32_t d = 8;
  for (const least_row& row : least_rows) {
    auto x = on_device(lcg_rows(row.n, d, seed));
    neighbors::index_options o =
        ivf_options(CUML_NEIGHBORS_ALGORITHM_IVFPQ, row.nlist, 1);
    o.pq_dim = d;
    o.n_bits = row.n_bits;
    const std::string refused = std::format(
        "algorithm 'ivfpq: X: expected at least {} rows for n-bits {} and "
        "nlist {}, got {}",
        row.least, row.n_bits, row.nlist, row.n);
    EXPECT_EQ(refusal_of([&] {
                static_cast<void>(neighbors::built_model(
                    handle_of(res), {x.data(), row.n, d}, o));
              }),
              row.least == 0 ? "accepted" : refused);
  }
}

}  // namespace
}  // namespace cumlrkt::test
