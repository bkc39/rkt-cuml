#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

#include "../src/knn_device.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t rows = 4;
constexpr int64_t cols = 3;

std::vector<double> edges() {
  const double tie = 1.0 + 0x1p-24;
  const double odd_tie = 1.0 + 0x1p-23 + 0x1p-24;
  const std::vector<double> x{tie,
                              odd_tie,
                              -tie,
                              1e-40,
                              -1e-45,
                              0x1p-149,
                              0x1p-150,
                              0x1p-150 + 0x1p-200,
                              0.0,
                              -0.0,
                              3.4028234663852886e38,
                              0.1};
  return x;
}

template <typename T>
std::vector<uint32_t> narrowed_bits(const std::vector<T>& host, int64_t n,
                                    int64_t d, int64_t row_stride,
                                    int64_t col_stride) {
  const auto x = on_device(host);
  rmm::device_uvector<float> out(static_cast<std::size_t>(n * d),
                                 rmm::cuda_stream_default);
  neighbors::narrowed_rows(x.data(), n, d, row_stride, col_stride, out.data(),
                           rmm::cuda_stream_default);
  std::vector<uint32_t> bits;
  for (const float f : read_back(out.data(), out.size())) {
    bits.push_back(std::bit_cast<uint32_t>(f));
  }
  return bits;
}

std::vector<uint32_t> expected_bits(const std::vector<double>& row_major) {
  std::vector<uint32_t> bits;
  bits.reserve(row_major.size());
  for (const double v : row_major) {
    bits.push_back(std::bit_cast<uint32_t>(static_cast<float>(v)));
  }
  return bits;
}

TEST(Narrow, RowMajorIsStaticCastBitwiseWithSubnormalsAndSignedZeros) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<double> x = edges();
  EXPECT_EQ(narrowed_bits(x, rows, cols, cols, 1), expected_bits(x));
  EXPECT_NE(std::bit_cast<uint32_t>(static_cast<float>(1e-40)), 0U);
  EXPECT_EQ(std::bit_cast<uint32_t>(static_cast<float>(-0.0)), 0x80000000U);
}

TEST(Narrow, ColumnMajorAndStridedViewsNarrowAsRowMajor) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<double> x = edges();
  std::vector<double> columns(x.size());
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      columns[(j * rows) + i] = x[(i * cols) + j];
    }
  }
  EXPECT_EQ(narrowed_bits(columns, rows, cols, 1, rows), expected_bits(x));
  constexpr int64_t gap = 5;
  const double filler = 7.0;
  std::vector<double> padded(static_cast<std::size_t>(rows * gap * 2), filler);
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      padded[(i * gap) + (j * 2)] = x[(i * cols) + j];
    }
  }
  EXPECT_EQ(narrowed_bits(padded, rows, cols, gap, 2), expected_bits(x));
}

TEST(Narrow, Float32IsCopiedUnchanged) {
  CUMLRKT_REQUIRE_GPU();
  std::vector<float> x;
  for (const double v : edges()) {
    x.push_back(static_cast<float>(v));
  }
  std::vector<uint32_t> want;
  want.reserve(x.size());
  for (const float f : x) {
    want.push_back(std::bit_cast<uint32_t>(f));
  }
  EXPECT_EQ(narrowed_bits(x, rows, cols, cols, 1), want);
}

}  // namespace
}  // namespace cumlrkt::test
