#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t most_per_call = int64_t{4} << 20;

TEST(HostBytes, PiecesWrittenInAnyOrderAreReadBack) {
  const host_bytes held(6);
  EXPECT_EQ(cuml_ensemble_bytes_write(held.get(), 3, "def", 3), RR_OK);
  EXPECT_EQ(cuml_ensemble_bytes_write(held.get(), 0, "abc", 3), RR_OK);
  EXPECT_EQ(held.read(), "abcdef");
}

TEST(HostBytes, APieceOutsideTheBytesIsRefusedAndWritesNothing) {
  const host_bytes held(4);
  EXPECT_EQ(cuml_ensemble_bytes_write(held.get(), 0, "wxyz", 4), RR_OK);
  const auto refused = [&](int64_t offset, int64_t n, const char* why) {
    std::string piece(4, '!');
    EXPECT_EQ(
        outcome(cuml_ensemble_bytes_write(held.get(), offset, piece.data(), n)),
        why);
    EXPECT_EQ(
        outcome(cuml_ensemble_bytes_read(held.get(), offset, piece.data(), n)),
        why);
  };
  refused(3, 2, "offset: 2 bytes at 3 do not fit in 4");
  refused(-1, 1, "offset: 1 bytes at -1 do not fit in 4");
  refused(std::numeric_limits<int64_t>::max(), 2,
          "offset: 2 bytes at 9223372036854775807 do not fit in 4");
  refused(0, -1, "n: expected 0 to 4194304 bytes, got -1");
  refused(0, most_per_call + 1, "n: expected 0 to 4194304 bytes, got 4194305");
  EXPECT_EQ(held.read(), "wxyz");
}

TEST(HostBytes, FreedBytesAreRefusedAndTheirHandleIsNeverReused) {
  cuml_ensemble_bytes* first = nullptr;
  ASSERT_EQ(cuml_ensemble_bytes_create(1, &first), RR_OK);
  EXPECT_EQ(cuml_ensemble_bytes_free(first), RR_OK);
  EXPECT_EQ(cuml_ensemble_bytes_free(first), RR_OK);
  const host_bytes second(1);
  EXPECT_NE(second.get(), first);
  int64_t length = 0;
  EXPECT_EQ(outcome(cuml_ensemble_bytes_length(first, &length)),
            "bytes: expected live host bytes, got released ones");
}

TEST(HostBytes, AnImpossibleLengthIsRefused) {
  cuml_ensemble_bytes* out = nullptr;
  EXPECT_EQ(outcome(cuml_ensemble_bytes_create(-1, &out)),
            "length: expected at least 0, got -1");
  EXPECT_EQ(out, nullptr);
}

}  // namespace
}  // namespace cumlrkt::test
