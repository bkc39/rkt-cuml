#include <gtest/gtest.h>

#include <exception>
#include <raft/core/handle.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "cumlrkt/support.hpp"
#include "index_fixture.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::test {
namespace {

using raftrkt::error_kind;

struct thrown_row {
  std::string text;
  error_kind kind;
};

std::vector<thrown_row> thrown_rows() {
  const std::string launch =
      "CUDA error encountered at: algorithm_launcher.cpp:50: ";
  return {
      {launch + "1 cudaErrorInvalidValue invalid argument", error_kind::cuda},
      {launch + "2 cudaErrorMemoryAllocation out of memory", error_kind::oom},
      {"nvJitLink error: cudaErrorMemoryAllocation", error_kind::generic},
      {"late CUDA error encountered at: x.cpp:1", error_kind::generic}};
}

TEST(CudaErrors, ALinkedKernelsPlainRuntimeErrorGetsItsKind) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const thrown_row& row : thrown_rows()) {
    std::string text = "nothing thrown";
    error_kind kind = error_kind::logic;
    try {
      in_device_scope(res.handle, {}, [&](const raft::handle_t&) {
        throw std::runtime_error(row.text);
      });
    } catch (const std::exception& e) {
      text = e.what();
      kind = raftrkt::classify(e);
    }
    EXPECT_EQ(text, row.text);
    EXPECT_EQ(kind, row.kind) << row.text;
  }
}

TEST(CudaErrors, ADerivedRuntimeErrorKeepsItsType) {
  const std::string text =
      "CUDA error encountered at: cudaErrorMemoryAllocation";
  EXPECT_THROW(with_cuda_errors([&] { throw std::range_error(text); }),
               std::range_error);
}

}  // namespace
}  // namespace cumlrkt::test
