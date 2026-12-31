#include <gtest/gtest.h>
#include <treelite/c_api.h>

#include <cstddef>
#include <nvforest/exceptions.hpp>
#include <nvforest/treelite_importer.hpp>
#include <raft/core/error.hpp>
#include <string>
#include <utility>

#include "ensemble_fixture.hpp"

namespace cumlrkt::test {
namespace {

using classification = problem<float, int>;

template <typename Exception, typename Fn>
bool throws(Fn&& fn) {
  try {
    std::forward<Fn>(fn)();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

TEST(Refusal, BytesThatAreNoForestLeaveTheHandleNull) {
  const std::string junk(100, 'x');
  forest f;
  EXPECT_NE(
      TreeliteDeserializeModelFromBytes(junk.data(), junk.size(), f.out()), 0);
  EXPECT_EQ(f.get(), nullptr);
  EXPECT_STRNE(TreeliteGetLastError(), "");
}

TEST(Refusal, ATruncatedForestLeavesTheHandleNull) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  forest fitted;
  fit(handle, steps<classification>(), fitted);
  const std::string bytes = bytes_of(fitted);
  for (const std::size_t length :
       {std::size_t{0}, std::size_t{3}, bytes.size() / 2, bytes.size() - 1}) {
    forest cut;
    EXPECT_NE(
        TreeliteDeserializeModelFromBytes(bytes.data(), length, cut.out()), 0)
        << length << " of " << bytes.size() << " bytes";
    EXPECT_EQ(cut.get(), nullptr);
  }
}

TEST(Refusal, AFitLibcumlRefusesIsCaughtHereAndLeavesTheHandleNull) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  forest fitted;
  EXPECT_TRUE(throws<raft::exception>(
      [&] { fit(handle, steps<classification>(), fitted, 0); }));
  EXPECT_EQ(fitted.get(), nullptr);
}

TEST(Refusal, AForestNvforestCannotImportIsCaughtHere) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t handle = with_stream_pool(res);
  forest fitted;
  fit(handle, steps<classification>(), fitted);
  fitted.model().postprocessor = "nonesuch";
  EXPECT_TRUE(throws<nvforest::model_import_error>(
      [&] { (void)nvforest::import_from_treelite_handle(fitted.get()); }));
}

}  // namespace
}  // namespace cumlrkt::test
