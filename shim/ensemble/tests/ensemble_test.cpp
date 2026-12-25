#include "cumlrkt/ensemble.h"

#include <gtest/gtest.h>
#include <treelite/c_api.h>
#include <treelite/version.h>

#include <string>

#include "ensemble_fixture.hpp"
#include "raftrkt/c_api.h"

namespace cumlrkt::test {
namespace {

TEST(Abi, TheEnsembleShimAcceptsTheRaftItWasBuiltWith) {
  EXPECT_EQ(outcome(cuml_ensemble_check_abi(rr_abi())), "accepted");
  rr_abi_tag forged = *rr_abi();
  forged.raft_minor += 2;
  EXPECT_EQ(outcome(cuml_ensemble_check_abi(&forged)),
            "RAFT: built against 26.12.00, but libraftrkt has 26.14.00; "
            "build both against the same rapids package set");
  EXPECT_EQ(cuml_ensemble_last_error_kind(), RR_ERROR_LOGIC);
}

TEST(Version, TheEnsembleShimReportsTheRapidsReleaseOfItsRaft) {
  EXPECT_STREQ(cuml_ensemble_libcuml_version(), rr_version());
  EXPECT_EQ(std::string(cuml_ensemble_libcuml_version()), "26.12.00");
}

TEST(Version, TheLinkedTreeliteIsTheReleaseOfItsHeaders) {
  EXPECT_STREQ(TREELITE_VERSION, "TREELITE_VERSION_" TREELITE_VERSION_STR);
}

}  // namespace
}  // namespace cumlrkt::test
