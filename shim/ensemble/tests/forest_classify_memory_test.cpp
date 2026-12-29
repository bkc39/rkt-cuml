#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/support.hpp"
#include "ensemble_fixture.hpp"
#include "forest_classify_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_trial.hpp"
#include "forest_memory_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t columns = 4;

struct question {
  int64_t rows;
  int32_t classes;
};

// A forest and an X that it did not see.
template <typename T>
class asked {
 public:
  explicit asked(const question& q)
      : call_(res_, {.d = columns, .k = q.classes, .learnable = false}),
        forest_(res_, call_),
        x_(on_device(call_.handle(), drawn(q.rows))),
        view_(device_view(x_, {q.rows, columns})) {}

  template <typename V>
  std::vector<V> answered(int32_t mode) {
    answer into(res_);
    EXPECT_EQ(ask(mode, into), "accepted");
    return into.values<V>();
  }
  std::string ask(int32_t mode, answer& into) {
    return forest_.ask(view_, mode, nullptr, into.out());
  }
  std::string refusal(int32_t mode) {
    answer into(res_);
    return ask(mode, into);
  }
  // Puts the leaves on the device, where they stay with the forest.
  void prime() {
    static_cast<void>(
        forest_.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA));
  }
  [[nodiscard]] int64_t reserved_when_idle() const {
    settle(call_.handle());
    ensemble::trim_pool();
    return reserved();
  }

 private:
  static std::vector<T> drawn(int64_t n) {
    std::mt19937 random(2);
    constexpr uint32_t values = 97;
    constexpr T grid = 8;
    std::vector<T> x(static_cast<std::size_t>(n * columns));
    for (T& v : x) {
      v = static_cast<T>(random() % values) / grid;
    }
    return x;
  }

  resources res_;
  fit_call<T> call_;
  classified<T> forest_;
  rmm::device_uvector<T> x_;
  rr_view view_;
};

template <typename T>
class ForestClassifyMemory : public testing::Test {};
using floats = testing::Types<float, double>;
TYPED_TEST_SUITE(ForestClassifyMemory, floats);

// Several batches each, by nvForest for 3 classes and by leaves for 1,000.
TYPED_TEST(ForestClassifyMemory, LabelsTakeLessThanEveryShare) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  for (const question& q : {question{3'000'000, 3}, question{10'000, 1000}}) {
    SCOPED_TRACE(q.classes);
    asked<T> rows(q);
    const std::vector<int32_t> wanted = first_maxima(
        rows.template answered<T>(CUML_ENSEMBLE_CLASSIFY_PROBA), q.classes);
    const std::size_t shares =
        static_cast<std::size_t>(q.rows * q.classes) * sizeof(T);
    const capped cap(shares - 1);
    EXPECT_TRUE(rows.template answered<int32_t>(
                    CUML_ENSEMBLE_CLASSIFY_LABELS) == wanted);
  }
}

// Refuses a block that could hold a batch's shares, as a full GPU would, and
// leaves raft's pool in place for what follows.
class full_for_shares {
 public:
  explicit full_for_shares(std::size_t bytes)
      : pool_(rmm::mr::get_current_device_resource_ref()),
        watch_({.before =
                    [this, bytes](std::size_t asked_for) {
                      if (asked_for >= bytes) {
                        rmm::mr::set_current_device_resource(pool_);
                        throw rmm::out_of_memory("full");
                      }
                    },
                .after = [](std::size_t) {},
                .freed = [](std::size_t, cuda::stream_ref) {}}) {}

 private:
  device_resource pool_;
  watched watch_;
};

TYPED_TEST(ForestClassifyMemory, ARefusalGivesThePoolsMemoryBack) {
  CUMLRKT_REQUIRE_GPU();
  using T = TypeParam;
  constexpr question many{.rows = 200'000, .classes = 1000};
  asked<T> rows(many);
  rows.prime();
  for (const int32_t mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    const int64_t before = rows.reserved_when_idle();
    std::string refused;
    {
      const full_for_shares full(std::size_t{4'000'000} * sizeof(T));
      refused = rows.refusal(mode);
    }
    EXPECT_TRUE(refused.ends_with("full")) << refused;
    EXPECT_EQ(reserved(), before);
  }
}

}  // namespace
}  // namespace cumlrkt::test
