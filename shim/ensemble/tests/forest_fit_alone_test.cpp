#include <gtest/gtest.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda/stream>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_memory_fixture.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::test {
namespace {

bool waits_on_a_lock(pid_t thread) {
  std::ifstream in("/proc/self/task/" + std::to_string(thread) + "/syscall");
  int64_t call = 0;
  return (in >> call) && call == SYS_futex;
}

// Stops the first fit between its trial and its region until the second, which
// starts there, either holds its weights or waits on a lock.
class meeting {
 public:
  // After how many bytes the first fit's trial ends, and the second one's
  // weights.
  struct sizes {
    int64_t trial;
    std::size_t weights;
  };
  explicit meeting(const sizes& bytes)
      : trial_(bytes.trial), weights_(bytes.weights) {}

  watching calls() {
    return {.before = [this](std::size_t /*bytes*/) { before(); },
            .after = [this](std::size_t bytes) { after(bytes); },
            .freed = [this](std::size_t bytes,
                            cuda::stream_ref /*stream*/) { freed(bytes); }};
  }
  void start_second() {
    second_ = gettid();
    second_.notify_one();
    tried_.wait(false);
  }
  void first_is_done() {
    first_done_ = true;
    first_done_.notify_all();
  }
  [[nodiscard]] bool second_waited() const {
    return second_waited_;
  }

 private:
  [[nodiscard]] bool on_first() const {
    return std::this_thread::get_id() == first_;
  }
  void before() {
    if (on_first() && most_ >= trial_ && !tried_) {
      second_.wait(0);
      tried_ = true;
      tried_.notify_all();
      wait_for_second();
    }
  }
  void after(std::size_t bytes) {
    if (on_first()) {
      held_ += static_cast<int64_t>(bytes);
      most_ = std::max(most_, held_);
    } else if (bytes >= weights_) {
      second_holds_ = true;
      first_done_.wait(false);
    }
  }
  void freed(std::size_t bytes) {
    if (on_first()) {
      held_ -= static_cast<int64_t>(bytes);
    }
  }
  // A wait inside CUDA is short.
  void wait_for_second() {
    constexpr int most_looks = 10'000;
    constexpr int enough = 100;
    int waiting = 0;
    for (int look = 0; look < most_looks && !second_holds_; ++look) {
      waiting = waits_on_a_lock(second_) ? waiting + 1 : 0;
      if (waiting == enough) {
        second_waited_ = true;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  int64_t trial_;
  std::size_t weights_;
  std::thread::id first_ = std::this_thread::get_id();
  int64_t held_ = 0;
  int64_t most_ = 0;
  std::atomic<pid_t> second_ = 0;
  std::atomic<bool> tried_ = false;
  std::atomic<bool> second_holds_ = false;
  std::atomic<bool> second_waited_ = false;
  std::atomic<bool> first_done_ = false;
};

// The second fit's targets are codes or a regression's.
template <typename L>
[[noreturn]] void run_two_fits() {
  constexpr fit_shape histograms{
      .n = 2000, .d = 12, .k = 20, .learnable = false};
  constexpr fit_shape many_rows{.n = 4'000'000, .d = 1, .k = 2};
  constexpr std::size_t weights = many_rows.n * sizeof(double);
  constexpr int64_t spare = int64_t{64} * 1024;
  constexpr int32_t bins = 64;
  constexpr int32_t batch = 1000;
  const resources first_resources;
  const resources second_resources;
  fit_call<float> first(first_resources, histograms);
  first.options.n_bins = bins;
  first.options.max_batch_size = batch;
  first.options.n_streams = 1;
  fit_call<float, L> second(second_resources, many_rows);
  second.weigh(std::vector<float>(many_rows.n, 1));
  second.options.bootstrap = false;
  second.options.n_bins = 2;
  second.options.max_batch_size = 1;
  second.options.n_streams = 1;
  second.options.n_estimators = 1;

  const auto checked = first.checked();
  const int64_t trial = estimate(checked);
  const int64_t limit = trial + spare;
  const bool no_room_for_both =
      fitted_peak(first, checked) + static_cast<int64_t>(weights) > limit;

  meeting met({trial, weights});
  const capped cap(static_cast<std::size_t>(limit));
  const watched watch(met.calls());
  std::string of_second;
  std::thread other([&] {
    met.start_second();
    of_second = second.run();
  });
  const std::string of_first = first.run();
  met.first_is_done();
  other.join();
  std::cerr << "room for one: " << no_room_for_both
            << "; the second waited: " << met.second_waited()
            << "; the first: " << of_first << "; the second: " << of_second
            << '\n';
  _exit(0);
}

TEST(ForestFitAlone, TheForestIsPublishedUnderTheLock) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const fit_call<float> call(res, {});
  std::mutex& lock =
      ensemble::fit_turn_of(raftrkt::device_of(call.handle())).alone;
  const auto another_thread_gets_it = [&] {
    bool got = false;
    std::thread([&] {
      const std::unique_lock<std::mutex> tried(lock, std::try_to_lock);
      got = tried.owns_lock();
    }).join();
    return got;
  };
  std::vector<bool> got;
  ensemble::fit_alone(
      call.handle(), [&] { return call.checked(); },
      [&](ensemble::fitted<float>&& /*forest*/) {
        got.push_back(another_thread_gets_it());
      });
  got.push_back(another_thread_gets_it());
  EXPECT_EQ(got, (std::vector<bool>{false, true}));
}

constexpr const char* one_after_the_other =
    "room for one: 1; the second waited: 1; the first: accepted; the second: "
    "accepted";

// In a process of its own, as an allocation that fails in cuML's region ends
// it.
TEST(ForestFitAloneDeathTest, ASecondFitsChecksWaitForTheFirstFit) {
  CUMLRKT_REQUIRE_GPU();
  expect_in_a_child(run_two_fits<int32_t>, one_after_the_other);
}

TEST(ForestFitAloneDeathTest, ARegressorWaitsForAClassifier) {
  CUMLRKT_REQUIRE_GPU();
  expect_in_a_child(run_two_fits<float>, one_after_the_other);
}

}  // namespace
}  // namespace cumlrkt::test
