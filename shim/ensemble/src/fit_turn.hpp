#pragma once

#include <array>
#include <cstddef>
#include <mutex>

#include "forest_fit_trial.hpp"

namespace cumlrkt::ensemble {

// Its destructor is trivial, so a job may still wait on a mutex at exit.
struct fit_turn {
  std::mutex alone;
  // Guards the rest, for no longer than a trim.
  std::mutex trims;
  bool fitting = false;
  bool trim_due = false;
};

inline fit_turn& fit_turn_of(int device) {
  constexpr std::size_t most_devices = 64;
  static std::array<fit_turn, most_devices> turns;
  return turns.at(static_cast<std::size_t>(device) % most_devices);
}

// A device's one fit. From its trial to its region the fit counts on what
// raft's pool holds, so whoever would trim meanwhile leaves it to the fit's
// end.
class fitting {
 public:
  explicit fitting(int device)
      : turn_(fit_turn_of(device)), alone_(turn_.alone) {
    const std::lock_guard<std::mutex> trims(turn_.trims);
    turn_.fitting = true;
  }
  ~fitting() {
    const std::lock_guard<std::mutex> trims(turn_.trims);
    turn_.fitting = false;
    if (turn_.trim_due) {
      turn_.trim_due = false;
      static_cast<void>(try_trim());
    }
  }
  fitting(const fitting&) = delete;
  fitting& operator=(const fitting&) = delete;
  fitting(fitting&&) = delete;
  fitting& operator=(fitting&&) = delete;

 private:
  fit_turn& turn_;
  std::lock_guard<std::mutex> alone_;
};

inline void trim_outside_fits(int device) {
  fit_turn& turn = fit_turn_of(device);
  const std::lock_guard<std::mutex> trims(turn.trims);
  if (turn.fitting) {
    turn.trim_due = true;
  } else {
    trim_pool();
  }
}

}  // namespace cumlrkt::ensemble
