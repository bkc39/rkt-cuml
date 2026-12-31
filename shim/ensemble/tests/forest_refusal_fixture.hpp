#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "raftrkt/core.h"

namespace cumlrkt::test {

template <typename Call>
struct refusal {
  const char* name;
  std::function<void(Call&)> spoil;
  std::string message;
};

template <typename Call>
void expect_a_logic_error(Call& call, const std::string& message) {
  EXPECT_EQ(call.run(), message);
  EXPECT_EQ(call.kind, RR_ERROR_LOGIC);
  EXPECT_EQ(call.model.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(call.importances.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(call.oob.state, RR_DEPOSIT_OPEN);
}

template <typename Call>
void expect_a_refusal(const resources& res, const refusal<Call>& row) {
  Call call(res, {});
  row.spoil(call);
  expect_a_logic_error(call, row.message);
}

// Each is a logic error with this message, and the next fit works.
template <typename Call>
void expect_every_refusal(const std::vector<refusal<Call>>& table) {
  const resources res;
  for (const refusal<Call>& row : table) {
    SCOPED_TRACE(row.name);
    expect_a_refusal(res, row);
  }
  Call call(res, {});
  EXPECT_EQ(call.run(), "accepted");
}

template <typename T>
void expect_refusals(const std::vector<refusal<fit_call<T>>>& table) {
  expect_every_refusal(table);
}

template <typename T, typename V>
std::vector<V> but(std::vector<V> values, std::size_t at, T value) {
  values.at(at) = static_cast<V>(value);
  return values;
}

}  // namespace cumlrkt::test
