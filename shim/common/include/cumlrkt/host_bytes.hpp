#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cumlrkt/common.hpp"

namespace cumlrkt {

inline constexpr int64_t most_bytes_per_copy = int64_t{4} << 20;

struct host_bytes {
  std::shared_ptr<char[]> data;
  std::size_t length = 0;
};

namespace detail {

// A ticket is never issued twice, so a job that outlives its bytes' owner
// finds nothing rather than another caller's bytes.
struct host_bytes_registry {
  std::mutex lock;
  std::unordered_map<uint64_t, host_bytes> held;
  uint64_t issued = 0;
};

inline host_bytes_registry& host_registry() noexcept {
  return never_destroyed<host_bytes_registry>();
}

inline host_bytes& registered_bytes(host_bytes_registry& r, uint64_t ticket,
                                    const char* name) {
  const auto found = r.held.find(ticket);
  if (found == r.held.end()) {
    throw logic_error(std::string(name) +
                      ": expected live host bytes, got released ones");
  }
  return found->second;
}

}  // namespace detail

inline host_bytes uninitialized_host_bytes(int64_t length) {
  if (length < 0) {
    throw logic_error(
        std::format("length: expected at least 0, got {}", length));
  }
  const auto n = static_cast<std::size_t>(length);
  return {.data = std::shared_ptr<char[]>(new char[n]), .length = n};
}

inline host_bytes adopted_host_bytes(std::vector<char>&& bytes) {
  const auto owner = std::make_shared<std::vector<char>>(std::move(bytes));
  return {.data = std::shared_ptr<char[]>(owner, owner->data()),
          .length = owner->size()};
}

inline uint64_t hold_host_bytes(host_bytes&& bytes) {
  detail::host_bytes_registry& r = detail::host_registry();
  const std::lock_guard<std::mutex> locked{r.lock};
  r.held.emplace(r.issued + 1, std::move(bytes));
  return ++r.issued;
}

inline host_bytes held_host_bytes(uint64_t ticket, const char* name) {
  detail::host_bytes_registry& r = detail::host_registry();
  const std::lock_guard<std::mutex> locked{r.lock};
  return detail::registered_bytes(r, ticket, name);
}

inline void replace_host_bytes(uint64_t ticket, const char* name,
                               host_bytes&& bytes) {
  detail::host_bytes_registry& r = detail::host_registry();
  const std::lock_guard<std::mutex> locked{r.lock};
  std::swap(detail::registered_bytes(r, ticket, name), bytes);
}

inline void drop_host_bytes(uint64_t ticket) {
  detail::host_bytes_registry& r = detail::host_registry();
  host_bytes dropped;
  const std::lock_guard<std::mutex> locked{r.lock};
  if (const auto found = r.held.find(ticket); found != r.held.end()) {
    std::swap(found->second, dropped);
    r.held.erase(found);
  }
}

inline char* host_bytes_range(const host_bytes& bytes, int64_t offset,
                              int64_t n) {
  if (n < 0 || n > most_bytes_per_copy) {
    throw logic_error(std::format("n: expected 0 to {} bytes, got {}",
                                  most_bytes_per_copy, n));
  }
  if (offset < 0 || static_cast<uint64_t>(offset) > bytes.length ||
      static_cast<uint64_t>(n) > bytes.length - static_cast<uint64_t>(offset)) {
    throw logic_error(std::format("offset: {} bytes at {} do not fit in {}", n,
                                  offset, bytes.length));
  }
  return bytes.data.get() + offset;
}

}  // namespace cumlrkt
