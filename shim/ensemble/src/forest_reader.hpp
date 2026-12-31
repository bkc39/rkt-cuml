#pragma once

#include <treelite/tree.h>

#include <cstddef>
#include <istream>
#include <memory>
#include <span>
#include <streambuf>

namespace cumlrkt::ensemble {

class span_buffer final : public std::streambuf {
 public:
  explicit span_buffer(std::span<const char> bytes) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    char* const from = const_cast<char*>(bytes.data());
    setg(from, from, from + bytes.size());
  }
};

// Only for bytes that scan_forest has accepted.
inline std::unique_ptr<treelite::Model> read_scanned_forest(
    std::span<const char> bytes) {
  span_buffer buffer(bytes);
  std::istream in(&buffer);
  in.exceptions(std::ios::failbit | std::ios::badbit);
  return treelite::Model::DeserializeFromStream(in);
}

}  // namespace cumlrkt::ensemble
