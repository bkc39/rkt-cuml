#include "cumlrkt/host_bytes.hpp"

#include <cstdint>
#include <cstring>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "raftrkt/error.hpp"

namespace {

using cumlrkt::last_error_slot;
using raftrkt::require;
using raftrkt::translate_exceptions;

uint64_t ticket_of(const cuml_ensemble_bytes* bytes) {
  return reinterpret_cast<uint64_t>(bytes);
}

}  // namespace

extern "C" {

int cuml_ensemble_bytes_create(int64_t length, cuml_ensemble_bytes** out) {
  return translate_exceptions(last_error_slot(), [&] {
    cuml_ensemble_bytes*& into = *require(out, "out");
    const uint64_t ticket =
        cumlrkt::hold_host_bytes(cumlrkt::uninitialized_host_bytes(length));
    // NOLINTNEXTLINE(performance-no-int-to-ptr) -- a ticket, never read through
    into = reinterpret_cast<cuml_ensemble_bytes*>(ticket);
  });
}

int cuml_ensemble_bytes_write(cuml_ensemble_bytes* bytes, int64_t offset,
                              const void* from, int64_t n) {
  return translate_exceptions(last_error_slot(), [&] {
    const cumlrkt::host_bytes held =
        cumlrkt::held_host_bytes(ticket_of(bytes), "bytes");
    char* const into = cumlrkt::host_bytes_range(held, offset, n);
    if (n > 0) {
      std::memcpy(into, require(from, "from"), static_cast<std::size_t>(n));
    }
  });
}

int cuml_ensemble_bytes_length(const cuml_ensemble_bytes* bytes, int64_t* out) {
  return translate_exceptions(last_error_slot(), [&] {
    *require(out, "out") = static_cast<int64_t>(
        cumlrkt::held_host_bytes(ticket_of(bytes), "bytes").length);
  });
}

int cuml_ensemble_bytes_read(const cuml_ensemble_bytes* bytes, int64_t offset,
                             void* to, int64_t n) {
  return translate_exceptions(last_error_slot(), [&] {
    const cumlrkt::host_bytes held =
        cumlrkt::held_host_bytes(ticket_of(bytes), "bytes");
    const char* const from = cumlrkt::host_bytes_range(held, offset, n);
    if (n > 0) {
      std::memcpy(require(to, "to"), from, static_cast<std::size_t>(n));
    }
  });
}

int cuml_ensemble_bytes_free(cuml_ensemble_bytes* bytes) {
  return translate_exceptions(
      last_error_slot(), [&] { cumlrkt::drop_host_bytes(ticket_of(bytes)); });
}
}
