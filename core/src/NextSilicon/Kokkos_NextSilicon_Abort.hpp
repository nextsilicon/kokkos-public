// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_ABORT_HPP
#define KOKKOS_NEXTSILICON_ABORT_HPP

#include <nextapi/intrinsics.h>

namespace Kokkos {
namespace Impl {

extern "C" __attribute__((format(printf, 1, 2))) void ns_platform_utils_abort(
    char const* fmt, ...) noexcept;

[[noreturn]] void nextsilicon_host_abort(char const* const message);

__attribute__((always_inline)) inline void nextsilicon_device_abort(
    char const* const message) {
  // Use the NextSilicon platform utility to abort the program. Implementation
  // is currently not complete. It does not print the message, but it aborts
  // from device, and with this implementation, we are ready for the future when
  // the platform utility is complete. In addition __builtin_trap which was used
  // before makes parallel regions not projectable to grid.
  ns_platform_utils_abort("%s\n", message);
}

__attribute__((always_inline)) inline void nextsilicon_abort(
    char const* const message) {
  if (__next_is_in_handed_off_code()) {
    nextsilicon_device_abort(message);
  } else {
    nextsilicon_host_abort(message);
  }
}

}  // namespace Impl
}  // namespace Kokkos

#endif
