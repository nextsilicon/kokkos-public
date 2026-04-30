// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_ABORT_HPP
#define KOKKOS_NEXTSILICON_ABORT_HPP

#include <nextapi/intrinsics.h>
#include <cstdio>

namespace Kokkos {
namespace Impl {

[[noreturn]] inline void nextsilicon_abort(char const* msg) {
  // FIXME_NEXTSILICON Add nextapi to abort application from device

  // Since now we faithfully satisfy KOKKOS_IF_ON_DEVICE and KOKKOS_IF_ON_HOST
  // macros, nextsilicon_abort is called from parallel regions on host as well
  // (in training mode). Because of this we have to print the message (Kokkos
  // expects it).
  // FIXME_NEXTSILICON: We need to add printing from handed off code also.
  if (!__next_is_in_handed_off_code()) {
    std::fprintf(stderr, "%s", msg);
  }

  // Since now we faithfully satisfy KOKKOS_IF_ON_DEVICE and KOKKOS_IF_ON_HOST
  // macros, nextsilicon_abort is called in training mode also (on host) - but
  // from parallel region only. That makes it impossible to use infinite loop to
  // abort the application. Reverting to __builtin_trap() to avoid infinite
  // loop. TODO: consider using ::abort();
  __builtin_trap();
}

}  // namespace Impl
}  // namespace Kokkos

#endif
