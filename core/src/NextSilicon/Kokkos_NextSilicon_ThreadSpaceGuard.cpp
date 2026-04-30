// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>
#include <cassert>
#include <nextapi/intrinsics.h>

namespace Kokkos::Impl {

thread_local PageAlignedData<int32_t, true>
    NextSiliconThreadSpaceGuard::thread_is_on_device = 0;

NextSiliconThreadSpaceGuard::NextSiliconThreadSpaceGuard() noexcept {
  // Touching thread_local variables cannot be done on device.
  // We can always determine if we are actually handed off by calling
  // __next_is_in_handed_off_code.
  if (!__next_is_in_handed_off_code()) {
    thread_is_on_device += 1;
  }
}

NextSiliconThreadSpaceGuard::~NextSiliconThreadSpaceGuard() noexcept {
  // We assume the invariant that __next_is_in_handed_off_code's result
  // cannot change mid-scope, otherwise it will break the counter.
  if (!__next_is_in_handed_off_code()) {
    // Catch the underflow if the invariant doesnt hold
    assert(thread_is_on_device > 0);
    thread_is_on_device -= 1;
  }
}

}  // namespace Kokkos::Impl
