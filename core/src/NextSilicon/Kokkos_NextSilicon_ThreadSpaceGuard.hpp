// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_THREAD_SPACE_GUARD_HPP
#define KOKKOS_NEXTSILICON_THREAD_SPACE_GUARD_HPP

#include <cstdint>
#include <nextapi/intrinsics.h>
#include <NextSilicon/Kokkos_NextSilicon_PageAlignedData.hpp>

namespace Kokkos::Impl {
// used to implement KOKKOS_IF_ON_HOST / KOKKOS_IF_ON_DEVICE

// NextSiliconThreadSpaceGuard maintains a thread-local flag that
// tracks whether the current thread is executing under the NextSilicon
// device execution space. This is needed to correctly implement
// KOKKOS_IF_ON_DEVICE/KOKKOS_IF_ON_HOST semantics: unlike CUDA or SYCL,
// NextSilicon kernels may run on the host during training/telemetry
// collection while still being under the device execution space, so we
// cannot simply equate "on device" with "offloaded to device".
class NextSiliconThreadSpaceGuard {
 private:
  static thread_local PageAlignedData<int32_t, true> thread_is_on_device;

  // Containment for the TLS read. If `thread_is_on_device > 0` were inlined
  // into is_on_device()'s callers, the underlying `llvm.threadlocal.address`
  // intrinsic (declared speculatable) could be hoisted past the `||`
  // short-circuit in is_on_device(), breaking semantics. Keeping the read
  // behind a non-inlined wrapper makes the call opaque at every use site,
  // so the speculation never reaches the load. `weak` is what prevents
  // inlining (its primary side effect is that the linker may interpose the
  // body, so the optimizer must treat it as opaque).
  static __attribute__((weak)) bool host_thread_is_on_device() {
    return thread_is_on_device > 0;
  }

 public:
  [[nodiscard]] explicit NextSiliconThreadSpaceGuard() noexcept;
  ~NextSiliconThreadSpaceGuard() noexcept;

  static inline __attribute__((weak)) bool is_on_device() noexcept;

  NextSiliconThreadSpaceGuard(const NextSiliconThreadSpaceGuard&) = delete;
  NextSiliconThreadSpaceGuard(NextSiliconThreadSpaceGuard&&)      = delete;
  NextSiliconThreadSpaceGuard& operator=(const NextSiliconThreadSpaceGuard&) =
      delete;
  NextSiliconThreadSpaceGuard& operator=(NextSiliconThreadSpaceGuard&&) =
      delete;
};

inline __attribute__((weak)) bool
NextSiliconThreadSpaceGuard::is_on_device() noexcept {
  // We are either really hannded off to the device, or should pretend to be
  // (for training mode).
  return __next_is_in_handed_off_code() || host_thread_is_on_device();
}

}  // namespace Kokkos::Impl

#endif
