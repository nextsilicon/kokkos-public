//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.0
//       Copyright (2022) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//@HEADER

#ifndef KOKKOS_NEXTSILICON_IS_IN_PARALLEL_REGION_HPP
#define KOKKOS_NEXTSILICON_IS_IN_PARALLEL_REGION_HPP

#include <nextapi/memory.h>
#include <cassert> 

namespace Kokkos::Impl {

// NextSiliconParallelRegionScopeGuard maintains a flag that
// tracks whether the current thread is executing under the NextSilicon
// device execution space. This is needed to correctly implement
// KOKKOS_IF_ON_DEVICE/KOKKOS_IF_ON_HOST semantics: unlike CUDA or SYCL,
// NextSilicon kernels may run on the host during training/telemetry
// collection while still being under the device execution space, so we
// cannot simply equate "on device" with "offloaded to device".
class NextSiliconParallelRegionScopeGuard {
  // Defensive constructs against (future) problems in NextSilicon stack:
  // If something else get migrated to device and "pull" s_is_in_parallel_region
  // with itself - we guard with alignas.
  // If s_is_in_parallel_region is migrated by mistake to device not to pull
  // something else with itself - we can guard with padding.
  constexpr static uint32_t PAGE_SIZE = 4 * 1024;
  alignas(PAGE_SIZE) static inline bool s_is_in_parallel_region[PAGE_SIZE] = {
      false};

 public:
  static inline bool in_parallel_region() { return s_is_in_parallel_region[0]; }

  static inline void set_in_parallel_region(bool is_in_parallel_region) {
    assert((is_in_parallel_region && !s_is_in_parallel_region[0]) ||
           (!is_in_parallel_region && s_is_in_parallel_region[0]));

    s_is_in_parallel_region[0] = is_in_parallel_region;
  }

  static inline void pin_to_host_memory() {
    // This function is used to pin the s_is_in_parallel_region variable to host
    // memory. This is needed to prevent the NextSilicon stack from migrating
    // this variable to device memory, which would cause problems when we try to
    // access it from the host.
    nextapi_mem_migrate(s_is_in_parallel_region, PAGE_SIZE,
                        NEXTAPI_PAGE_LOC_HOST, true);
  }

  // This constructor is in RAII context to set the flag to true when the
  // object is created and to false when the object is destroyed.
  NextSiliconParallelRegionScopeGuard() { set_in_parallel_region(true); }

  ~NextSiliconParallelRegionScopeGuard() { set_in_parallel_region(false); }
};
}  // namespace Kokkos::Impl

#endif  // KOKKOS_NEXTSILICON_IS_IN_PARALLEL_REGION_HPP
