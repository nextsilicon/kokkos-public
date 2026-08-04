// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <TestNextSilicon_Category.hpp>
#include <Kokkos_Core.hpp>
#include <nextapi/intrinsics.h>
#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>

/*! \brief Build and run kernels on both the NextSilicon and OpenMP execution
 *  spaces in the same executable, and confirm that OpenMP kernels never get
 *  handed off to the NSi grid (i.e. -fopenmp-host-default actually keeps
 *  Kokkos::OpenMP on the host).
 */

namespace Test {

// Kernel iteration count
static constexpr int N = 100'000;

// Reports, per index, whether the calling thread was actually running as
// handed-off device code. This is the strict, physical check: it must be
// false for every index of a kernel run under Kokkos::OpenMP.
template <typename MemorySpace>
struct ReportPhysicalHandoff {
  Kokkos::View<bool*, MemorySpace> handed_off;

  KOKKOS_FUNCTION void operator()(int i) const {
    handed_off(i) = __next_is_in_handed_off_code();
  }
};

// Reports, per index, whether the calling thread is logically "on device" --
// i.e. either physically handed off, or running on the host in
// training/telemetry mode on behalf of the device execution space.
// It must be true for every index of a kernel run under
// Kokkos::Experimental::NextSilicon, regardless of where it physically
// executed, and false for Kokkos::OpenMP.
struct ReportLogicalHandoff {
  Kokkos::View<bool*> handed_off;

  KOKKOS_FUNCTION void operator()(int i) const {
    KOKKOS_IF_ON_DEVICE((handed_off(i) = true;))
    KOKKOS_IF_ON_HOST((handed_off(i) = false;))
  }
};

TEST(nextsilicon, openmp_kernel_no_physical_handoff) {
  Kokkos::View<bool*, Kokkos::OpenMP::memory_space> handed_off("handed_off", N);

  Kokkos::parallel_for(
      Kokkos::RangePolicy<Kokkos::OpenMP>(0, N),
      ReportPhysicalHandoff<Kokkos::OpenMP::memory_space>{handed_off});
  Kokkos::OpenMP().fence();

  // Host memory space: readable directly, no mirror/deep_copy needed.
  for (int i = 0; i < N; ++i) {
    ASSERT_FALSE(handed_off(i))
        << "index " << i << " was handed off to the NextSilicon device while "
        << "running under Kokkos::OpenMP";
  }
}

TEST(nextsilicon, nextsilicon_kernel_logical_handoff) {
  using NextSilicon = Kokkos::Experimental::NextSilicon;

  Kokkos::View<bool*, NextSilicon::memory_space> handed_off_dev(
      "handed_off_dev", N);
  auto handed_off_host = Kokkos::create_mirror_view(handed_off_dev);

  Kokkos::parallel_for(Kokkos::RangePolicy<NextSilicon>(0, N),
                       ReportLogicalHandoff{handed_off_dev});
  NextSilicon().fence();

  Kokkos::deep_copy(handed_off_host, handed_off_dev);

  for (int i = 0; i < N; ++i) {
    ASSERT_TRUE(handed_off_host(i))
        << "index " << i << " was not logically on-device while running "
        << "under Kokkos::Experimental::NextSilicon";
  }
}

}  // namespace Test
