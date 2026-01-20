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

#include <TestNextSilicon_Category.hpp>
#include <Kokkos_Random.hpp>
#include <Kokkos_Core.hpp>
#include <nextapi/memory.h>

/*! \brief Test Kokkos::parallel_scan*/

namespace Test {

using data_type = int64_t;

using DeviceView =
    Kokkos::View<data_type *, Kokkos::Experimental::NextSilicon::memory_space,
                 Kokkos::MemoryTraits<Kokkos::Restrict>>;
using HostView =
    Kokkos::View<data_type *, typename DeviceView::host_mirror_space>;

template <typename Space>
struct InclusiveScanFunctor {
  Kokkos::View<data_type *, Space> d_data;

  InclusiveScanFunctor(Kokkos::View<data_type *, Space> data) : d_data(data) {}

  KOKKOS_FUNCTION void operator()(size_t i, data_type &update_value,
                                  bool final) const {
    const data_type val_i = d_data(i);
    if (final) d_data(i) = val_i + update_value;
    update_value += val_i;
  }
};

template <typename Space>
struct ExclusiveScanFunctor {
  Kokkos::View<data_type *, Space> d_data;

  ExclusiveScanFunctor(Kokkos::View<data_type *, Space> data) : d_data(data) {}

  KOKKOS_FUNCTION void operator()(size_t i, data_type &update_value,
                                  bool final) const {
    const data_type val_i = d_data(i);
    if (final) d_data(i) = update_value;
    update_value += val_i;
  }
};

template <size_t N, typename HostFunctor, typename NsFunctor>
void test_scan() {
  HostView data_host("data_host", N);
  DeviceView data_ns("data_ns", N);
  HostView result_ns("result_ns", N);
  Kokkos::Timer timer;

  for (size_t i = 0; i < N; i++) {
    data_host(i) = (data_type)(i % 10);
  }
  printf("Setting data               %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::deep_copy(data_ns, data_host);
  printf("Copy/migrate to device     %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::parallel_scan(Kokkos::RangePolicy<Kokkos::Serial>(0, N),
                        HostFunctor(data_host));
  printf("scan on host               %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::parallel_scan(
      Kokkos::RangePolicy<Kokkos::Experimental::NextSilicon>(0, N),
      NsFunctor(data_ns));
  printf("scan on device (+EBM)      %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::deep_copy(result_ns, data_ns);
#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_UNIFIED_MEMORY
  nextapi_mem_migrate(result_ns.data(), N * sizeof(data_type),
                    NEXTAPI_PAGE_LOC_HOST, false);
#endif
  printf("mem_migrate back to host   %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  for (size_t i = 0; i < N; i++) {
    ASSERT_EQ(data_host(i), result_ns(i));
  }
  printf("Checking correctness       %11.2f ms\n", timer.seconds() * 1000);
}

TEST(nextsilicon, scan_range_policy_inclusive_1) {
  test_scan<
      1, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_inclusive_2) {
  test_scan<
      2, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_inclusive_3) {
  test_scan<
      3, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_inclusive_10) {
  test_scan<
      10, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_inclusive_64k) {
  test_scan<
      64 * 1024, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_inclusive_10M) {
  test_scan<
      10000000, InclusiveScanFunctor<typename HostView::memory_space>,
      InclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_1) {
  test_scan<
      1, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_2) {
  test_scan<
      2, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_3) {
  test_scan<
      3, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_10) {
  test_scan<
      10, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_64k) {
  test_scan<
      64 * 1024, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

TEST(nextsilicon, scan_range_policy_exclusive_10M) {
  test_scan<
      10000000, ExclusiveScanFunctor<typename HostView::memory_space>,
      ExclusiveScanFunctor<Kokkos::Experimental::NextSiliconSharedSpace>>();
}

}  // namespace Test
