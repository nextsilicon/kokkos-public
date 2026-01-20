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

#include "benchmark-common.hpp"
#include <cstdio>
#include <cmath>

#include <nextapi/memory.h>
#include <sys/time.h>

template <typename ValueType, typename Space>
struct InclusiveScanFunctor {
  Kokkos::View<ValueType *, Space> d_data;

  InclusiveScanFunctor(Kokkos::View<ValueType *, Space> data) : d_data(data) {}

  KOKKOS_FUNCTION void operator()(size_t i, ValueType &update_value,
                                  bool final) const {
    const ValueType val_i = d_data(i);
    if (final) d_data(i) = val_i + update_value;
    update_value += val_i;
  }
};

int run_benchmark_scan() {
  printf("Starting benchmarking scan...\n");

  DeviceView::host_mirror_type data_host("data_host", ARRAY_SIZE);
  DeviceView data_ns("data_ns", ARRAY_SIZE);
  DeviceView data_ns_backup("data_ns_backup", ARRAY_SIZE);

  Kokkos::Timer timer;

  for (size_t i = 0; i < ARRAY_SIZE; i++) {
    data_host(i) = (data_type)(i % 10);
  }

  printf("Randomizing data            %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::deep_copy(data_ns, data_host);
  Kokkos::deep_copy(data_ns_backup, data_host);

  printf("deep_copy data              %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::parallel_scan(
      Kokkos::RangePolicy<Kokkos::Serial>(0, ARRAY_SIZE),
      InclusiveScanFunctor<int64_t, typename DeviceView::host_mirror_space>(
          data_host));

  printf("Host parallel scan          %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  // Warmup run
  Kokkos::parallel_scan(
      Kokkos::RangePolicy<Kokkos::Experimental::NextSilicon>(0, ARRAY_SIZE),
      InclusiveScanFunctor<int64_t,
                           Kokkos::Experimental::NextSiliconSharedSpace>(
          data_ns));

  printf("Warmup time                 %11.2f ms\n", timer.seconds() * 1000);
  printf("Warmup bandwidth            %11.2f MB/s\n",
         runtime_to_bandwidth(timer.seconds()));
  timer.reset();

  double run_time = 0.0;
  double total_run_time = 0.0;

  for (int i = 0; i < NTIMES; i++) {
    Kokkos::deep_copy(data_ns, data_ns_backup);
    total_run_time += timer.seconds();
    timer.reset();

    Kokkos::parallel_scan(
        Kokkos::RangePolicy<Kokkos::Experimental::NextSilicon>(0, ARRAY_SIZE),
        InclusiveScanFunctor<int64_t,
                             Kokkos::Experimental::NextSiliconSharedSpace>(
            data_ns));

    run_time += timer.seconds();
    total_run_time += timer.seconds();
    timer.reset();
  }

  run_time /= NTIMES;

  printf("Scan time                   %11.2f ms\n", run_time * 1000);
  printf("Scan time + deep copies     %11.2f ms\n", total_run_time * 1000);
  printf("Scan bandwidth              %11.2f MB/s\n",
         runtime_to_bandwidth(run_time));
  timer.reset();

  DeviceView::host_mirror_type data_ns_result("data_ns_result", ARRAY_SIZE);
  Kokkos::deep_copy(data_ns_result, data_ns);
#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_UNIFIED_MEMORY
  nextapi_mem_migrate(data_ns_result.data(), ARRAY_SIZE * sizeof(data_type),
                    NEXTAPI_PAGE_LOC_HOST, false);
#endif
  printf("deep_copy data back         %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  for (size_t i = 0; i < ARRAY_SIZE; i++) {
    // printf("Input %li, result host %li, result ns %li", input_data(i),
    // data_host(i), data_ns(i));
    if (data_host(i) != data_ns_result(i)) {
      printf(
          "Result is not correct on element %zu: %li (host) != %li (device)\n",
          i, data_host(i), data_ns_result(i));
      return 1;
    }
  }

  printf("Check result                %11.2f ms\n", timer.seconds() * 1000);
  printf("Parallel scan: Result is correct!\n");
  return 0;
}

int main(int argc, char *argv[]) {
  printf(HLINE);
  printf("Kokkos parallel-scan Benchmark\n");
  printf(HLINE);

  Kokkos::initialize(argc, argv);
  int rc = run_benchmark_scan();
  Kokkos::finalize();

  return rc;
}
