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

#include <nsapi/memory.h>
#include <sys/time.h>

int run_benchmark_reduce() {
  DeviceView::host_mirror_type data_host("data_host", ARRAY_SIZE);
  DeviceView data_ns("data_ns", ARRAY_SIZE);

  data_type result_ns   = 12;
  data_type result_host = 0;

  for (size_t i = 0; i < ARRAY_SIZE; i++) {
    data_host(i) = (data_type)(i % 10);
    result_host += data_host(i);
  }

  Kokkos::deep_copy(data_ns, data_host);

  printf("Starting benchmarking reduce...\n");
  Kokkos::Timer timer;
  timer.reset();

  Kokkos::parallel_reduce(
      ARRAY_SIZE,
      KOKKOS_LAMBDA(int i, data_type &update) { update += data_ns(i); },
      result_ns);

  printf("Warmup time                 %11.2f ms\n", timer.seconds() * 1000);
  printf("Warmup bandwidth            %11.2f MB/s\n",
         runtime_to_bandwidth(timer.seconds()));
  timer.reset();

  for (int i = 0; i < NTIMES; i++) {
    Kokkos::parallel_reduce(
        ARRAY_SIZE,
        KOKKOS_LAMBDA(int i, data_type &update) { update += data_ns(i); },
        result_ns);
  }

  double run_time = timer.seconds() / NTIMES;

  printf("Correct result: %li, Result: %li\n", result_host, result_ns);
  printf("Bandwidth reduce            %11.2f MB/s\n",
         runtime_to_bandwidth(run_time));

  if (result_ns != result_host) {
    printf("Result is NOT correct!\n");
    return 1;
  }

  printf("Result is correct!\n");
  return 0;
}

int main(int argc, char *argv[]) {
  printf(HLINE);
  printf("Kokkos parallel-reduce Benchmark\n");
  printf(HLINE);

  Kokkos::initialize(argc, argv);
  int rc = run_benchmark_reduce();
  Kokkos::finalize();

  return rc;
}
