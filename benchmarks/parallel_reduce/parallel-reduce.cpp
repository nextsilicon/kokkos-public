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
#include "Kokkos_Core.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <nsapi/memory.h>
#include <sys/time.h>

int run_benchmark_reduce() {
  int result = 12;
  Kokkos::Timer timer;
  timer.reset();

  printf("Starting benchmarking reduce...\n");

  for (int i = 0; i < NTIMES; i++) {
    Kokkos::parallel_reduce(
        ARRAY_SIZE,
        KOKKOS_LAMBDA(int i, int &update) {
          if (i > 0) update += 1;
        },
        result);
  }

  double run_time = timer.seconds() / NTIMES;

  printf("Correct result: %i, Result: %i\n", ARRAY_SIZE - 1, result);

  printf("Bandwidth reduce            %11.2f MB/s\n",
         runtime_to_bandwidth(run_time));

  if (result != ARRAY_SIZE - 1) return 1;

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
