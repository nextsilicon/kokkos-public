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

#include "Kokkos_Core.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "nsapi/memory.h"
#include <sys/time.h>

#define ARRAY_SIZE 10 * 1024 * 1024
#define NTIMES 5

#define HLINE "-------------------------------------------------------------\n"

int run_benchmark() {
  int result = 12;
  Kokkos::Timer timer;
  timer.reset();

  printf("Starting benchmarking...\n");

  for (int i = 0; i < NTIMES; i++) {
    Kokkos::parallel_reduce(
        ARRAY_SIZE,
        KOKKOS_LAMBDA(int i, int& update) {
          if (i > 0) update += 1;
        },
        result);
  }

  double run_time = timer.seconds() / NTIMES;

  printf("Correct result: %i, Result: %i\n", ARRAY_SIZE - 1, result);

  printf(
      "Bandwidth             %11.2f MB/s\n",
      (1.0e-06 * 1.0 * (double)sizeof(double) * (double)ARRAY_SIZE) / run_time);

  if (result != ARRAY_SIZE - 1) return 1;

  return 0;
}

int main(int argc, char* argv[]) {
  printf(HLINE);
  printf("Kokkos parallel-reduce Benchmark\n");
  printf(HLINE);

  Kokkos::initialize(argc, argv);
  const int rc = run_benchmark();
  Kokkos::finalize();

  return rc;
}
