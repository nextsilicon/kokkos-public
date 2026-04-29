// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include "Kokkos_Core.hpp"
#include <cstdlib>

#define ARRAY_SIZE 200 * 1024 * 1024
#define NTIMES 5

using data_type = int64_t;
using DeviceView =
    Kokkos::View<data_type*, Kokkos::MemoryTraits<Kokkos::Restrict>>;

#define HLINE "-------------------------------------------------------------\n"

double runtime_to_bandwidth(double run_time_s) {
  return (1.0e-06 * 1.0 * (double)sizeof(data_type) * (double)ARRAY_SIZE) /
         run_time_s;
}
