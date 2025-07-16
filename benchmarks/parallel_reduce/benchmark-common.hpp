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
#include <cstdlib>

#define ARRAY_SIZE 50 * 1024 * 1024
#define NTIMES 5

using data_type = int64_t;
using DeviceView =
    Kokkos::View<data_type *, Kokkos::Experimental::NextSiliconSharedSpace,
                 Kokkos::MemoryTraits<Kokkos::Restrict>>;

using HostView =
    Kokkos::View<data_type *, typename DeviceView::host_mirror_space>;

#define HLINE "-------------------------------------------------------------\n"

double runtime_to_bandwidth(double run_time_s) {
  return (1.0e-06 * 1.0 * (double)sizeof(data_type) * (double)ARRAY_SIZE) /
         run_time_s;
}
