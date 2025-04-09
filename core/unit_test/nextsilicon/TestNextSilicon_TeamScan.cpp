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

#include <Kokkos_Core.hpp>
#include <nsapi/memory.h>

/*! \brief Test if team_scan works as atomic_fetch_add for team_size = 1*/

namespace Test {

TEST(nextsilicon, maintest) {
    // Size of the array = number of threads
    constexpr int N = 10;

    // Allocate a Kokkos View to hold the data
    Kokkos::View<int*> data("data", N);

    // Initialize the data array on the host
    auto h_data = Kokkos::create_mirror_view(data);
    for (int i = 0; i < N; ++i) {
      h_data(i) = i + 1;  // Fill with values 1, 2, ..., N
    }
    Kokkos::deep_copy(data, h_data);

    // Allocate & initialize the global accumulator to 0
    Kokkos::View<int*> global_accum("global_accum", 1);
    Kokkos::deep_copy(global_accum, 0);
    // Create host view
    Kokkos::View<int*> h_global_accum("h_global_accum", 1);

    // Launch a parallel_for to compute the global sum
    Kokkos::TeamPolicy<> policy(N, 1);
    Kokkos::parallel_for(
        "GlobalSum", policy, KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type& dev) {
          const int i = dev.league_rank();
          // Add each element to the global accumulator using team_scan.
          dev.team_scan(data(i), global_accum.data());
        });

    // Copy the global accumulator back to the host
    Kokkos::deep_copy(h_global_accum, global_accum);
    // Read the value from the host view
    int h_global_accum_value = h_global_accum(0);

    // Verify the result
    int expected_sum = (N * (N + 1)) / 2;  // Sum of first N integers
    ASSERT_EQ(h_global_accum_value, expected_sum);
}
}  // namespace Test
