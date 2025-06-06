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
#include <iostream>

// Test parallel_for with team policy
TEST(nextsilicon, team_policy_parallel_for_1) {
        const int N = 4;
        const int M = 3;


        Kokkos::View<int> thread_cnt("thread_cnt", 1);
        // Use team policy for parallel reduction
        // num teams = N
        // team size = M
        Kokkos::TeamPolicy<> team_policy(N, M);
        Kokkos::View<int*> league_ranks("league_ranks", N * M);
        Kokkos::View<int*> league_sizes("league_sizes", N * M);
        Kokkos::View<int*> team_ranks("team_ranks", N * M);
        Kokkos::View<int*> team_sizes("team_sizes", N * M);

        // Do parallel for around reduce - 1
        Kokkos::parallel_for(
            "MatVecMult1", team_policy, KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type& team) {
                // Global  index.
                int ind = team.league_rank() * team.team_size() + team.team_rank();
                league_ranks(ind) = team.league_rank(); // Store league rank
                team_ranks(ind) = team.team_rank(); // Store team rank
                league_sizes(ind) = team.league_size(); // Store league size
                team_sizes(ind) = team.team_size(); // Store team size   
                Kokkos::atomic_add(&thread_cnt(), 1); // Count the number of threads used
            });

        // Check if the number of threads used is equal to N * M
        ASSERT_EQ(thread_cnt(), N * M) << "Number of threads used does not match expected value.";
        // Check if league and team ranks are set correctly
        for (int i = 0; i < N * M; ++i) {
            ASSERT_EQ(league_ranks(i), i / M) << "League rank mismatch at index " << i;
            ASSERT_EQ(team_ranks(i), i % M) << "Team rank mismatch at index " << i;
            ASSERT_EQ(league_sizes(i), N) << "League size mismatch at index " << i;
            ASSERT_EQ(team_sizes(i), M) << "Team size mismatch at index " << i;
        }


    return 0;
}

// Test nested parallel_for with team thread range
TEST(nextsilicon, team_policy_parallel_for_2)
  {
    const int N = 2;
    const int M = 3;
    const int ThreadRange = 10; // Dummy range for team thread operations

    const int array_size = N * ThreadRange;

    Kokkos::View<int> thread_cnt("thread_cnt", 1);
    Kokkos::View<int> max_tid("max_tid", 1);
    Kokkos::View<int> iter_cnt("iter_cnt", 1);
    // Use team policy for parallel reduction
    // num teams = N
    // team size = M
    Kokkos::TeamPolicy<> team_policy(N, M);
    // Check if the team policy is set correctly
    ASSERT_EQ(team_policy.league_size(), N)
        << "League size does not match expected value.";
    ASSERT_EQ(team_policy.team_size(), M)
        << "Team size does not match expected value.";
    Kokkos::View<int *> league_ranks("league_ranks", N * M);
    Kokkos::View<int *> league_sizes("league_sizes", N * M);
    Kokkos::View<int *> team_ranks("team_ranks", N * M);
    Kokkos::View<int *> team_sizes("team_sizes", N * M);
    Kokkos::View<int *> array("array", array_size);

    // Do parallel for
    Kokkos::parallel_for(
        "PF1", team_policy,
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
          // global  index
          int ind = team.league_rank() * team.team_size() + team.team_rank();
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, ThreadRange), [=](const int &i) {
                // i has the range [0, ThreadRange)
                // This is a dummy operation to ensure we have a team size > 1
                // In practice, you would perform your actual computation here
                league_ranks(ind) = team.league_rank(); // Store league rank
                team_ranks(ind) = team.team_rank();     // Store team rank
                league_sizes(ind) = team.league_size(); // Store league size
                team_sizes(ind) = team.team_size();     // Store team size
                // will be executed league_size x thread range times
                int local_ind = team.league_rank() * ThreadRange + i;
                array(local_ind) = ind;              // Save the global index
                Kokkos::atomic_max(&max_tid(), ind); // Track max thread index
                Kokkos::atomic_add(&iter_cnt(),
                                   1); // Count the number of iterations used
              });
          Kokkos::atomic_add(&thread_cnt(),
                             1); // Count the number of threads used
        });

    // Check if the number of threads used is equal to N * M
    ASSERT_EQ(thread_cnt(), N * M)
        << "Number of threads used does not match expected value.";
    // Check if the max_tid is equal to N * M - 1
    ASSERT_EQ(max_tid(), N * M - 1)
        << "Max thread index does not match expected value.";
    // Check if the number of iterations is equal to N * ThreadRange
    ASSERT_EQ(iter_cnt(), N * ThreadRange)
        << "Number of iterations used does not match expected value.";
    // Check if league and team ranks are set correctly
    for (int i = 0; i < N * M; ++i) {
      ASSERT_EQ(league_ranks(i), i / M)
          << "League rank mismatch at index " << i;
      ASSERT_EQ(team_ranks(i), i % M) << "Team rank mismatch at index " << i;
      ASSERT_EQ(league_sizes(i), N) << "League size mismatch at index " << i;
      ASSERT_EQ(team_sizes(i), M) << "Team size mismatch at index " << i;
    }
    // Check how the array is filled, which should be according to the
    // work scheduling algorithm.
    for (int i = 0; i < N * ThreadRange; ++i) {
      int expected_value = (i / ThreadRange) * M + (i % ThreadRange) % M;
      ASSERT_EQ(array(i), expected_value)
          << "Array value mismatch at index " << i;
      std::cout << "Array[" << i << "] = " << array(i)
                << ", expected: " << expected_value << std::endl;
    }

    return 0;
  }
