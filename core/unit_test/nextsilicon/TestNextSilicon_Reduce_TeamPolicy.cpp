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

/*! \brief Test if Kokkos::parallel_reduce works with TeamPolicy*/

namespace Test {

typedef Kokkos::TeamPolicy<Kokkos::Experimental::NextSilicon> PolicyType;
constexpr int N         = 10000;
constexpr int TEAM_SIZE = 1;

TEST(nextsilicon, reduce_team_policy_simple) {
  auto policy = PolicyType(N, TEAM_SIZE);
  int sum     = 0;

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& lsum) {
        lsum += 1;
      },
      sum);

  // Compare to a sequential loop.
  int seqSum = N * TEAM_SIZE;
  ASSERT_EQ(sum, seqSum);
}

TEST(nextsilicon, reduce_team_policy_teamthreadrange_1) {
  auto policy      = PolicyType(N, TEAM_SIZE);
  int sum          = 0;
  int nested_count = 13;

  Kokkos::View<int*> nested_data("nested_data", N * nested_count);

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& lsum) {
        int ind = team.league_rank() * nested_count;

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, nested_count),
            [&](const int i) { nested_data(ind + i) = 2 * i; });

        for (int i = 0; i < nested_count; i++) lsum += nested_data(ind + i);
      },
      sum);

  // Compare to a sequential loop.
  int seqSum = 0;

  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < nested_count; ++i) seqSum += 2 * i;
  }

  ASSERT_EQ(sum, seqSum);
}

TEST(nextsilicon, reduce_team_policy_teamthreadrange_2) {
  auto policy      = PolicyType(N, TEAM_SIZE);
  int sum          = 0;
  int nested_count = 13;

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& lsum) {
        int nested_sum = 0;

        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, nested_count),
            [&](const int i, int& tmp_nested_sum) { tmp_nested_sum += 2 * i; },
            nested_sum);

        lsum += nested_sum;
      },
      sum);

  // Compare to a sequential loop.
  int seqSum = 0;

  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < nested_count; ++i) seqSum += 2 * i;
  }

  ASSERT_EQ(sum, seqSum);
}
}  // namespace Test
