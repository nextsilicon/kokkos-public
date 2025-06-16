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
constexpr int TEAM_SIZE = 1;

TEST(nextsilicon, reduce_team_policy_simple) {
  int league_size = 10000000 / TEAM_SIZE;
  auto policy     = PolicyType(league_size, TEAM_SIZE);
  int result      = 12;

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& update) {
        update += 1;
      },
      result);

  // Compare to a sequential loop.
  ASSERT_EQ(result, league_size * TEAM_SIZE);
}

TEST(nextsilicon, reduce_team_policy_prod) {
  int league_size = 10000000 / TEAM_SIZE;
  auto policy     = PolicyType(league_size, TEAM_SIZE);
  int result      = 0;
  Kokkos::Prod<int> prod_reducer(result);

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& update) {
        if (team.league_rank() % 500003 == 0) update *= 2;
      },
      prod_reducer);

  int resultCorrect = 1;

  for (int i = 0; i < league_size; i++) {
    for (int j = 0; j < TEAM_SIZE; j++) {
      if (i % 500003 == 0) resultCorrect *= 2;
    }
  }

  // Compare to a sequential loop.
  ASSERT_EQ(result, resultCorrect);
}

TEST(nextsilicon, reduce_team_policy_teamthreadrange_1) {
  int league_size  = 1000000 / TEAM_SIZE;
  auto policy      = PolicyType(league_size, TEAM_SIZE);
  int result       = 134;
  int nested_count = 13;

  Kokkos::View<int*> nested_data("nested_data", league_size * nested_count);

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& update) {
        int ind = team.league_rank() * nested_count;

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, nested_count),
            [&](const int i) { nested_data(ind + i) = 2 * i; });

        for (int i = 0; i < nested_count; i++) update += nested_data(ind + i);
      },
      result);

  // Compare to a sequential loop.
  int resultCorrect = 0;

  for (int j = 0; j < league_size; ++j) {
    for (int i = 0; i < nested_count; ++i) resultCorrect += 2 * i;
  }

  ASSERT_EQ(result, resultCorrect);
}

TEST(nextsilicon, reduce_team_policy_teamthreadrange_2) {
  int league_size  = 1000000 / TEAM_SIZE;
  auto policy      = PolicyType(league_size, TEAM_SIZE);
  int result       = 3;
  int nested_count = 13;

  Kokkos::parallel_reduce(
      policy,
      KOKKOS_LAMBDA(const PolicyType::member_type& team, int& update) {
        int nested_sum = 0;

        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, nested_count),
            [&](const int i, int& tmp_nested_sum) { tmp_nested_sum += 2 * i; },
            nested_sum);

        update += nested_sum;
      },
      result);

  // Compare to a sequential loop.
  int resultCorrect = 0;

  for (int j = 0; j < league_size; ++j) {
    for (int i = 0; i < nested_count; ++i) resultCorrect += 2 * i;
  }

  ASSERT_EQ(result, resultCorrect);
}
}  // namespace Test
