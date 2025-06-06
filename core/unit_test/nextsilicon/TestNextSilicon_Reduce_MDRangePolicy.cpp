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

/*! \brief Test if Kokkos::parallel_reduce works with MDRange policy*/

namespace Test {
typedef Kokkos::MDRangePolicy<Kokkos::Experimental::NextSilicon,
                              Kokkos::Rank<2>, Kokkos::IndexType<int>>
    MDPolicy_2D;

TEST(nextsilicon, reduce_mdrange_policy_simple) {
  int result = 0;
  int N1     = 999;
  int N2     = 10001;

  MDPolicy_2D mdPolicy_2D({0, 0}, {N1, N2});

  Kokkos::parallel_reduce(
      mdPolicy_2D, KOKKOS_LAMBDA(int i, int j, int& update) { update += 1; },
      result);

  // Compare to a sequential loop.
  ASSERT_EQ(result, N1 * N2);
}

TEST(nextsilicon, reduce_mdrange_policy_prod) {
  int result = 12;
  int N1     = 999;
  int N2     = 10001;
  Kokkos::Prod<int> prod_reducer(result);

  MDPolicy_2D mdPolicy_2D({0, 0}, {N1, N2});

  Kokkos::parallel_reduce(
      mdPolicy_2D,
      KOKKOS_LAMBDA(int i, int j, int& update) {
        if ((i + j) % 103 == 0) update *= 2;
      },
      prod_reducer);

  int resultCorrect = 1;

  for (int i = 0; i < N1; i++) {
    for (int j = 0; j < N2; j++) {
      if ((i + j) % 103 == 0) resultCorrect *= 2;
    }
  }

  Kokkos::printf("result: %i\n", result);

  // Compare to a sequential loop.
  ASSERT_EQ(result, resultCorrect);
}

}  // namespace Test
