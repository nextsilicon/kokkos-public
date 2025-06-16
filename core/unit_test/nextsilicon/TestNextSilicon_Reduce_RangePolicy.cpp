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
#include <Kokkos_Random.hpp>

#include <Kokkos_Core.hpp>
#include <nsapi/memory.h>

/*! \brief Test if Kokkos::parallel_reduce works with Range policy*/

namespace Test {

TEST(nextsilicon, reduce_range_policy_simple) {
  int result = 0;
  int N      = 10000000;

  Kokkos::parallel_reduce(
      N, KOKKOS_LAMBDA(int i, int& update) { update += 1; }, result);

  // Compare to a sequential loop.
  ASSERT_EQ(result, N);
}

TEST(nextsilicon, reduce_range_policy_prod) {
  int result = 12;
  int N      = 10000000;
  Kokkos::Prod<int> prod_reducer(result);

  Kokkos::parallel_reduce(
      N,
      KOKKOS_LAMBDA(int i, int& update) {
        if (i % 500003 == 0) update *= 2;
      },
      prod_reducer);

  int resultCorrect = 1;

  for (int i = 0; i < N; i++) {
    if (i % 500003 == 0) resultCorrect *= 2;
  }

  // Compare to a sequential loop.
  ASSERT_EQ(result, resultCorrect);
}

TEST(nextsilicon, reduce_range_policy_min) {
  int result = -1000;
  int N      = 5000000;
  Kokkos::Min<int> min_reducer(result);

  Kokkos::View<int*> data_device("data_device", N);
  auto data_host = Kokkos::create_mirror_view(data_device);

  Kokkos::Random_XorShift64_Pool<Kokkos::Serial> g(1931);
  Kokkos::fill_random(data_host, g, 0, 1000);

  Kokkos::deep_copy(data_device, data_host);

  Kokkos::parallel_reduce(
      Kokkos::RangePolicy(1000, N),
      KOKKOS_LAMBDA(int i, int& update) {
        update = data_device(i) < update ? data_device(i) : update;
      },
      min_reducer);

  int resultCorrect = 2000;

  for (int i = 1000; i < N; i++) {
    resultCorrect =
        (data_host(i) < resultCorrect) ? data_host(i) : resultCorrect;
  }

  // Compare to a sequential loop.
  ASSERT_EQ(result, resultCorrect);
}

}  // namespace Test
