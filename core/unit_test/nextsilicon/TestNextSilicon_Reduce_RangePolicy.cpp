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
      N,
      KOKKOS_LAMBDA(int i, int& update) {
        if (i >= 0) update += 1;
      },
      result);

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
  using data_type  = int;
  data_type result = -1000;
  data_type N      = 5000000;
  Kokkos::Min<data_type> min_reducer(result);

  Kokkos::Timer timer;
  timer.reset();

  Kokkos::View<data_type*> data_device("data_device", N);
  Kokkos::View<data_type*>::host_mirror_type data_host("data_host", N);

  Kokkos::Random_XorShift64_Pool<Kokkos::Serial> g(1931);
  Kokkos::fill_random(data_host, g, 0, 1000);
  printf("Randomizing data           %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::deep_copy(data_device, data_host);
  printf("Copy to device             %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::parallel_reduce(
      Kokkos::RangePolicy(1000, N),
      KOKKOS_LAMBDA(int i, data_type& update) {
        update = data_device(i) < update ? data_device(i) : update;
      },
      min_reducer);

  printf("parallel_reduce on device  %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  data_type resultCorrect = 2000;

  for (int i = 1000; i < N; i++) {
    resultCorrect =
        (data_host(i) < resultCorrect) ? data_host(i) : resultCorrect;
  }
  printf("Serial reduce on host      %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  // Compare to a sequential loop.
  ASSERT_EQ(result, resultCorrect);
}

TEST(nextsilicon, reduce_struct) {
  struct Reduction_struct {
    double t0, t1, t2, t3, t4, t5;
    KOKKOS_INLINE_FUNCTION Reduction_struct() {
      t0 = t1 = t2 = t3 = t4 = t5 = 0.0;
    }
    KOKKOS_INLINE_FUNCTION Reduction_struct& operator+=(
        const Reduction_struct& rhs) {
      t0 += rhs.t0;
      t1 += rhs.t1;
      t2 += rhs.t2;
      t3 += rhs.t3;
      t4 += rhs.t4;
      t5 += rhs.t5;
      return *this;
    }

    KOKKOS_INLINE_FUNCTION bool operator==(const Reduction_struct& rhs) const {
      return (t0 == rhs.t0 && t1 == rhs.t1 && t2 == rhs.t2 && t3 == rhs.t3 &&
              t4 == rhs.t4 && t5 == rhs.t5);
    }
  };

  Reduction_struct result;
  int N = 10000000;
  Kokkos::parallel_reduce(
      N,
      KOKKOS_LAMBDA(int i, Reduction_struct& update) {
        update.t0 += 1.0;
        update.t1 += 2.0;
        update.t2 += 3.0;
        update.t3 += 4.0;
        update.t4 += 5.0;
        update.t5 += 6.0;
      },
      result);

  // Compare to a sequential loop.
  Reduction_struct resultCorrect;
  for (int i = 0; i < N; i++) {
    resultCorrect.t0 += 1.0;
    resultCorrect.t1 += 2.0;
    resultCorrect.t2 += 3.0;
    resultCorrect.t3 += 4.0;
    resultCorrect.t4 += 5.0;
    resultCorrect.t5 += 6.0;
  }

  ASSERT_EQ(result, resultCorrect);
}

TEST(nextsilicon, reduce_range_policy_multi_out) {
  int N              = 5000000;
  int64_t result_min = -1000;
  int64_t result_sum = -12;

  Kokkos::Timer timer;
  timer.reset();

  Kokkos::View<int64_t*> data_device("data_device", N);
  Kokkos::View<int64_t*>::host_mirror_type data_host("data_host", N);

  Kokkos::Random_XorShift64_Pool<Kokkos::Serial> g(1931);
  Kokkos::fill_random(data_host, g, 0, 100);
  printf("Randomizing data           %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::deep_copy(data_device, data_host);
  printf("Copy to device             %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  Kokkos::parallel_reduce(
      "Loop1", N,
      KOKKOS_LAMBDA(const int& i, int64_t& lsum, int64_t& lmin) {
        lsum += data_device(i);
        lmin = lmin < data_device(i) ? lmin : data_device(i);
      },
      result_sum, Kokkos::Min<int64_t>(result_min));

  printf("parallel_reduce on device  %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  int64_t result_min_correct = INT64_MAX;
  int64_t result_sum_correct = 0;

  for (int i = 0; i < N; i++) {
    result_min_correct =
        (data_host(i) < result_min_correct) ? data_host(i) : result_min_correct;

    result_sum_correct += data_host(i);
  }
  printf("Serial reduce on host      %11.2f ms\n", timer.seconds() * 1000);
  timer.reset();

  // Compare to a sequential loop.
  ASSERT_EQ(result_sum, result_sum_correct);
  ASSERT_EQ(result_min, result_min_correct);
}

}  // namespace Test
