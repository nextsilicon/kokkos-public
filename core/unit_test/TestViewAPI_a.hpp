// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <TestViewAPI.hpp>

namespace Test {

TEST(TEST_CATEGORY, view_api_a) {
#if defined(KOKKOS_ENABLE_NEXTSILICON)
  // FIXME_NEXTSILICON: view_api_a fails in Serial and NextSilicon space
  // when NextSilicon backend is on.
  if (std::is_same_v<TEST_EXECSPACE, Kokkos::Serial> ||
      std::is_same_v<TEST_EXECSPACE, Kokkos::Experimental::NextSilicon>) {
    GTEST_SKIP() << "FIXME_NEXTSILICON: view_api_a fails in Serial and "
                    "NextSilicon space when NextSilicon backend is on.";
  }
#endif

  TestViewAPI<double, TEST_EXECSPACE>::run_test();
}

}  // namespace Test
