// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <TestNextSilicon_Category.hpp>

#include <nextapi/memory.h>
#include <NextSilicon/ns_mem_migrate_compat.h>

/*! \brief Make sure some symbol from libnextapi can be linked */

namespace Test {
TEST(nextsilicon, nextapi_link) {
  // doesn't really do anything and don't care if it does
  ns_mem_migrate_compat(nullptr, 0, NEXTAPI_PAGE_LOC_HOST,
                        false);
}
}  // namespace Test
