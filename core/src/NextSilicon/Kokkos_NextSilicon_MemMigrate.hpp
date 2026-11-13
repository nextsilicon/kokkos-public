// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_MEM_MIGRATE_HPP
#define KOKKOS_NEXTSILICON_MEM_MIGRATE_HPP

#include <cstddef>
#include <nextapi/memory.h>

namespace Kokkos::Impl {

// Migrates [ptr, ptr + size) to `destination`, at a device location chosen by
// the runtime. `pin` keeps the range at the destination; otherwise automatic
// migration of it is allowed.
inline int nextsilicon_mem_migrate(void* ptr, std::size_t size,
                                   nextapi_page_location destination,
                                   bool pin) {
  const struct device_location_request location = {
      .location = {.scratchpad = false, .chip = 0, .die = 0, .quad = 0,
                   .row = 0, .col = 0, .dcode = 1},
      .rpt_location = RPT_DONTCARE,
      .lp = RLP_DIE,
      .rpt_dcode = RPT_DIRECTIVE,
  };
  return nextapi_mem_migrate_ex(ptr, size, destination, pin, location);
}

}  // namespace Kokkos::Impl

#endif
