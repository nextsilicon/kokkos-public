// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_TEAMDATA_HPP
#define KOKKOS_NEXTSILICON_TEAMDATA_HPP

#include <cstddef>

namespace Kokkos::Impl {

class NextSiliconScratchBuffer {
  size_t data_size_ = 0;
  void *data_       = nullptr;

 public:
  // TODO: allow for things to be aligned?
  char *ensure(size_t requested);
};
}  //  namespace Kokkos::Impl

#endif
