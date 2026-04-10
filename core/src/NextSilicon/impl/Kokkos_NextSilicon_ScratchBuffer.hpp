// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_TEAMDATA_HPP
#define KOKKOS_NEXTSILICON_TEAMDATA_HPP

#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSiliconSpace.hpp>

namespace Kokkos::Impl {

class NextSiliconScratchBuffer {
  size_t data_size_ = 0;
  void *data_       = nullptr;

 public:
  // TODO: allow for things to be aligned?
  char *ensure(size_t requested) {
    if (requested > data_size_) {
      Experimental::NextSilicon::memory_space space;
      space.deallocate(data_, data_size_);
      data_size_ = 0;
      data_      = space.allocate("team scratch", requested);
      data_size_ = requested;
    }
    return static_cast<char *>(data_);
  }
};
}  //  namespace Kokkos::Impl

#endif
