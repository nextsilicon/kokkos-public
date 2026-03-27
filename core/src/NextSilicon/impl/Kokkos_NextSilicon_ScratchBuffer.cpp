// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <NextSilicon/impl/Kokkos_NextSilicon_ScratchBuffer.hpp>
#include <NextSilicon/Kokkos_NextSiliconSpace.hpp>
#include <NextSilicon/Kokkos_NextSilicon.hpp>

namespace Kokkos::Impl {

char *NextSiliconScratchBuffer::ensure(size_t requested) {
  if (requested > data_size_) {
    Experimental::NextSilicon::memory_space space;
    space.deallocate(data_, data_size_);
    data_size_ = 0;
    data_      = space.allocate("team scratch", requested);
    data_size_ = requested;
  }
  return static_cast<char *>(data_);
}

}  // namespace Kokkos::Impl
