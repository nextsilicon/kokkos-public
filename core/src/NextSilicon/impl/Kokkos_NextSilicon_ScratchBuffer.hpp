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

#ifndef KOKKOS_NEXTSILICON_TEAMDATA_HPP
#define KOKKOS_NEXTSILICON_TEAMDATA_HPP

#include <NextSilicon/Kokkos_NextSiliconSpace.hpp>

namespace Kokkos::Impl {

  class NextSiliconScratchBuffer {
    size_t data_size_ = 0;
    void *data_ = nullptr;

    public:

    // TODO: allow for things to be aligned?
    char *ensure(size_t requested) {
        if (requested > data_size_) {
          Experimental::NextSilicon::memory_space space;
          space.deallocate(data_, data_size_);
          data_size_ = 0;
          data_ = space.allocate("team scratch", requested);
          data_size_ = requested;
        }
        return static_cast<char*>(data_);
      }
    };
} //  namespace Kokkos::Impl

#endif
