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

#ifndef KOKKOS_NEXTSILICON_FWD_HPP_
#define KOKKOS_NEXTSILICON_FWD_HPP_

#if defined(KOKKOS_ENABLE_NEXTSILICON)
namespace Kokkos::Experimental {
class NextSilicon;             ///< NextSilicon execution space.
class NextSiliconSpace;        ///< Memory space on NextSilicon accelerator
class NextSiliconSharedSpace;  ///< Memory migratable between Host and
                               ///< NextSilicon accelerator

namespace Impl {
// NextSilicon implementation of ViewDataHandle which includes support for
// KOKKOS_IMPL_DEREFERENCEABLE. It is instantiated from the ViewMapping class
// only if the View is scalar (i.e. rank == 0), since only scalar Views can
// be marked with KOKKOS_IMPL_DEREFERENCEABLE.
//
// NOTE: This should be implemented properly once we do away with the legacy
// View implementation. Do not merge upstream.
template <class Traits, class Enable = void>
class NextSiliconViewDataHandle;
}  // namespace Impl

}  // namespace Kokkos::Experimental
#endif
#endif
