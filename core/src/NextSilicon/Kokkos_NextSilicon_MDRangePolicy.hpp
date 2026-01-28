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

#ifndef KOKKOS_NEXTSILICON_MDRANGE_POLICY_HPP
#define KOKKOS_NEXTSILICON_MDRANGE_POLICY_HPP

#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <KokkosExp_MDRangePolicy.hpp>

namespace Kokkos {

template <>
struct default_outer_direction<Experimental::NextSilicon> {
  using type                     = Iterate;
  static constexpr Iterate value = Iterate::Left;
};

template <>
struct default_inner_direction<Experimental::NextSilicon> {
  using type                     = Iterate;
  static constexpr Iterate value = Iterate::Left;
};

namespace Impl {

// Settings for MDRangePolicy
// FIXME_NEXTSILICON: this is a placeholder for the actual tile size properties
template <>
inline TileSizeProperties get_tile_size_properties<Experimental::NextSilicon>(
    const Experimental::NextSilicon& space) {
  TileSizeProperties properties;
  properties.max_threads = space.concurrency();
  properties.default_largest_tile_size = 32;
  properties.default_tile_size         = 2;
  properties.max_total_tile_size       = 256;
  return properties;
}

// Settings for TeamMDRangePolicy
template <typename Rank, TeamMDRangeThreadAndVector ThreadAndVector>
struct ThreadAndVectorNestLevel<Rank, Experimental::NextSilicon, ThreadAndVector>
    : AcceleratorBasedNestLevel<Rank, ThreadAndVector> {};

}  // Namespace Impl
} // namespace Kokkos
#endif
