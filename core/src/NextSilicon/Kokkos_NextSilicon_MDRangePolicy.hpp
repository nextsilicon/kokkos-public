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
  properties.max_threads               = space.concurrency();
  // FIXME_NEXTSILICON: max_total_tile_size was 256, but in 5.1.0 this value
  // is enforced as a hard limit on user-specified tiles (not just auto-tuned
  // ones). Since NextSilicon has no hardware constraint on tile product,
  // use int::max to avoid rejecting valid user-specified tile configurations.
  properties.max_total_tile_size       = std::numeric_limits<int>::max();
  // NextSilicon has no GPU-style block dimension limits
  properties.max_threads_dimensions[0] = std::numeric_limits<int>::max();
  properties.max_threads_dimensions[1] = std::numeric_limits<int>::max();
  properties.max_threads_dimensions[2] = std::numeric_limits<int>::max();
  return properties;
}

// FIXME_NEXTSILICON: placeholder tile size recommendations
template <>
struct TileSizeRecommended<Experimental::NextSilicon> {
  template <typename Policy>
  static auto get(Policy const& policy) {
    constexpr auto InnerDirection = Policy::inner_direction;
    constexpr int Rank            = Policy::rank;
    using tile_type               = typename Policy::tile_type;

    int default_tile_size         = 2;
    int default_largest_tile_size = 32;
    // FIXME_NEXTSILICON: soft cap for auto-tuned tile product
    int max_total_tile_size       = 256;

    int inner_rank  = (InnerDirection == Iterate::Right) ? Rank - 1 : 0;
    int outer_bound = (InnerDirection == Iterate::Right) ? -1 : Rank;
    int iter_step   = (InnerDirection == Iterate::Right) ? -1 : 1;

    tile_type recommended_tile_sizes{};
    int prod_tile_size = 1;
    for (int i = inner_rank; i != outer_bound; i += iter_step) {
      int rank_tile_size = 1;
      if (i == inner_rank) {
        auto inner_work_range =
            policy.m_upper[inner_rank] - policy.m_lower[inner_rank];
        rank_tile_size =
            std::min<int>(std::max<int>(inner_work_range, 1),
                          default_largest_tile_size);
      } else if (prod_tile_size * default_tile_size <= max_total_tile_size) {
        rank_tile_size = default_tile_size;
      }
      prod_tile_size *= rank_tile_size;
      recommended_tile_sizes[i] = rank_tile_size;
    }
    return recommended_tile_sizes;
  }
};

// Settings for TeamMDRangePolicy
template <typename Rank, TeamMDRangeThreadAndVector ThreadAndVector>
struct ThreadAndVectorNestLevel<Rank, Experimental::NextSilicon, ThreadAndVector>
    : AcceleratorBasedNestLevel<Rank, ThreadAndVector> {};

}  // Namespace Impl
} // namespace Kokkos
#endif
