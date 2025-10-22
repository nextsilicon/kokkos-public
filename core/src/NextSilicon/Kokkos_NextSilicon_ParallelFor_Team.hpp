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

/*! \brief Team Parallel constructs for NextSilicon.
FIXME_NEXTSILICON: Currently implemented by using one range-policy iteration to
execute each team, AND team size = 1 and vector size = 1. The hierarchical
connstructs are written to support variable-sized teams and vectors that will be
mapped onto a 1D iteration space, to serve as a signpost for future
implementation work.

Assuming for a requested team size M and vector size N, at least M * N
underlying "threads" will be launched.

The team rank of a hardware thread is T / N
The vector rank of a hardware thread is T % N
*/

#ifndef KOKKOS_NEXTSILICON_PARALLEL_FOR_TEAM_HPP
#define KOKKOS_NEXTSILICON_PARALLEL_FOR_TEAM_HPP

#include <NextSilicon/Kokkos_NextSilicon_Team.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>

#include <nsapi/intrinsics.h>
#include <nsapi/parallelism.hpp>

template <typename Member, typename LeagueIndexType, typename Functor>
class NextSiliconParallelForTeamPolicyFunctor {
 public:
  NextSiliconParallelForTeamPolicyFunctor(Functor const& functor,
                                          const LeagueIndexType leagueSize,
                                          const LeagueIndexType teamSize,
                                          void* globalScratchBuffer,
                                          const size_t L0size,
                                          const size_t L1size)
      : functor_(functor),
        leagueSize_(leagueSize),
        teamSize_(teamSize),
        globalScratchBuffer_(globalScratchBuffer),
        L0size_(L0size),
        L1size_(L1size) {}

  KOKKOS_INLINE_FUNCTION void operator()(
      const LeagueIndexType globalLeagueId) const {
    // league rank calculation
    const LeagueIndexType leagueRank = globalLeagueId / teamSize_;
    // team rank calculation
    const LeagueIndexType teamRank = globalLeagueId % teamSize_;

    char* teamScratchBuffer = static_cast<char*>(globalScratchBuffer_) +
                              leagueRank * (L0size_ + L1size_);

    using scratch_memory_space = typename Member::scratch_memory_space;

    functor_(
        Member(leagueRank, leagueSize_, teamRank, teamSize_,
               scratch_memory_space(teamScratchBuffer, L0size_,
                                    teamScratchBuffer + L0size_, L1size_)));
  }

 private:
  const Functor functor_;
  LeagueIndexType leagueSize_;
  LeagueIndexType teamSize_;
  void* globalScratchBuffer_;
  size_t L0size_;
  size_t L1size_;
};

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------
// Hierarchical Parallelism -> Team level implementation
template <class FunctorType, class... Properties>
class Kokkos::Impl::ParallelFor<FunctorType, Kokkos::TeamPolicy<Properties...>,
                                Kokkos::Experimental::NextSilicon> {
 private:
  using Policy =
      Kokkos::Impl::TeamPolicyInternal<Kokkos::Experimental::NextSilicon,
                                       Properties...>;
  using Member = typename Policy::member_type;

  FunctorType m_functor;
  const Policy m_policy;

 public:
  // Invoke one RangePolicy parallel_for iteration per team
  inline void execute() const {
    // FIXME_NEXTSILICON:
    // This is mostly just a bunch of machinery to convert a TeamPolicy
    // parallel_for into a Range policy parallel_for. Ultimately we probably
    // want to use some NS APIs here to group a team of threads, get a slice of
    // local scratch memory, etc.

    const auto leagueSize = m_policy.league_size();
    const auto teamSize   = m_policy.team_size();
    const auto totalThreads =
        leagueSize * teamSize;  // total number of threads in the parallel_for

    const auto L0size =
        m_policy.scratch_size(0, teamSize) +
        FunctorTeamShmemSize<FunctorType>::value(m_functor, teamSize);

    const auto L1size = m_policy.scratch_size(1, teamSize);

    Experimental::Impl::NextSiliconInternal* ns =
        Kokkos::Experimental::NextSilicon{}.impl_internal_space_instance();

    // Make sure there's a scratch allocation big enough for all our teams
    // TODO: support alignment of scratch memory?
    // TODO: Move L0 to local allocation. L1 can stay in global.
    void* scratchData =
        ns->impl_resize_scratch_buffer(leagueSize * (L0size + L1size));

    Kokkos::Experimental::Impl::FunctorAdapter<FunctorType, Policy>
        wrappedFunctor{m_functor};

    NextSiliconParallelForTeamPolicyFunctor<Member, decltype(leagueSize),
                                            decltype(wrappedFunctor)>
        op(wrappedFunctor, leagueSize, teamSize, scratchData, L0size, L1size);
    Kokkos::parallel_for(totalThreads, op);
  }

  inline ParallelFor(const FunctorType& arg_functor, Policy arg_policy)
      : m_functor(arg_functor), m_policy(arg_policy) {}
};

namespace Kokkos {

// Hierarchical Parallelism -> Team thread level implementation
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamThreadRangeBoundariesStruct<
        iType, Impl::NextSiliconTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  iType threadIdx = loop_boundaries.team.team_rank();
  iType j_start   = threadIdx + loop_boundaries.start;
  iType j_end     = loop_boundaries.end;
  iType j_step    = loop_boundaries.team.team_size();
  for (iType j = j_start; j < j_end; j += j_step) {
    lambda(j);
  }
}

// Hierarchical Parallelism -> Thread vector level implementation
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::NextSiliconTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  iType j_start = loop_boundaries.start;
  iType j_end   = loop_boundaries.end;
  for (iType j = j_start; j < j_end; ++j) {
    lambda(j);
  }
}

// Hierarchical Parallelism -> Team vector level implementation
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<
        iType, Impl::NextSiliconTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  iType team_chunk_size = loop_boundaries.end - loop_boundaries.start;
  iType thread_chunk_size =
      (team_chunk_size + loop_boundaries.team.team_size() - 1) /
      loop_boundaries.team.team_size();
  iType j_start = loop_boundaries.start +
                  loop_boundaries.team.team_rank() * thread_chunk_size;
  iType j_end = (j_start + thread_chunk_size) > loop_boundaries.end
                    ? loop_boundaries.end
                    : (j_start + thread_chunk_size);
  for (iType j = j_start; j < j_end; ++j) {
    lambda(j);
  }
}

}  // namespace Kokkos

#endif /* #ifndef KOKKOS_NEXTSILICON_PARALLEL_FOR_TEAM_HPP */
