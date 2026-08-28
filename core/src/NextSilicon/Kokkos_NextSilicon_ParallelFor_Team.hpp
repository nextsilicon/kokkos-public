// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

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

#include <Kokkos_Parallel.hpp>
#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Team.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>
#include <mutex>
#include <sstream>

template <typename Member, typename LeagueIndexType, typename Functor>
class NextSiliconParallelForTeamPolicyFunctor {
 public:
  NextSiliconParallelForTeamPolicyFunctor(Functor const& functor,
                                          const LeagueIndexType leagueSize,
                                          void* globalScratchBuffer,
                                          const size_t L0size,
                                          const size_t L1size)
      : functor_(functor),
        leagueSize_(leagueSize),
        globalScratchBuffer_(globalScratchBuffer),
        L0size_(L0size),
        L1size_(L1size) {}

  KOKKOS_INLINE_FUNCTION void operator()(
      const LeagueIndexType leagueRank) const {
    char* teamScratchBuffer = static_cast<char*>(globalScratchBuffer_) +
                              leagueRank * (L0size_ + L1size_);

    using scratch_memory_space = typename Member::scratch_memory_space;

    functor_(
        Member(leagueRank, leagueSize_,
               scratch_memory_space(teamScratchBuffer, L0size_,
                                    teamScratchBuffer + L0size_, L1size_)));
  }

 private:
  const Functor functor_;
  LeagueIndexType leagueSize_;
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
    // Acquire the device for potential handoff before kernel execution begins
    const std::lock_guard<std::recursive_mutex> device_lock =
        this->m_policy.space().impl_internal_space_instance()->lock_device();

    // FIXME_NEXTSILICON: when hierarchical parallel_for available in NextAPI,
    // use that here instead

    const auto leagueSize = m_policy.league_size();

    const auto L0size =
        m_policy.scratch_size(0, 1 /*team size */) +
        FunctorTeamShmemSize<FunctorType>::value(m_functor, 1 /*team size */);

    const auto L1size = m_policy.scratch_size(1, 1 /*team size */);

    Experimental::Impl::NextSiliconInternal* ns =
        Kokkos::Experimental::NextSilicon{}.impl_internal_space_instance();

    // Make sure there's a scratch allocation big enough for all our teams
    // FIXME_NEXTSILICON: Move L0 to local allocation. L1 can stay in global.
    void* scratchData =
        ns->impl_resize_scratch_buffer(leagueSize * (L0size + L1size));

    Kokkos::Experimental::Impl::FunctorAdapter<FunctorType, Policy>
        wrappedFunctor{m_functor};

    NextSiliconParallelForTeamPolicyFunctor<Member, decltype(leagueSize),
                                            decltype(wrappedFunctor)>
        op(wrappedFunctor, leagueSize, scratchData, L0size, L1size);
    Kokkos::parallel_for(leagueSize, op);
  }

  inline ParallelFor(const FunctorType& arg_functor, Policy arg_policy)
      : m_functor(arg_functor), m_policy(arg_policy) {
    // Team size is always 1 on the NextSilicon backend.
    const size_t level0_scratch =
        m_policy.scratch_size(0, 1 /* team size */) +
        FunctorTeamShmemSize<FunctorType>::value(m_functor, 1 /* team size */);
    if (level0_scratch > static_cast<size_t>(Policy::scratch_size_max(0))) {
      std::stringstream error;
      error << "Kokkos::parallel_for<NextSilicon>: Requested too much scratch "
               "memory on level 0. Requested: "
            << level0_scratch << ", Maximum: " << Policy::scratch_size_max(0);
      Kokkos::Impl::throw_runtime_exception(error.str());
    }
    const size_t level1_scratch = m_policy.scratch_size(1, 1 /* team size */);
    if (level1_scratch > static_cast<size_t>(Policy::scratch_size_max(1))) {
      std::stringstream error;
      error << "Kokkos::parallel_for<NextSilicon>: Requested too much scratch "
               "memory on level 1. Requested: "
            << level1_scratch << ", Maximum: " << Policy::scratch_size_max(1);
      Kokkos::Impl::throw_runtime_exception(error.str());
    }
  }
};

namespace Kokkos {

// Hierarchical Parallelism -> Team thread level implementation
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamThreadRangeBoundariesStruct<
        iType, Impl::NextSiliconTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  iType j_start = loop_boundaries.start;
  iType j_end   = loop_boundaries.end;
  for (iType j = j_start; j < j_end; ++j /* team size 1 */) {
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
  for (iType j = j_start; j < j_end; ++j /* vector size 1 */) {
    lambda(j);
  }
}

// Hierarchical Parallelism -> Team vector level implementation
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<
        iType, Impl::NextSiliconTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  iType j_start = loop_boundaries.start;
  iType j_end   = loop_boundaries.end;  // team size 1: full range per thread
  for (iType j = j_start; j < j_end; ++j) {
    lambda(j);
  }
}

}  // namespace Kokkos

#endif /* #ifndef KOKKOS_NEXTSILICON_PARALLEL_FOR_TEAM_HPP */
