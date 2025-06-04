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

#ifndef KOKKOS_NEXTSILICON_PARALLEL_REDUCE_TEAM_HPP
#define KOKKOS_NEXTSILICON_PARALLEL_REDUCE_TEAM_HPP

#include <NextSilicon/Kokkos_NextSilicon_Team.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Macros.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ParallelReduce_Range.hpp>

#include <nsapi/intrinsics.h>
#if !defined(KOKKOS_ENABLE_IMPL_NSAPI_UNAVAIL)
#include <nsapi/parallelism.h>
#endif

template <typename Functor, typename ReducerValueType>
class NextSiliconParallelReduceTeamPolicyFunctor {
 public:
  NextSiliconParallelReduceTeamPolicyFunctor(Functor const& functor,
                                             int leagueSize, int teamSize,
                                             void* globalScratchBuffer,
                                             const size_t L0size,
                                             const size_t L1size)
      : functor_(functor),
        leagueSize_(leagueSize),
        teamSize_(teamSize),
        globalScratchBuffer_(globalScratchBuffer),
        L0size_(L0size),
        L1size_(L1size) {
    // For now team size is fixed to 1
    assert(teamSize_ == 1);
  }

  KOKKOS_INLINE_FUNCTION void operator()(int workerId,
                                         ReducerValueType& update) const {
    int league_rank = workerId / teamSize_;
    int team_rank   = workerId % teamSize_;

    char* teamScratchBuffer = static_cast<char*>(globalScratchBuffer_) +
                              league_rank * (L0size_ + L1size_);

    functor_(Kokkos::Impl::NextSiliconTeamMember(
                 league_rank, leagueSize_, team_rank, teamSize_,
                 Kokkos::Impl::NextSiliconTeamMember::scratch_memory_space(
                     teamScratchBuffer, L0size_, teamScratchBuffer + L0size_,
                     L1size_)),
             update);
  }

 private:
  const Functor functor_;
  int leagueSize_;
  int teamSize_;
  void* globalScratchBuffer_;
  size_t L0size_;
  size_t L1size_;
};

template <class CombinedFunctorReducerType, class... Properties>
class Kokkos::Impl::ParallelReduce<CombinedFunctorReducerType,
                                   Kokkos::TeamPolicy<Properties...>,
                                   Kokkos::Experimental::NextSilicon> {
 private:
  using Policy =
      Kokkos::Impl::TeamPolicyInternal<Kokkos::Experimental::NextSilicon,
                                       Properties...>;
  using Member      = typename Policy::member_type;
  using FunctorType = typename CombinedFunctorReducerType::functor_type;
  using ReducerType = typename CombinedFunctorReducerType::reducer_type;

  using value_type   = typename ReducerType::value_type;
  using pointer_type = typename ReducerType::pointer_type;

  CombinedFunctorReducerType m_functor_reducer;
  Policy m_policy;
  pointer_type m_result_ptr;
  bool m_result_ptr_on_device;

 public:
  template <class ViewType>
  ParallelReduce(const CombinedFunctorReducerType& arg_functor_reducer,
                 const Policy& arg_policy, const ViewType& arg_result_view)
      : m_functor_reducer(arg_functor_reducer),
        m_policy(arg_policy),
        m_result_ptr(arg_result_view.data()),
        m_result_ptr_on_device(
            MemorySpaceAccess<Kokkos::Experimental::NextSiliconSpace,
                              typename ViewType::memory_space>::accessible) {}

  void execute() const {
    int leagueSize    = m_policy.league_size();
    int teamSize      = m_policy.team_size();
    const auto L0size = m_policy.scratch_size(
        0);  // TODO: is there a scenario where we must provide team size?
    const auto L1size = m_policy.scratch_size(
        1);  // TODO: is there a scenario where we must provide team size?

    Experimental::Impl::NextSiliconInternal* ns =
        Kokkos::Experimental::NextSilicon{}.impl_internal_space_instance();

    // Make sure there's a scratch allocation big enough for all our teams
    // TODO: support alignment of scratch memory?
    void* scratchData =
        ns->impl_resize_scratch_buffer(leagueSize * (L0size + L1size));

    auto const& functor = m_functor_reducer.get_functor();
    auto const& reducer = m_functor_reducer.get_reducer();

    using WrappedFunctorType =
        NextSiliconParallelReduceTeamPolicyFunctor<FunctorType, value_type>;
    using CombinedWrappedFunctorReducerType =
        CombinedFunctorReducer<WrappedFunctorType, ReducerType>;
    using RangePolicyType = RangePolicy<Experimental::NextSilicon>;

    auto total_range     = leagueSize * teamSize;
    auto wrapped_functor = WrappedFunctorType(functor, leagueSize, teamSize,
                                              scratchData, L0size, L1size);

    View<value_type*, Experimental::NextSilicon::memory_space> tmp_view(
        "tmp_view", reducer.value_count());

    auto range_reducer =
        Kokkos::Impl::ParallelReduce<CombinedWrappedFunctorReducerType,
                                     RangePolicyType,
                                     Experimental::NextSilicon>(
            CombinedWrappedFunctorReducerType(wrapped_functor, reducer),
            RangePolicyType(0, total_range), tmp_view);

    range_reducer.execute();
    reducer.copy(m_result_ptr, tmp_view.data());
  }
};

namespace Kokkos {

// Hierarchical Parallelism -> Team thread level implementation
// FIXME_NEXTSILICON: single-thread implementation
template <typename iType, class Lambda, typename ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(const Impl::TeamThreadRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, const ReducerType& reducer) {
  using value_type     = typename ReducerType::value_type;
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>,
      ReducerType, value_type>::Reducer;

  if (0 == loop_boundaries.team.team_rank()) {
    WrappedReducer wrappedReducer(reducer);
    value_type val;
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    reducer.reference() = val;  // wrappedReducer.reference() = val;
  }
}
template <typename iType, class Lambda, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(const Impl::TeamThreadRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, ValueType& result) {
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>, Lambda,
      ValueType>::Reducer;

  static_assert(std::is_same_v<ValueType, typename WrappedReducer::value_type>);
  if (0 == loop_boundaries.team.team_rank()) {
    ValueType val;
    WrappedReducer wrappedReducer(lambda);
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    result = val;
  }
}

// Hierarchical Parallelism -> Thread vector level implementation
// FIXME_NEXTSILICON: single-vector implementation
template <typename iType, class Lambda, typename ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(const Impl::ThreadVectorRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, const ReducerType& reducer) {
  using value_type     = typename ReducerType::value_type;
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>,
      ReducerType, value_type>::Reducer;

  if (0 ==
      loop_boundaries.team.team_rank() % loop_boundaries.team.vector_length()) {
    WrappedReducer wrappedReducer(reducer);
    value_type val;
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    reducer.reference() = val;  // wrappedReducer.reference() = val;
  }
}
template <typename iType, class Lambda, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(const Impl::ThreadVectorRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, ValueType& result) {
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>, Lambda,
      ValueType>::Reducer;

  static_assert(std::is_same_v<ValueType, typename WrappedReducer::value_type>);
  if (0 ==
      loop_boundaries.team.team_rank() % loop_boundaries.team.vector_length()) {
    ValueType val;
    WrappedReducer wrappedReducer(lambda);
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    result = val;
  }
}

// Hierarchical Parallelism -> Team vector level implementation
// FIXME_NEXTSILICON: single-vector implementation
template <typename iType, class Lambda, typename ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(const Impl::TeamVectorRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, const ReducerType& reducer) {
  using value_type     = typename ReducerType::value_type;
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>,
      ReducerType, value_type>::Reducer;

  if (0 == loop_boundaries.team.team_rank()) {
    WrappedReducer wrappedReducer(reducer);
    value_type val;
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    wrappedReducer.reference() = val;
  }
}
template <typename iType, class Lambda, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(const Impl::TeamVectorRangeBoundariesStruct<
                    iType, Impl::NextSiliconTeamMember>& loop_boundaries,
                const Lambda& lambda, ValueType& result) {
  using WrappedReducer = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::REDUCE,
      TeamPolicy<typename Impl::NextSiliconTeamMember::execution_space>, Lambda,
      ValueType>::Reducer;

  static_assert(std::is_same_v<ValueType, typename WrappedReducer::value_type>);
  if (0 == loop_boundaries.team.team_rank()) {
    ValueType val;
    WrappedReducer wrappedReducer(lambda);
    wrappedReducer.init(&val);

    for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++)
      lambda(i, val);
    wrappedReducer.final(&val);
    result = val;
  }
}

}  // namespace Kokkos

#endif /* #ifndef KOKKOS_NEXTSILICON_PARALLEL_REDUCE_TEAM_HPP */
