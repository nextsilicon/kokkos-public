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

#ifndef KOKKOS_NEXTSILICON_PARALLELREDUCE_RANGE_HPP
#define KOKKOS_NEXTSILICON_PARALLELREDUCE_RANGE_HPP

#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Macros.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ParallelReduce.hpp>
#include <Kokkos_Parallel.hpp>
#include <type_traits>
#include <cstdint>

namespace Kokkos::Experimental::Impl {

// primary template: catch-all non-implemented custom reducers
template <class Functor, class Reducer, class Policy,
          bool = std::is_arithmetic_v<typename Reducer::value_type>>
struct NextSiliconParallelReduceHelper {
  NextSiliconParallelReduceHelper(Functor const&, Reducer const&,
                                  Policy const&) {
    static_assert(
        Kokkos::Impl::always_false<Functor>::value,
        "NextSilicon parallel_reduce not implemented for this value_type");
  }
};

}  // namespace Kokkos::Experimental::Impl

template <class CombinedFunctorReducerType, class... Traits>
class Kokkos::Impl::ParallelReduce<CombinedFunctorReducerType,
                                   Kokkos::RangePolicy<Traits...>,
                                   Kokkos::Experimental::NextSilicon> {
  using Policy      = RangePolicy<Traits...>;
  using IndexType   = typename Policy::index_type;
  using FunctorType = typename CombinedFunctorReducerType::functor_type;
  using ReducerType = typename CombinedFunctorReducerType::reducer_type;

  using Pointer       = typename ReducerType::pointer_type;
  using ValueType     = typename ReducerType::value_type;
  using ReferenceType = typename ReducerType::reference_type;

  CombinedFunctorReducerType m_functor_reducer;
  Policy m_policy;
  Pointer m_result_ptr;
  bool m_result_ptr_on_device;

 public:
  template <class ViewType>
  ParallelReduce(CombinedFunctorReducerType const& functor_reducer,
                 Policy const& policy, ViewType const& result)
      : m_functor_reducer(functor_reducer),
        m_policy(policy),
        m_result_ptr(result.data()),
        // FIXME_NEXTSILICON should be true if ViewType::memory_space can
        // access NextSiliconSpace
        m_result_ptr_on_device(
            MemorySpaceAccess<Kokkos::Experimental::NextSiliconSpace,
                              typename ViewType::memory_space>::accessible) {}

  void execute() const {
    NextSiliconParallelReduceImpl<CombinedFunctorReducerType, Traits...> impl(
        m_functor_reducer, m_policy, m_result_ptr, m_result_ptr_on_device);
    impl.execute();
  }
};

#endif  // KOKKOS_NEXTSILICON_PARALLELREDUCE_RANGE_HPP
