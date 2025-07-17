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
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ScheduleType.hpp>
#include <NextSilicon/Kokkos_NextSilicon_DeepCopy.hpp>
#include <nsapi/intrinsics.h>
#include <nsapi/parallelism.h>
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
  using ExecSpace   = Kokkos::Experimental::NextSilicon;
  using MemorySpace = typename ExecSpace::memory_space;
  using Policy      = RangePolicy<Traits...>;
  using WorkTag     = typename Policy::work_tag;
  using WorkRange   = typename Policy::WorkRange;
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

  __attribute__((noinline)) void execute() const {
    auto const begin = m_policy.begin();
    auto const end   = m_policy.end();

    auto const& functor = m_functor_reducer.get_functor();
    auto const& reducer = m_functor_reducer.get_reducer();

    if (end <= begin) {
      ValueType val[reducer.value_count()];
      reducer.init(val);
      reducer.copy(m_result_ptr, val);
      return;
    }

    const auto num_iterations = end - begin;
    uint32_t max_team_size    = 64 * 1024;

    size_t scratch_memory_byte_size =
        max_team_size * sizeof(ValueType) * reducer.value_count();

    // TODO: Cache this allocation in the instance
    ValueType* values = reinterpret_cast<ValueType*>(
        MemorySpace().allocate(scratch_memory_byte_size));

    uint32_t* counter =
        reinterpret_cast<uint32_t*>(MemorySpace().allocate(sizeof(uint32_t)));
    // TODO: When moved to fixed allocation in instance, memset once.
    *counter = 0;

    execute_internal(num_iterations, values, counter);

    // Final result is at the begining of values array
    DeepCopyDeviceNextSilicon(m_result_ptr, values,
                              sizeof(ValueType) * reducer.value_count());

    // TODO: When moving to instance memory, don't deallocate
    MemorySpace().deallocate(values, scratch_memory_byte_size);
    MemorySpace().deallocate(counter, sizeof(*counter));

    // TODO: Fence if !m_result_ptr_on_device - not needed for now as
    // nsapi_team_spawn is always sync.
  }

 private:
  __attribute__((noinline)) void execute_internal(IndexType num_iterations,
                                                  ValueType* values,
                                                  uint32_t* counter) const {
    auto const& functor = m_functor_reducer.get_functor();
    auto const& reducer = m_functor_reducer.get_reducer();

    // uint32_t team_size = 1024;
    uint32_t team_size = nsapi_team_get_optimal_size(
        reinterpret_cast<void*>(microtask), num_iterations);

    nsapi_team_spawn(
        microtask, team_size,
        /* memory_size */ 0,
        nsapi_team_dimensions{static_cast<uint64_t>(num_iterations)}, &functor,
        &reducer, &m_policy, values, counter);
  }

  static void microtask(const FunctorType* functor, const ReducerType* reducer,
                        const Policy* policy, ValueType* result_arr,
                        uint32_t* counter) {
    // Communicate to the compiler that the functor is a immutable and thread
    // invariant for the duration of the microtask.
    Kokkos::Experimental::Impl::
        __ns_immutable_thread_invariant_parameter_struct(functor);

    auto value_count = reducer->value_count();
// Stack allocated intermediate values used during reduction. This
// declaration is intentionally placed at the beginning of the function in
// order to trigger SROA/mem2reg LLVM optimization which only takes into
// account stack allocations in the first basic block.
//
// Furthermore, since MLIR SROA can promote allocas missed by LLVM SROA,
// and it only works on typed allocas (for now), we need to use a VLA
// instead of `alloca` call, because VLAs produce typed allocas in the IR.
//
// This, of course, only works if `value_count` is a compile time constant.
// If it's dynamic, SROA cannot reason about it.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wvla-extension"
    ValueType interm_values[value_count];
#pragma clang diagnostic pop

    uint32_t thread_index = nsapi_team_get_thread_index();
    uint32_t team_size    = nsapi_team_get_team_size();

    WorkRange range(*policy, thread_index, team_size);
    const auto ibeg = range.begin();
    const auto iend = range.end();

    ReferenceType ref = reducer->init(interm_values);

    for (auto i = ibeg; i < iend; ++i) {
      if constexpr (std::is_void_v<WorkTag>) {
        (*functor)(i, ref);
      } else {
        (*functor)(WorkTag{}, i, ref);
      }
    }

    reducer->copy(&result_arr[thread_index * value_count], interm_values);

    uint32_t counter_val = __atomic_add_fetch(counter, 1, __ATOMIC_ACQ_REL);
    if (counter_val < team_size) {
      return;
    }

    // Last thread to contribute reduction value (i.e counter got to team_size)
    *counter = 0;

    for (uint32_t i = 1; i < team_size; ++i) {
      reducer->join(&result_arr[0], &result_arr[i * value_count]);
    }
    reducer->final(&result_arr[0]);
  }
};

#endif  // KOKKOS_NEXTSILICON_PARALLELREDUCE_RANGE_HPP
