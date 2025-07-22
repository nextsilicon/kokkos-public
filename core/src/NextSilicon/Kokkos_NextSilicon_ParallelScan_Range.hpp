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

#ifndef KOKKOS_NEXTSILICON_PARALLEL_SCAN_RANGE_HPP
#define KOKKOS_NEXTSILICON_PARALLEL_SCAN_RANGE_HPP

#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Macros.hpp>
#include <Kokkos_Parallel.hpp>
#include <nsapi/intrinsics.h>
#include <nsapi/parallelism.h>
#include <type_traits>
#include <iostream>

namespace Kokkos::Impl {

// Each member of a team does part of input array
constexpr static uint32_t TEAM_SIZE = 64 * 1024;  // 64K

// Let threads reduce the problem by at least factor of MIN_CHUNK_SIZE
// In case of smaller inputs.
constexpr static uint32_t MIN_CHUNK_SIZE = 100;

// FIXME_NEXTSILICON: This is a single-threaded host CPU implementation of
// Kokkos::parallel_scan. This only works with Next Silicon
// transparently-migratable memory, and is intended as a temporary (but correct)
// implementation of parallel_scan so applications that use it can be compiled
// and run against the new backend with bad performance.
template <class Functor, class GivenValueType, class... Traits>
class ParallelScanNextSiliconHostPlaceholder {
 protected:
  using Policy = Kokkos::RangePolicy<Traits...>;
  using Analysis =
      Kokkos::Impl::FunctorAnalysis<Kokkos::Impl::FunctorPatternInterface::SCAN,
                                    Policy, Functor, GivenValueType>;
  using PointerType = typename Analysis::pointer_type;
  using ValueType   = typename Analysis::value_type;
  using MemberType  = typename Policy::member_type;
  using IndexType   = typename Policy::index_type;
  Functor m_functor;
  Policy m_policy;
  ValueType* m_result_ptr;

 public:
  ParallelScanNextSiliconHostPlaceholder(Functor const& arg_functor,
                                         Policy const& arg_policy,
                                         ValueType* arg_result_ptr)
      : m_functor(arg_functor),
        m_policy(arg_policy),
        m_result_ptr(arg_result_ptr) {}

  void execute() const {
    const IndexType begin = m_policy.begin();
    const IndexType end   = m_policy.end();
    const Kokkos::Experimental::Impl::FunctorAdapter<Functor, Policy> functor(
        m_functor);
    typename Analysis::Reducer final_reducer(m_functor);

    ValueType update;
    final_reducer.init(&update);
    for (IndexType i = begin; i < end; ++i) {
      functor(i, update, /*final*/ true);
    }
    if (m_result_ptr) {
      *m_result_ptr = update;
    }
  }
};

template <class Functor, class GivenValueType, class... Traits>
class ParallelScanNextSilicon {
 protected:
  using ExecSpace   = Kokkos::Experimental::NextSilicon;
  using MemorySpace = typename ExecSpace::memory_space;
  using Policy      = Kokkos::RangePolicy<Traits...>;
  using WorkTag     = typename Policy::work_tag;
  using WorkRange   = typename Policy::WorkRange;
  using Analysis =
      Kokkos::Impl::FunctorAnalysis<Kokkos::Impl::FunctorPatternInterface::SCAN,
                                    Policy, Functor, GivenValueType>;
  using PointerType   = typename Analysis::pointer_type;
  using ReferenceType = typename Analysis::reference_type;
  using ValueType     = typename Analysis::value_type;
  using MemberType    = typename Policy::member_type;
  using IndexType     = typename Policy::index_type;

  Functor m_functor;
  Policy m_policy;
  ValueType* m_result_ptr;

  inline static void scan_range(const Functor& functor, const WorkRange& range,
                                ValueType* update, const bool final) {
    const auto iend = range.end();

    if constexpr (std::is_void_v<WorkTag>) {
      for (auto iwork = range.begin(); iwork < iend; ++iwork) {
        functor(iwork, *update, final);
      }
    } else {
      const WorkTag t{};

      for (auto iwork = range.begin(); iwork < iend; ++iwork) {
        functor(t, iwork, *update, final);
      }
    }
  }

 public:
  ParallelScanNextSilicon(Functor const& arg_functor, Policy const& arg_policy,
                          ValueType* arg_result_ptr)
      : m_functor(arg_functor),
        m_policy(arg_policy),
        m_result_ptr(arg_result_ptr) {}

  __attribute__((noinline)) void execute() const {
    typename Analysis::Reducer final_reducer(m_functor);

    uint32_t max_team_size = TEAM_SIZE;
    size_t scratch_memory_byte_size =
        2 * max_team_size * sizeof(ValueType) * final_reducer.value_count();

    // TODO: Cache this allocation in the instance
    ValueType* tmp_values = reinterpret_cast<ValueType*>(
        MemorySpace().allocate(scratch_memory_byte_size));

    execute_internal(tmp_values, final_reducer);

    MemorySpace().deallocate(tmp_values, scratch_memory_byte_size);
  }

 private:
  __attribute__((noinline)) void execute_internal(
      ValueType* tmp_values,
      const typename Analysis::Reducer& final_reducer) const {
    const IndexType input_count = m_policy.end() - m_policy.begin() + 1;

    if (input_count == 0) return;

    uint32_t team_size = TEAM_SIZE;
    uint32_t team_size_limit =
        (input_count + MIN_CHUNK_SIZE - 1) / MIN_CHUNK_SIZE;

    if (team_size > team_size_limit) {
      team_size = team_size_limit;
    }

    IndexType begin      = 0;
    IndexType end        = team_size;
    IndexType chunk_size = 1;

    // typename Analysis::Reducer final_reducer1(m_functor);
#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD
    nsapi::experimental::parallel_for<
        nsapi::experimental::work_distribution::STATIC>(
        begin, end, microtask_initial_run, team_size, &m_functor,
        &final_reducer, &m_policy, tmp_values);
#else
    nsapi::experimental::parallel_for(
        begin, end, microtask_initial_run, team_size, &m_functor,
        &final_reducer, &m_policy, tmp_values);
#endif

    scan_tmp_values(final_reducer, tmp_values, team_size);

#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD
    nsapi::experimental::parallel_for<
        nsapi::experimental::work_distribution::STATIC>(
        begin, end, microtask_final_run, team_size, &m_functor,
        &final_reducer, &m_policy, tmp_values);
#else
    nsapi::experimental::parallel_for(
        begin, end, microtask_final_run, team_size, &m_functor,
        &final_reducer, &m_policy, tmp_values);
#endif

    const auto value_count = final_reducer.value_count();

    if (m_result_ptr) {
      ValueType* final_update =
          tmp_values + 2 * team_size * value_count - value_count;

      for (int i = 0; i < value_count; i++) m_result_ptr[i] = final_update[i];
    }
  }

  static void microtask_initial_run(
      IndexType thread_index, uint32_t team_size, const Functor* functor,
      const typename Analysis::Reducer* final_reducer, const Policy* policy,
      ValueType* tmp_values) {
    // Communicate to the compiler that the functor is a immutable and thread
    // invariant for the duration of the microtask.
    Kokkos::Experimental::Impl::
        __ns_immutable_thread_invariant_parameter_struct(functor);

    auto value_count = final_reducer->value_count();
    const WorkRange range(*policy, thread_index, team_size);

    ValueType* update = tmp_values + 2 * thread_index * value_count;

    // In initial run we are initializing update variable
    final_reducer->init(update);

    scan_range(*functor, range, update, /*final*/ false);
  }

  static void scan_tmp_values(const typename Analysis::Reducer& final_reducer,
                              ValueType* tmp_values, uint32_t team_size) {
    ValueType* ptr_prev = nullptr;
    auto value_count    = final_reducer.value_count();

    for (int i = 0; i < team_size; ++i) {
      ValueType* ptr = tmp_values + 2 * i * value_count;

      if (i) {
        for (int j = 0; j < value_count; ++j) {
          ptr[j + value_count] = ptr_prev[j + value_count];
        }

        final_reducer.join(ptr + value_count, ptr_prev);
      } else {
        final_reducer.init(ptr + value_count);
      }

      ptr_prev = ptr;
    }
  }

  static void microtask_final_run(
      IndexType thread_index, uint32_t team_size, const Functor* functor,
      const typename Analysis::Reducer* final_reducer, const Policy* policy,
      ValueType* tmp_values) {
    // Communicate to the compiler that the functor is a immutable and thread
    // invariant for the duration of the microtask.
    Kokkos::Experimental::Impl::
        __ns_immutable_thread_invariant_parameter_struct(functor);

    auto value_count = final_reducer->value_count();
    const WorkRange range(*policy, thread_index, team_size);

    ValueType* update =
        tmp_values + 2 * thread_index * value_count + value_count;
    scan_range(*functor, range, update, /*final*/ true);
  }
};

}  // namespace Kokkos::Impl

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------

template <class Functor, class... Traits>
class Kokkos::Impl::ParallelScan<Functor, Kokkos::RangePolicy<Traits...>,
                                 Kokkos::Experimental::NextSilicon>
    : public ParallelScanNextSilicon<Functor, void, Traits...> {
  using base_t    = ParallelScanNextSilicon<Functor, void, Traits...>;
  using IndexType = typename base_t::IndexType;

 public:
  ParallelScan(const Functor& arg_functor,
               const typename base_t::Policy& arg_policy)
      : base_t(arg_functor, arg_policy, nullptr) {}
};

template <class FunctorType, class ReturnType, class... Traits>
class Kokkos::Impl::ParallelScanWithTotal<
    FunctorType, Kokkos::RangePolicy<Traits...>, ReturnType,
    Kokkos::Experimental::NextSilicon>
    : public ParallelScanNextSilicon<FunctorType, ReturnType, Traits...> {
  using base_t = ParallelScanNextSilicon<FunctorType, ReturnType, Traits...>;

 public:
  template <class ViewType>
  ParallelScanWithTotal(const FunctorType& arg_functor,
                        const typename base_t::Policy& arg_policy,
                        const ViewType& arg_result_view)
      : base_t(arg_functor, arg_policy, arg_result_view.data()) {}
};

#endif
