// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_PARALLEL_REDUCE_HPP
#define KOKKOS_NEXTSILICON_PARALLEL_REDUCE_HPP

#include <type_traits>
#include <cstdint>
#include <mutex>
#include <Kokkos_Parallel.hpp>
#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_DeepCopy.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Macros.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ScheduleType.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>
#include <nextapi/parallelism.hpp>

namespace Kokkos::Impl {

template <class CombinedFunctorReducerType, class... Traits>
struct NextSiliconParallelReduceImpl {
  using ExecSpace   = Kokkos::Experimental::NextSilicon;
  using MemorySpace = typename ExecSpace::memory_space;
  using Policy      = RangePolicy<Traits...>;
  using IndexType   = typename Policy::index_type;
  using WorkRange   = typename Policy::WorkRange;
  using WorkTag     = typename Policy::work_tag;
  using FunctorType = typename CombinedFunctorReducerType::functor_type;
  using ReducerType = typename CombinedFunctorReducerType::reducer_type;

  using Pointer       = typename ReducerType::pointer_type;
  using ValueType     = typename ReducerType::value_type;
  using ReferenceType = typename ReducerType::reference_type;

  // FIXME_NEXTSILICON: this is a workaround for the fact that
  // get_optimal_team_size() always returns 1 when running on host.
  constexpr static uint32_t TEAM_SIZE       = 16 * 1024;  // 16K
  constexpr static uint32_t SMALL_TEAM_SIZE = 100;

  constexpr static uint32_t MIN_SCRATCH_SIZE        = 4 * 1024 * 1024;  // 4 MB
  constexpr static uint32_t SCRATCH_ALLOC_ALIGNMENT = 64;

  CombinedFunctorReducerType m_functor_reducer;
  Policy m_policy;
  Pointer m_result_ptr;
  bool m_result_ptr_on_device;

  NextSiliconParallelReduceImpl(
      CombinedFunctorReducerType const& functor_reducer, Policy const& policy,
      Pointer result_ptr, bool result_ptr_on_device)
      : m_functor_reducer(functor_reducer),
        m_policy(policy),
        m_result_ptr(result_ptr),
        m_result_ptr_on_device(result_ptr_on_device) {}

  void execute() const {
    // Acquire the device for potential handoff before kernel execution begins
    const std::lock_guard<std::recursive_mutex> device_lock =
        this->m_policy.space().impl_internal_space_instance()->lock_device();

    IndexType begin = m_policy.begin();
    IndexType end   = m_policy.end();

    const auto& reducer      = m_functor_reducer.get_reducer();
    IndexType num_iterations = end - begin;

    if (end <= begin) {
      num_iterations = 0;
    }

    // Calculate optimal team size
    uint32_t team_size = TEAM_SIZE;

    // For small number of iterations spawn smaller team_size.
    uint32_t team_size_limit =
        (num_iterations + (SMALL_TEAM_SIZE - 1)) / (SMALL_TEAM_SIZE);

    if (team_size > team_size_limit) team_size = team_size_limit;

    // Even if num_iterations 0, set team_size to at least 1 to handle the
    // case where we need to init/final the result_ptr.
    if (team_size == 0) team_size = 1;

    const auto value_count = reducer.value_count();

    size_t result_arr_size = Experimental::align_to_multiple(
        team_size * sizeof(ValueType) * value_count, SCRATCH_ALLOC_ALIGNMENT);

    const size_t default_reducer_values_size = Experimental::align_to_multiple(
        sizeof(ValueType) * value_count, SCRATCH_ALLOC_ALIGNMENT);

    // Leave place in scratch memory for default reducer values and cloned
    // driver
    size_t scratch_memory_byte_size =
        result_arr_size + default_reducer_values_size +
        sizeof(NextSiliconParallelReduceImpl<CombinedFunctorReducerType,
                                             Traits...>);

    // FIXME: Allocating less than 4MB (on NextSiliconSharedSpace) degrades the
    // performance significantly.
    scratch_memory_byte_size = Experimental::align_to_multiple(
        scratch_memory_byte_size, MIN_SCRATCH_SIZE);

    // Retrieve the scratch buffer.
    // FIXME_NEXTSILICON: use correct instance when multiple instances are
    // supported
    uint8_t* scratch_data = static_cast<uint8_t*>(

        Kokkos::Experimental::Impl::NextSiliconInternal::default_instance
            ->impl_resize_reduce_scratch_buffer(scratch_memory_byte_size));

    ValueType* const result_arr = reinterpret_cast<ValueType*>(scratch_data);
    scratch_data += result_arr_size;

    // Allocate default reducer values in HBM scratch so RISC workers can read
    // across the parallel region boundary without accessing the control
    // thread's stack frame.
    ValueType* const default_reducer_values =
        reinterpret_cast<ValueType*>(scratch_data);
    scratch_data += default_reducer_values_size;

    // Handle case with no iterations
    if (end <= begin) {
      ValueType* ptr = (m_result_ptr)
                           ? m_result_ptr
                           : reinterpret_cast<ValueType*>(result_arr);

      reducer.init(ptr);
      reducer.final(ptr);
      return;
    }

    // Clone the driver before going into the handoff function.
    // This prevents the stack from getting migrated into device.
    // Clone drivers to scratch memory since its already on device
    auto* cloned_driver = new (scratch_data)
        NextSiliconParallelReduceImpl<CombinedFunctorReducerType, Traits...>(
            *this);

    cloned_driver->execute_internal(team_size,
                                    reinterpret_cast<ValueType*>(result_arr),
                                    default_reducer_values);

    // Final result is at the begining of values array
    if (m_result_ptr) {
      DeepCopyDeviceNextSilicon(m_result_ptr, result_arr,
                                sizeof(ValueType) * reducer.value_count());
    }

    // Explicitelly call desctructor for clonned driver since for placement new
    // we cannot call delete
    cloned_driver->~NextSiliconParallelReduceImpl<CombinedFunctorReducerType,
                                                  Traits...>();

    // TODO: Fence if !result_ptr_on_device - not needed for now as
    // nextapi::parallel_for is always sync.
  }

  [[next::location(risc)]] __attribute__((noinline)) void execute_internal(
      uint32_t team_size, ValueType* result_arr,
      ValueType* default_reducer_values) const {
    const auto& functor = m_functor_reducer.get_functor();
    const auto& reducer = m_functor_reducer.get_reducer();

    IndexType begin      = 0;
    IndexType end        = team_size;
    IndexType chunk_size = 1;

    {
      // Set the thread's semantic execution space to device
      //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed
      //   description of the mechanism and rationale.
      NextSiliconThreadSpaceGuard thread_guard{};
      reducer.init(default_reducer_values);
    }

    nextapi::parallel_for<nextapi::work_distribution::STATIC>(
        begin, end, {.chunk_size = chunk_size}, microtask, team_size, &functor,
        &reducer, &m_policy, result_arr, default_reducer_values);

    {
      // Set the thread's semantic execution space to device
      //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed
      //   description of the mechanism and rationale.
      NextSiliconThreadSpaceGuard thread_guard{};
      const auto value_count = reducer.value_count();

      for (uint32_t i = 1; i < team_size; ++i) {
        reducer.join(&result_arr[0], &result_arr[i * value_count]);
      }

      reducer.final(&result_arr[0]);
    }
  }

  static void microtask(IndexType thread_index, uint32_t team_size,
                        const FunctorType* functor, const ReducerType* reducer,
                        const Policy* policy, ValueType* result_arr,
                        const ValueType* const default_reducer_values) {
    // Set the thread's semantic execution space to device
    //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed description
    //   of the mechanism and rationale.
    NextSiliconThreadSpaceGuard thread_guard{};

    // Communicate to the compiler that the functor is immutable and thread
    // invariant for the duration of the microtask.
    if (__next_is_in_handed_off_code()) {
      nextapi::detail::__next_immutable_thread_invariant_parameter_struct(
          functor);
    }

    WorkRange range(*policy, thread_index, team_size);

    auto value_count    = reducer->value_count();
    auto* interm_values = &result_arr[thread_index * value_count];

    for (size_t i = 0; i < value_count; ++i) {
      interm_values[i] = default_reducer_values[i];
    }

    ReferenceType ref = reducer->reference(interm_values);

    for (auto i = range.begin(); i < range.end(); ++i) {
      if constexpr (std::is_void_v<WorkTag>) {
        (*functor)(i, ref);
      } else {
        (*functor)(WorkTag{}, i, ref);
      }
    }
  }
};

}  // namespace Kokkos::Impl

#endif /* #ifndef KOKKOS_NEXTSILICON_PARALLEL_REDUCE_HPP */
