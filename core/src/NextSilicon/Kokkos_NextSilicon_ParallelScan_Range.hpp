// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_PARALLEL_SCAN_RANGE_HPP
#define KOKKOS_NEXTSILICON_PARALLEL_SCAN_RANGE_HPP

#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>
#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Macros.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>
#include <Kokkos_Parallel.hpp>
#include <nextapi/parallelism.hpp>
#include <type_traits>
#include <mutex>

namespace Kokkos::Impl {

// Each member of a team does part of input array
constexpr static uint32_t TEAM_SIZE = 64 * 1024;  // 64K

// Let threads reduce the problem by at least factor of MIN_CHUNK_SIZE
// In case of smaller inputs.
constexpr static uint32_t MIN_CHUNK_SIZE = 100;

// 4 MB
constexpr static uint32_t MIN_SCRATCH_SIZE = 4 * 1024 * 1024;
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
  typename Analysis::Reducer m_final_reducer;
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
        m_final_reducer(arg_functor),
        m_result_ptr(arg_result_ptr) {}

  void execute() const {
    // Acquire the device for potential handoff before kernel execution begins
    const std::lock_guard<std::recursive_mutex> device_lock =
        this->m_policy.space().impl_internal_space_instance()->lock_device();

    size_t tmp_values_size = static_cast<size_t>(2) * TEAM_SIZE *
                             sizeof(ValueType) * m_final_reducer.value_count();

    // Leave place in scrath memory for cloned driver
    size_t scratch_memory_byte_size =
        tmp_values_size +
        sizeof(ParallelScanNextSilicon<Functor, GivenValueType, Traits...>);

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

    void* tmp_values = (void*)scratch_data;
    scratch_data += tmp_values_size;

    // Clone the driver before going into the handoff function.
    // This prevents the stack from getting migrated into device.
    // Clone drivers to scratch memory since its already on device
    auto* cloned_driver = new (scratch_data)
        ParallelScanNextSilicon<Functor, GivenValueType, Traits...>(*this);

    cloned_driver->execute_internal(reinterpret_cast<ValueType*>(tmp_values));

    // Explicitelly call desctructor for clonned driver since for placement new
    // we cannot call delete
    cloned_driver
        ->~ParallelScanNextSilicon<Functor, GivenValueType, Traits...>();
  }

 private:
  [[next::location(risc)]] __attribute__((noinline)) void execute_internal(
      ValueType* tmp_values) const {
    const IndexType input_count = m_policy.end() - m_policy.begin() + 1;

    if (input_count == 0) return;

    uint32_t team_size = TEAM_SIZE;
    uint32_t team_size_limit =
        (input_count + MIN_CHUNK_SIZE - 1) / MIN_CHUNK_SIZE;

    if (team_size > team_size_limit) {
      team_size = team_size_limit;
    }

    IndexType begin                       = 0;
    IndexType end                         = team_size;
    [[maybe_unused]] IndexType chunk_size = 1;

    // typename Analysis::Reducer final_reducer1(m_functor);
#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD
    nextapi::parallel_for<nextapi::work_distribution::STATIC>(
        begin, end, microtask_initial_run, team_size, &m_functor,
        &m_final_reducer, &m_policy, tmp_values);
#else
    nextapi::parallel_for(begin, end, microtask_initial_run, team_size,
                          &m_functor, &m_final_reducer, &m_policy, tmp_values);
#endif

    scan_tmp_values(m_final_reducer, tmp_values, team_size);

#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD
    nextapi::parallel_for<nextapi::work_distribution::STATIC>(
        begin, end, microtask_final_run, team_size, &m_functor,
        &m_final_reducer, &m_policy, tmp_values);
#else
    nextapi::parallel_for(begin, end, microtask_final_run, team_size,
                          &m_functor, &m_final_reducer, &m_policy, tmp_values);
#endif

    {
      // Set the thread's semantic execution space to device
      //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed
      //   description of the mechanism and rationale.
      NextSiliconThreadSpaceGuard thread_guard{};

      const auto value_count = m_final_reducer.value_count();

      if (m_result_ptr) {
        ValueType* final_update =
            tmp_values + 2 * team_size * value_count - value_count;

        for (unsigned int i = 0; i < value_count; i++)
          m_result_ptr[i] = final_update[i];
      }
    }
  }

  static void microtask_initial_run(
      IndexType thread_index, uint32_t team_size, const Functor* functor,
      const typename Analysis::Reducer* final_reducer, const Policy* policy,
      ValueType* tmp_values) {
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

    auto value_count = final_reducer->value_count();
    const WorkRange range(*policy, thread_index, team_size);

    ValueType* update = tmp_values + 2 * thread_index * value_count;

    // In initial run we are initializing update variable
    final_reducer->init(update);

    scan_range(*functor, range, update, /*final*/ false);
  }

  static void scan_tmp_values(const typename Analysis::Reducer& final_reducer,
                              ValueType* tmp_values, uint32_t team_size) {
    // Set the thread's semantic execution space to device
    //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed description
    //   of the mechanism and rationale.
    NextSiliconThreadSpaceGuard thread_guard{};

    ValueType* ptr_prev = nullptr;
    auto value_count    = final_reducer.value_count();

    for (unsigned int i = 0; i < team_size; ++i) {
      ValueType* ptr = tmp_values + 2 * i * value_count;

      if (i) {
        for (unsigned int j = 0; j < value_count; ++j) {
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
