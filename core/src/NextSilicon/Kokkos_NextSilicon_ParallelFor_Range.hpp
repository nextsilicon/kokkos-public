// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_PARALLELFOR_RANGE_HPP
#define KOKKOS_NEXTSILICON_PARALLELFOR_RANGE_HPP

#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>
#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>
#include <Kokkos_Parallel.hpp>
#include <nextapi/parallelism.hpp>
#include <mutex>

template <class Functor, class... Traits>
class Kokkos::Impl::ParallelFor<Functor, Kokkos::RangePolicy<Traits...>,
                                Kokkos::Experimental::NextSilicon> {
  using Policy    = Kokkos::RangePolicy<Traits...>;
  using WorkTag   = typename Policy::work_tag;
  using WorkRange = typename Policy::WorkRange;
  using Member    = typename Policy::member_type;
  using IndexType = typename Policy::index_type;

  using FunctorWrapper =
      Kokkos::Experimental::Impl::FunctorAdapter<Functor, Policy>;

  constexpr static uint32_t MIN_SCRATCH_SIZE = 4 * 1024 * 1024;  // 4 MB

  FunctorWrapper m_functor;
  Policy m_policy;

 public:
  ParallelFor(Functor const& functor, Policy const& policy)
      : m_functor(functor), m_policy(policy) {}

  void execute() const {
    // Acquire the device for potential handoff before kernel execution begins
    const std::lock_guard<std::recursive_mutex> device_lock =
        this->m_policy.space().impl_internal_space_instance()->lock_device();

    // Clone the driver before going into the handoff function.
    // This prevents the stack from getting migrated into device.
    size_t scratch_memory_byte_size =
        sizeof(ParallelFor<Functor, Kokkos::RangePolicy<Traits...>,
                           Kokkos::Experimental::NextSilicon>);
    scratch_memory_byte_size = Experimental::align_to_multiple(
        scratch_memory_byte_size, MIN_SCRATCH_SIZE);

    // FIXME_NEXTSILICON: use correct instance when multiple instances are
    // supported
    uint8_t* scratch_data = static_cast<uint8_t*>(

        Kokkos::Experimental::Impl::NextSiliconInternal::default_instance
            ->impl_resize_reduce_scratch_buffer(scratch_memory_byte_size));

    auto* cloned_driver = new (scratch_data)
        Kokkos::Impl::ParallelFor<Functor, Kokkos::RangePolicy<Traits...>,
                                  Kokkos::Experimental::NextSilicon>(*this);

    cloned_driver->execute_internal();

    cloned_driver->~ParallelFor<
        Functor, Kokkos::RangePolicy<Traits...>,
        Kokkos::Experimental::NextSilicon>();  // Explicitly call destructor
  }

 private:
  [[next::location(risc)]] __attribute__((noinline)) void execute_internal()
      const {
    // FIXME_NEXTSILICON: Add a dynamic schedule policy check if `typename
    // Policy::schedule_type::type` is Kokkos::Static or Kokkos::Dynamic
    const IndexType begin = m_policy.begin();
    const IndexType end   = m_policy.end();

    if (end <= begin) return;

    const IndexType chunk_size = m_policy.chunk_size();
#ifdef KOKKOS_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD
    nextapi::parallel_for<nextapi::work_distribution::STATIC>(
        begin, end, {.chunk_size = chunk_size}, parallel_function, &m_functor);
#else
    nextapi::parallel_for(begin, end, {.chunk_size = chunk_size},
                          parallel_function, &m_functor);
#endif
  }

 private:
  /// Executes a single parallel iteration `index` for `functor`.
  static void parallel_function(IndexType index,
                                FunctorWrapper const* __restrict functor) {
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

    // Invokes the functor itself. Expected to inline (if compiler visible) the
    // functor body while passing the extra this pointer.
    (*functor)(index);
  }
};

#endif  // KOKKOS_NEXTSILICON_PARALLELFOR_RANGE_HPP
