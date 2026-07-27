// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_WORKGRAPHPOLICY_HPP
#define KOKKOS_NEXTSILICON_WORKGRAPHPOLICY_HPP

#include <NextSilicon/Kokkos_NextSilicon.hpp>
#include <NextSilicon/Kokkos_NextSilicon_FunctorAdapter.hpp>
#include <nextapi/parallelism.hpp>

namespace Kokkos {
namespace Impl {

template <class FunctorType, class... Traits>
class ParallelFor<FunctorType, Kokkos::WorkGraphPolicy<Traits...>,
                  Kokkos::Experimental::NextSilicon> {
 private:
  using Policy = Kokkos::WorkGraphPolicy<Traits...>;
  using Self =
      ParallelFor<FunctorType, Policy, Kokkos::Experimental::NextSilicon>;

  using FunctorWrapper =
      Kokkos::Experimental::Impl::FunctorAdapter<FunctorType, Policy>;

  constexpr static uint32_t MIN_SCRATCH_SIZE = 4 * 1024 * 1024;  // 4 MB

  FunctorWrapper m_functor;
  Policy m_policy;

  template <class TagType>
  static inline std::enable_if_t<std::is_void_v<TagType>> exec_one(
      const std::int32_t w, FunctorWrapper const* __restrict functor) noexcept {
    // Communicate to the compiler that the functor is immutable and thread
    // invariant for the duration of the microtask.
    if (__next_is_in_handed_off_code()) {
      nextapi::detail::__next_immutable_thread_invariant_parameter_struct(
          functor);
    }
    (*functor)(w);
  }

  template <class TagType>
  static inline std::enable_if_t<!std::is_void_v<TagType>> exec_one(
      const std::int32_t w, FunctorWrapper const* __restrict functor) noexcept {
    const TagType t{};

    // Communicate to the compiler that the functor is immutable and thread
    // invariant for the duration of the microtask.
    if (__next_is_in_handed_off_code()) {
      nextapi::detail::__next_immutable_thread_invariant_parameter_struct(
          functor);
    }
    (*functor)(t, w);
  }

  static void parallel_function(uint32_t /*thread_index*/,
                                uint32_t /*num_threads*/,
                                FunctorWrapper const* __restrict functor,
                                Policy const* __restrict policy) {
    // Set the thread's semantic execution space to device
    //   See Kokkos_NextSilicon_ThreadSpaceGuard.hpp for a detailed description
    //   of the mechanism and rationale.
    NextSiliconThreadSpaceGuard thread_guard{};

    // Spin until COMPLETED_TOKEN.
    // END_TOKEN indicates no work is currently available.
    for (std::int32_t w = Policy::END_TOKEN;
         Policy::COMPLETED_TOKEN != (w = policy->pop_work());) {
      if (Policy::END_TOKEN != w) {
        exec_one<typename Policy::work_tag>(w, functor);
        policy->completed_work(w);
      }
    }
  }

  __attribute__((noinline)) void execute_internal() const {
    nextapi::parallel(parallel_function, &m_functor, &m_policy);
  }

 public:
  void execute() {
    // Acquire the device for potential handoff before kernel execution begins
    const std::lock_guard<std::recursive_mutex> device_lock =
        this->m_policy.space().impl_internal_space_instance()->lock_device();

    // Clone the driver before going into the handoff function.
    // This prevents the stack from getting migrated into device.
    size_t scratch_memory_byte_size = sizeof(Self);
    scratch_memory_byte_size        = Experimental::align_to_multiple(
        scratch_memory_byte_size, MIN_SCRATCH_SIZE);

    // FIXME_NEXTSILICON: use correct instance when multiple instances are
    // supported
    uint8_t* scratch_data = static_cast<uint8_t*>(
        Kokkos::Experimental::Impl::NextSiliconInternal::default_instance
            ->impl_resize_reduce_scratch_buffer(scratch_memory_byte_size));

    auto* cloned_driver = new (scratch_data) Self(*this);
    cloned_driver->execute_internal();
    cloned_driver->~Self();  // Explicitly call destructor
  }

  ParallelFor(const FunctorType& arg_functor, const Policy& arg_policy)
      : m_functor(arg_functor), m_policy(arg_policy) {}
};

}  // namespace Impl
}  // namespace Kokkos

#endif /* #define KOKKOS_NEXTSILICON_WORKGRAPHPOLICY_HPP */
