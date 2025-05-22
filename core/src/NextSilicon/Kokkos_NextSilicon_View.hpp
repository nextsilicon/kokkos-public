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

#ifndef KOKKOS_NEXTSILICON_VIEW_HPP
#define KOKKOS_NEXTSILICON_VIEW_HPP

#include <Kokkos_Macros.hpp>

#if defined(KOKKOS_ENABLE_NEXTSILICON)

namespace Kokkos {
namespace Experimental {
namespace Impl {

// NextSilicon implementation of ViewDataHandle which includes support for
// KOKKOS_IMPL_DEREFERENCEABLE. It is instantiated from the ViewMapping class
// only if the View is scalar (i.e. rank == 0), since only scalar Views can
// be marked with KOKKOS_IMPL_DEREFERENCEABLE.
//
// NOTE: This should be implemented properly once we do away with the legacy
// View implementation. Do not merge upstream.
template <class Traits, class Enable>
class NextSiliconViewDataHandle {
public:
    using value_type  = typename Traits::value_type;
    using handle_type = typename Traits::value_type* KOKKOS_IMPL_DEREFERENCEABLE;
    using return_type = typename Traits::value_type&;
    using track_type  = Kokkos::Impl::SharedAllocationTracker;

    KOKKOS_INLINE_FUNCTION
    static handle_type assign(value_type* arg_data_ptr,
                              track_type const& /*arg_tracker*/) {
        return handle_type(arg_data_ptr);
    }

    KOKKOS_INLINE_FUNCTION
    static handle_type assign(handle_type const arg_data_ptr, size_t offset) {
        return handle_type(arg_data_ptr + offset);
    }
};

template <class Traits>
struct NextSiliconViewDataHandle<
    Traits,
    std::enable_if_t<(std::is_same_v<typename Traits::non_const_value_type,
                                     typename Traits::value_type> &&
                      std::is_void_v<typename Traits::specialize> &&
                      Traits::memory_traits::is_atomic)>> {
  using value_type  = typename Traits::value_type;
  using handle_type = typename Kokkos::Impl::AtomicViewDataHandle<Traits>;
  using return_type = typename Kokkos::Impl::AtomicDataElement<Traits>;
  using track_type  = Kokkos::Impl::SharedAllocationTracker;

  KOKKOS_INLINE_FUNCTION
  static handle_type assign(value_type* arg_data_ptr,
                            track_type const& /*arg_tracker*/) {
    return handle_type(arg_data_ptr);
  }

  template <class SrcHandleType>
  KOKKOS_INLINE_FUNCTION static handle_type assign(
      const SrcHandleType& arg_handle, size_t offset) {
    return handle_type(arg_handle + offset);
  }
};

template <class Traits>
struct NextSiliconViewDataHandle<
    Traits, std::enable_if_t<(std::is_void_v<typename Traits::specialize> &&
                              (!Traits::memory_traits::is_aligned) &&
                              Traits::memory_traits::is_restrict &&
                              (!Traits::memory_traits::is_atomic))>> {
  using value_type  = typename Traits::value_type;
  using handle_type =
      typename Traits::value_type* KOKKOS_RESTRICT KOKKOS_IMPL_DEREFERENCEABLE;
  using return_type = typename Traits::value_type& KOKKOS_RESTRICT;
  using track_type  = Kokkos::Impl::SharedAllocationTracker;

  KOKKOS_INLINE_FUNCTION
  static value_type* assign(value_type* arg_data_ptr,
                            track_type const& /*arg_tracker*/) {
    return (value_type*)(arg_data_ptr);
  }

  KOKKOS_INLINE_FUNCTION
  static value_type* assign(handle_type const arg_data_ptr, size_t offset) {
    return (value_type*)(arg_data_ptr + offset);
  }
};

template <class Traits>
struct NextSiliconViewDataHandle<
    Traits, std::enable_if_t<(std::is_void_v<typename Traits::specialize> &&
                              Traits::memory_traits::is_aligned &&
                              (!Traits::memory_traits::is_restrict) &&
                              (!Traits::memory_traits::is_atomic))>> {
  using value_type = typename Traits::value_type;
  // typedef work-around for intel compilers error #3186: expected typedef
  // declaration
  // NOLINTNEXTLINE(modernize-use-using)
  typedef value_type* KOKKOS_IMPL_DEREFERENCEABLE
      KOKKOS_IMPL_ALIGN_PTR(::Kokkos::Impl::MEMORY_ALIGNMENT) handle_type;
  using return_type = typename Traits::value_type&;
  using track_type  = Kokkos::Impl::SharedAllocationTracker;

  KOKKOS_INLINE_FUNCTION
  static handle_type assign(value_type* arg_data_ptr,
                            track_type const& /*arg_tracker*/) {
    if (reinterpret_cast<uintptr_t>(arg_data_ptr) % ::Kokkos::Impl::MEMORY_ALIGNMENT) {
      Kokkos::abort(
          "Assigning NonAligned View or Pointer to Kokkos::View with Aligned "
          "attribute");
    }
    return handle_type(arg_data_ptr);
  }

  KOKKOS_INLINE_FUNCTION
  static handle_type assign(handle_type const arg_data_ptr, size_t offset) {
    if (reinterpret_cast<uintptr_t>(arg_data_ptr + offset) %
        ::Kokkos::Impl::MEMORY_ALIGNMENT) {
      Kokkos::abort(
          "Assigning NonAligned View or Pointer to Kokkos::View with Aligned "
          "attribute");
    }
    return handle_type(arg_data_ptr + offset);
  }
};

template <class Traits>
struct NextSiliconViewDataHandle<
    Traits, std::enable_if_t<(std::is_void_v<typename Traits::specialize> &&
                              Traits::memory_traits::is_aligned &&
                              Traits::memory_traits::is_restrict &&
                              (!Traits::memory_traits::is_atomic))>> {
  using value_type = typename Traits::value_type;
  // typedef work-around for intel compilers error #3186: expected typedef
  // declaration
  // NOLINTNEXTLINE(modernize-use-using)
  typedef value_type* KOKKOS_RESTRICT KOKKOS_IMPL_DEREFERENCEABLE
      KOKKOS_IMPL_ALIGN_PTR(::Kokkos::Impl::MEMORY_ALIGNMENT) handle_type;
  using return_type = typename Traits::value_type& KOKKOS_RESTRICT;
  using track_type  = Kokkos::Impl::SharedAllocationTracker;

  KOKKOS_INLINE_FUNCTION
  static value_type* assign(value_type* arg_data_ptr,
                            track_type const& /*arg_tracker*/) {
    if (reinterpret_cast<uintptr_t>(arg_data_ptr) % ::Kokkos::Impl::MEMORY_ALIGNMENT) {
      Kokkos::abort(
          "Assigning NonAligned View or Pointer to Kokkos::View with Aligned "
          "attribute");
    }
    return (value_type*)(arg_data_ptr);
  }

  KOKKOS_INLINE_FUNCTION
  static value_type* assign(handle_type const arg_data_ptr, size_t offset) {
    if (reinterpret_cast<uintptr_t>(arg_data_ptr + offset) %
        ::Kokkos::Impl::MEMORY_ALIGNMENT) {
      Kokkos::abort(
          "Assigning NonAligned View or Pointer to Kokkos::View with Aligned "
          "attribute");
    }
    return (value_type*)(arg_data_ptr + offset);
  }
};

} // namespace Impl
} // namespace Experimental
} // namespace Kokkos

#endif /* #if defined(KOKKOS_ENABLE_NEXTSILICON) */
#endif /* #ifndef KOKKOS_NEXTSILICON_VIEW_HPP */
