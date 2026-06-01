// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_HPP
#define KOKKOS_NEXTSILICON_HPP

#include <nextapi/intrinsics.h>

#include <NextSilicon/Kokkos_NextSilicon_Instance.hpp>
#include <NextSilicon/Kokkos_NextSiliconSpace.hpp>
#include <NextSilicon/Kokkos_NextSilicon_ThreadSpaceGuard.hpp>
#include <Kokkos_Concepts.hpp>
#include <Kokkos_Layout.hpp>
#include <Kokkos_ScratchSpace.hpp>
#include <impl/Kokkos_HostSharedPtr.hpp>

// An internal-use-only intrinsic used to communicate from Kokkos C++ code to
// the MLIR compiler stack that a struct at the provided address can be
// considered immutable and thread invariant for the full duration of the
// microtask, and that consequently all its members are read only, and that the
// pointer to the struct and any derived pointer does not alias with anything
// else (pointers stored in the struct can still alias). This should _only_ be
// used to annotate the functor objects passed into Kokkos parallel constructs,
// and should not be used _anywhere_ outside of Kokkos. The internal nextapi
// header is guarded against accidental inclusion, but we override it here since
// the intrinsic it provides is specifically intended for use in Kokkos.
#define NEXTAPI_INCLUDE_INTERNAL_HEADER
#include <nextapi/internal/immutable_thread_invariant_parameter_struct.hpp>
#undef NEXTAPI_INCLUDE_INTERNAL_HEADER

namespace Kokkos {
namespace Experimental::Impl {
class NextSiliconInternal;
}  // namespace Experimental::Impl

namespace Experimental {

class NextSilicon {
  Kokkos::Impl::HostSharedPtr<Impl::NextSiliconInternal> m_space_instance;

  friend bool operator==(NextSilicon const& lhs, NextSilicon const& rhs) {
    return lhs.impl_internal_space_instance() ==
           rhs.impl_internal_space_instance();
  }
  friend bool operator!=(NextSilicon const& lhs, NextSilicon const& rhs) {
    return !(lhs == rhs);
  }

 public:
  using execution_space = NextSilicon;
#if defined(KOKKOS_ENABLE_IMPL_NEXTSILICON_UNIFIED_MEMORY)
  using memory_space = Kokkos::Experimental::NextSiliconSharedSpace;
#else
  using memory_space = Kokkos::Experimental::NextSiliconSpace;
#endif
  using device_type = Kokkos::Device<execution_space, memory_space>;

  using array_layout = LayoutLeft;
  using size_type    = memory_space::size_type;

  using scratch_memory_space = ScratchMemorySpace<NextSilicon>;

  NextSilicon(const NextSilicon&) = default;
  NextSilicon(NextSilicon&& other) noexcept
      : NextSilicon(static_cast<const NextSilicon&>(other)) {}
  NextSilicon& operator=(const NextSilicon&) = default;
  NextSilicon& operator=(NextSilicon&& other) noexcept {
    return *this = static_cast<const NextSilicon&>(other);
  }
  NextSilicon();
  ~NextSilicon();

  static void impl_initialize(InitializationSettings const& settings);
  static void impl_finalize();

  void print_configuration(std::ostream& os, bool verbose = false) const;

  void fence(std::string const& name =
                 "Kokkos::NextSilicon::fence(): Unnamed Instance Fence") const;
  static void impl_static_fence(std::string const& name);

  static char const* name() { return "NextSilicon"; }
  static int concurrency() {
    return 64 * 1024; /* FIXME_NEXTSILICON - move to nextapi call */
  }
  static int impl_hardware_thread_id() noexcept;
  static bool in_parallel() {
    // true if we're inside a handed-off function, false otherwise
    return ::Kokkos::Impl::NextSiliconThreadSpaceGuard::is_on_device();
  }
  uint32_t impl_instance_id() const noexcept;
  Impl::NextSiliconInternal* impl_internal_space_instance() const {
    return m_space_instance.get();
  }
};

constexpr size_t align_to_multiple(size_t n, size_t multiple) {
  return ((n + multiple - 1) / multiple) * multiple;
}

}  // namespace Experimental

namespace Impl {
template <>
struct MemorySpaceAccess<Experimental::NextSiliconSpace,
                         Experimental::NextSilicon::scratch_memory_space> {
  enum : bool { assignable = false };
  enum : bool { accessible = true };
  enum : bool { deepcopy = true };
};
template <>
struct MemorySpaceAccess<Experimental::NextSiliconSharedSpace,
                         Experimental::NextSilicon::scratch_memory_space> {
  enum : bool { assignable = false };
  enum : bool { accessible = true };
  enum : bool { deepcopy = true };
};
}  // namespace Impl
}  // namespace Kokkos

template <>
struct Kokkos::Tools::Experimental::DeviceTypeTraits<
    ::Kokkos::Experimental::NextSilicon> {
  static constexpr DeviceType id =
      ::Kokkos::Profiling::Experimental::DeviceType::NextSilicon;

  static int device_id(const Kokkos::Experimental::NextSilicon& /*exec*/) {
    // FIXME_NEXTSILICON - return something meaningful here when supported by
    // NextAPI -- see NextSilicon ticket CS-611
    return 0;
  }
};

#endif  // KOKKOS_NEXTSILICON_HPP
