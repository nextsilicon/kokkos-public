// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_INSTANCE_HPP
#define KOKKOS_NEXTSILICON_INSTANCE_HPP

#include <impl/Kokkos_HostSharedPtr.hpp>

#include <cstdint>
#include <iosfwd>
#include <mutex>
#include <string>
#include <memory>

#include <NextSilicon/impl/Kokkos_NextSilicon_ScratchBuffer.hpp>
#include <NextSilicon/Kokkos_NextSilicon_PageAlignedData.hpp>

namespace Kokkos::Experimental {
// Forward declaration prevents cyclic dependency imports
class NextSilicon;
}  // namespace Kokkos::Experimental

namespace Kokkos::Experimental::Impl {

class NextSiliconInternal {
  std::unique_ptr<::Kokkos::Impl::NextSiliconScratchBuffer> scratch_buffer_;
  std::unique_ptr<::Kokkos::Impl::NextSiliconScratchBuffer>
      reduce_scratch_buffer_;
  ::Kokkos::Impl::PageAlignedData<std::recursive_mutex,
                                  ::Kokkos::Impl::PageLocation::Device>
      device_mutex_;

  NextSiliconInternal(const NextSiliconInternal&)            = delete;
  NextSiliconInternal& operator=(const NextSiliconInternal&) = delete;

 public:
  static Kokkos::Impl::HostSharedPtr<NextSiliconInternal> default_instance;

  NextSiliconInternal();
  ~NextSiliconInternal();

  void print_configuration(std::ostream& os) const;

  void fence(std::string const& name) const;

  uint32_t instance_id() const noexcept;

  void* impl_resize_scratch_buffer(size_t requested);
  void* impl_resize_reduce_scratch_buffer(size_t requested);

  [[nodiscard]] std::lock_guard<std::recursive_mutex> impl_lock_device();
};

}  // namespace Kokkos::Experimental::Impl

#endif
