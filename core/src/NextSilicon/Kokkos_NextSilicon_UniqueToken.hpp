// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//@HEADER

#ifndef KOKKOS_NEXTSILICON_UNIQUE_TOKEN_HPP
#define KOKKOS_NEXTSILICON_UNIQUE_TOKEN_HPP

#include <Kokkos_Macros.hpp>
#include <Kokkos_UniqueToken.hpp>

#ifdef KOKKOS_ENABLE_NEXTSILICON

#include <NextSilicon/Kokkos_NextSiliconSpace.hpp>
#include "NextSilicon/Kokkos_NextSilicon_Abort.hpp"

namespace Kokkos {

namespace Experimental::Impl {
Kokkos::View<uint32_t*, NextSilicon::memory_space>
nextsilicon_global_unique_token_locks(bool deallocate = false);
}

namespace Experimental {
// Implementation of UniqueToken for NextSilicon:
// NextSilicon provides a straightforward unique token mechanism based on
// hardware thread IDs. Each token is simply the hardware thread id, obtained
// via NextSilicon::impl_hardware_thread_id(). The token is unique per thread,
// and the implementation is "static" in the sense that no additional
// synchronization is required. The number of available tokens is always equal
// to NextSilicon::concurrency(), the implementation enforces that max_size
// matches the concurrency. Any mismatch results in aborting the application.
// Check this video to better understand motivation behind this implementation:
// https://www.youtube.com/watch?v=s9ecpeWRePs&feature=youtu.be&t=5615
template <>
class UniqueToken<NextSilicon, UniqueTokenScope::Global> {
 public:
  using execution_space = NextSilicon;
  using size_type       = int32_t;

  explicit UniqueToken(execution_space const& = NextSilicon()) {}

 protected:
  // constructors for the Instance version
  UniqueToken(size_type max_size) {
    // FIXME_NEXTSILICON: add support for max_size != NextSilicon::concurrency()
    if (max_size != NextSilicon::concurrency()) {
      ::Kokkos::abort(
          "UniqueToken::size() must be equal to NextSilicon::concurrency()");
    }
  }
  UniqueToken(size_type max_size, execution_space const& exec) {
    // FIXME_NEXTSILICON: add support for max_size != NextSilicon::concurrency()
    if (max_size != NextSilicon::concurrency()) {
      ::Kokkos::abort(
          "UniqueToken::size() must be equal to NextSilicon::concurrency()");
    }
  }

 public:
  KOKKOS_INLINE_FUNCTION
  size_type size() const noexcept { return NextSilicon::concurrency(); }

  KOKKOS_INLINE_FUNCTION
  size_type acquire() const { return NextSilicon::impl_hardware_thread_id(); }

  KOKKOS_INLINE_FUNCTION
  void release(size_type idx) const noexcept {}
};

template <>
class UniqueToken<NextSilicon, UniqueTokenScope::Instance>
    : public UniqueToken<NextSilicon, UniqueTokenScope::Global> {
 public:
  UniqueToken()
      : UniqueToken<NextSilicon, UniqueTokenScope::Global>(
            Kokkos::Experimental::NextSilicon::concurrency()) {}
  explicit UniqueToken(execution_space const& arg)
      : UniqueToken<NextSilicon, UniqueTokenScope::Global>(
            Kokkos::Experimental::NextSilicon::concurrency(), arg) {}
  explicit UniqueToken(size_type max_size)
      : UniqueToken<NextSilicon, UniqueTokenScope::Global>(max_size) {}
  UniqueToken(size_type max_size, execution_space const& arg)
      : UniqueToken<NextSilicon, UniqueTokenScope::Global>(max_size, arg) {}
};

}  // namespace Experimental
}  // namespace Kokkos

#endif  // KOKKOS_ENABLE_NEXTSILICON
#endif  // KOKKOS_NEXTSILICON_UNIQUE_TOKEN_HPP
