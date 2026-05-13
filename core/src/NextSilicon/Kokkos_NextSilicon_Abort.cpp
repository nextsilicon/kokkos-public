// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <csignal>
#include <iostream>
#include <Kokkos_Assert.hpp>
#include <NextSilicon/Kokkos_NextSilicon_Abort.hpp>
#include <nextapi/intrinsics.h>

namespace Kokkos {
namespace Impl {

void nextsilicon_host_abort(char const* const message) {
  KOKKOS_ASSERT(!__next_is_in_handed_off_code());
  std::cerr << message << std::endl;
  std::raise(SIGABRT);
}

}  // namespace Impl
}  // namespace Kokkos
