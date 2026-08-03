// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_HALF_IMPL_TYPE_HPP_
#define KOKKOS_NEXTSILICON_HALF_IMPL_TYPE_HPP_

#include <Kokkos_Macros.hpp>

#ifndef KOKKOS_IMPL_HALF_TYPE_DEFINED
// Make sure no one else tries to define half_t
#define KOKKOS_IMPL_HALF_TYPE_DEFINED

namespace Kokkos::Impl {

struct half_impl_t {
  using type = _Float16;
};
#define KOKKOS_IMPL_BHALF_TYPE_DEFINED
struct bhalf_impl_t {
  using type = __bf16;
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_IMPL_HALF_TYPE_DEFINED

#endif
