/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_FETCH_OP_NEXTSILICON_HPP_
#define DESUL_ATOMICS_FETCH_OP_NEXTSILICON_HPP_

#include <desul/atomics/Adapt_GCC.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

// clang-format off
#define DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MEMORY_ORDER, MEMORY_SCOPE)                                 \
  template <class T>                                                                                                          \
  std::enable_if_t<std::is_arithmetic<T>::value, T> host_atomic_fetch_##OP  (T* const dest, T value, MEMORY_ORDER, MEMORY_SCOPE) { \
    return __atomic_fetch_##OP  (dest, value, GCCMemoryOrder<MEMORY_ORDER>::value);                                              \
  }                                                                                                                              \
  template <class T>                                                                                                          \
  std::enable_if_t<std::is_arithmetic<T>::value, T> host_atomic_##OP##_fetch(T* const dest, T value, MEMORY_ORDER, MEMORY_SCOPE) { \
    return __atomic_##OP##_fetch(dest, value, GCCMemoryOrder<MEMORY_ORDER>::value);                                              \
  }

#define DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MEMORY_ORDER, MEMORY_SCOPE)                                 \
  template <class T>                                                                                                          \
  std::enable_if_t<std::is_arithmetic<T>::value, T> device_atomic_fetch_##OP  (T* const dest, T value, MEMORY_ORDER, MEMORY_SCOPE) { \
    return __atomic_fetch_##OP  (dest, value, GCCMemoryOrder<MEMORY_ORDER>::value);                                              \
  }                                                                                                                              \
  template <class T>                                                                                                          \
  std::enable_if_t<std::is_arithmetic<T>::value, T> device_atomic_##OP##_fetch(T* const dest, T value, MEMORY_ORDER, MEMORY_SCOPE) { \
    return __atomic_##OP##_fetch(dest, value, GCCMemoryOrder<MEMORY_ORDER>::value);                                              \
  }

#define DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH(OP) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeNode  ) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeDevice) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeCore  ) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeNode  ) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeDevice) \
   DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeCore  )

#define DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH(OP) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeNode  ) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeDevice) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderRelaxed, MemoryScopeCore  ) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeNode  ) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeDevice) \
   DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE(OP, MemoryOrderSeqCst , MemoryScopeCore  )

// clang-format on

#define DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(OP)                                \
  DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH(OP)                                 \
  DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH(OP)

DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(add)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(sub)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(and)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(xor)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(or)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(nand)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(min)
DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH(max)

#undef DESUL_IMPL_NS_ATOMIC_FETCH_OP_ARITH
#undef DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH
#undef DESUL_IMPL_NS_HOST_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE
#undef DESUL_IMPL_NS_DEVICE_ATOMIC_FETCH_OP_ARITH_ORDER_SCOPE
} // namespace Impl
} // namespace desul

#endif
