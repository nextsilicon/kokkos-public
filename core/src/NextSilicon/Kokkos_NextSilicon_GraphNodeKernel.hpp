// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_NEXTSILICON_GRAPHNODEKERNEL_HPP
#define KOKKOS_NEXTSILICON_GRAPHNODEKERNEL_HPP

#include <Kokkos_Macros.hpp>

#if defined(KOKKOS_ENABLE_NEXTSILICON)

#include <NextSilicon/Kokkos_NextSilicon.hpp>

#include <impl/Kokkos_GraphImpl_fwd.hpp>
#include <impl/Kokkos_Default_GraphNodeKernel.hpp>

#include <utility>

namespace Kokkos {
namespace Impl {

// NextSilicon has no native graph object: it uses the default GraphImpl, which
// is an eager topological replay of the DAG at submit time. There is therefore
// nothing to record into, and "capturing" reduces to deferring the functor
// until the node executes. The surrounding machinery already provides the two
// properties capture has to guarantee -- that nothing runs before submit, and
// that the functor runs after its predecessors -- because the node is walked
// like any other kernel node in GraphNodeBackendSpecificDetails::execute_node.
//
// Contrast with the CUDA/HIP/SYCL specializations, which begin recording on the
// native stream, invoke the functor, and splice the recorded subgraph in as a
// child-graph node.
template <typename Functor>
struct GraphNodeCaptureImpl<Kokkos::Experimental::NextSilicon, Functor>
    : public GraphNodeKernelDefaultImpl<Kokkos::Experimental::NextSilicon> {
  using execute_kernel_vtable_base_t =
      GraphNodeKernelDefaultImpl<Kokkos::Experimental::NextSilicon>;

  // The generic layer constructs the kernel from the functor alone; the
  // execution space is filled in by GraphImpl::add_node(exec, node), which is
  // where the exec the user captured with is actually known.
  explicit GraphNodeCaptureImpl(Functor functor)
      : execute_kernel_vtable_base_t{}, m_functor(std::move(functor)) {}

  void execute_kernel() override final { m_functor(this->m_execution_space); }

  Functor m_functor;
};

}  // end namespace Impl
}  // end namespace Kokkos

#endif  // KOKKOS_ENABLE_NEXTSILICON
#endif  // KOKKOS_NEXTSILICON_GRAPHNODEKERNEL_HPP
