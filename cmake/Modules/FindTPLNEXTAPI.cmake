# Nextapi shared object and header both reside under NEXT_HOME directory
# Library under ${NEXT_HOME}/lib
# Headers under ${NEXT_HOME}/include

# FIXME_NEXTSILICON: See NextSilicon ticket CS-682

if(DEFINED ENV{NEXT_HOME})
  set(NEXT_HOME_PATH $ENV{NEXT_HOME})
else()
  # Give a default path in case env is not define.
  set(NEXT_HOME_PATH /opt/nextsilicon)
endif()

kokkos_find_imported(
  NEXTAPI
  LIBRARY
  nextapi
  LIBRARY_PATHS
  ${NEXT_HOME_PATH}
  HEADER_PATHS
  ${NEXT_HOME_PATH}
)

# $ORIGIN-relative RUNPATHs matching the NEXT_HOME layout so packages
# stay relocatable.  Mirrors the convention in nextutils/CMakeLists.txt.
if(TPLNEXTAPI_FOUND)
  set(_NS_INSTALL_RPATH "lib" "sysroot/usr/lib" "sysroot/usr/ompi/lib64")
  list(TRANSFORM _NS_INSTALL_RPATH PREPEND "$ORIGIN/../")

  list(APPEND CMAKE_INSTALL_RPATH ${_NS_INSTALL_RPATH})
  list(APPEND CMAKE_BUILD_RPATH ${_NS_INSTALL_RPATH})
endif()
