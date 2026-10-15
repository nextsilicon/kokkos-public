#!/bin/bash -eu
#
#    ..%#@@@@@@@@@@@@@@.
#    ..%#+++##@@@*+#@.:
#    ..%#####:::.%@@:.
#    .:##*==--===+-..            _   _  _____       _   _______ _   __ _   _______ _____
#    ..======++*%=..            | \ | |/  ___|     | | / /  _  | | / /| | / /  _  /  ___|
#    .:*======*%...             |  \| |\ `--.      | |/ /| | | | |/ / | |/ /| | | \ `--.
#    ::*=======.=:              | . ` | `--. \     |    \| | | |    \ |    \| | | |`--. \
#    ::*===++*::.::             | |\  |/\__/ /     | |\  \ \_/ / |\  \| |\  \ \_/ /\__/ /
#    :.=:--++::--:::            \_| \_/\____/      \_| \_/\___/\_| \_/\_| \_/\___/\____/
#    ..@@%-...::::...
#    ..@#@@@@-...%@@..
#    ..@*---=@@@@#**#.:
#    :.@@@@@@@@@@@@@@@%:.
#
#  A Nextsilicon optimized version of Kokkos framework

usage_kokkos()
{
    echo -e "Usage: ./build.sh [options] \n"
    echo -e "Options: "
    echo -e " -b --build_dir        Sets the build directory [default: ./build]"
    echo -e " -c --clean            Clean before build [default: off]"
    echo -e " -d --debug            Build in debug mode [default: off]"
    echo -e " --install             Installs the library to install_dir [if not specified - \$NEXT_HOME]"
    echo -e " --install_dir         Sets the install directory [default: \$NEXT_HOME]"
    echo -e " --tests               Builds unit and perf tests"
    echo -e " --benchmarks          Builds benchamrks"
    echo -e " --uvm                 enable unified virtual memory support"
    echo -e " --disable-distribute  disable memory distribution on all HBMs"
    echo -e " --static-wd           force static work distribution in parallel_for (default is optimizer's choice)"
    echo -e " --legacy-view         use legacy View (non-mdspan) implementation"
    echo -e " --no-openmp           disable the OpenMP host backend"
    echo -e " --configure-only      only run CMake configuration step"
    echo -e " -t --target           only build the specified target(s)"
    echo -e " -v --verbose          Adds verbosity to CMake build phase"
    echo -e " -h --help             Display this help message"
}

build_kokkos()
{
    SECONDS=0

    if [ -z "$NEXT_HOME" ]; then
        echo "\$NEXT_HOME is not defined! please install NextSilicon tools properly"
        return 1;
    fi
    local __next_home_native
    if [ -f "${NEXT_HOME}/$(uname -m)/bin/next_toolchain_version.txt" ]; then
        # Multi-arch (new)
        __next_home_native="${NEXT_HOME}/$(uname -m)"
    else
        # Legacy
        __next_home_native="${NEXT_HOME}"
    fi
    echo "Native NEXT_HOME path is set to '$__next_home_native'"

    local __build_dir="build"
    local __install_dir="$__next_home_native"
    local __build_type="RelWithDebInfo"
    local __verbose=""
    local __build_tests="OFF"
    local __build_benchmarks="OFF"
    local __clean_before_build=false
    local __should_install=false;
    local __uvm="OFF"
    local __distribute="ON"
    local __static_wd="OFF"
    local __legacy_view="OFF"
    local __openmp="ON"
    local __configure_only=false
    local __targets=()

    # parameter while-loop
    while [[ $# -gt 0 ]] ; do
        key="$1"
        shift
        case $key in
        -b | --build_dir)
            __build_dir=$1
            shift
            ;;
        -c | --clean)
            __clean_before_build=true
            ;;
        -d | --debug)
            __build_type="Debug"
            ;;
        --install_dir)
            __should_install=true;
            __install_dir=$1
            shift
            ;;
        --install)
            __should_install=true;
            ;;
        --tests)
            __build_tests="ON"
            ;;
        --benchmarks)
            __build_benchmarks="ON"
            ;;
        --uvm)
            __uvm="ON"
            ;;
        --disable-distribute)
            __distribute="OFF"
            ;;
        --static-wd)
            __static_wd="ON"
            ;;
        --legacy-view)
            __legacy_view="ON"
            ;;
        --no-openmp)
            __openmp="OFF"
            ;;
        --configure-only)
            __configure_only=true
            ;;
        -t | --target)
            __targets+=("$1")
            shift
            ;;
        -v | --verbose)
            __verbose="--verbose"
            ;;
        -h | --help)
            usage_kokkos
            return 0;
            ;;
        *)
            echo "The parameter '$key' is not allowed"
            usage_kokkos
            return 1 # error
            ;;
        esac
    done

    ## verify compiler exists
    if [[ ! -f "$__next_home_native/bin/nextcc"       ||
          ! -f "$__next_home_native/bin/nextcxx"      ||
          ! -f "$__next_home_native/llvm/bin/llvm-ar" ||
          ! -f "$__next_home_native/llvm/bin/llvm-ranlib" ]]; then
         echo "Cannot find compiler bins under $__next_home_native/bin and $__next_home_native/llvm"
         return 1;
    fi

    local __cxx_flags="-Werror -Wno-deprecated-declarations -Wno-ns-unsupported-type -Wno-c2y-extensions"
    if [[ $__openmp == "ON" ]]; then
        __cxx_flags+=" -fopenmp-host-default"
    fi

    local __build_path __install_path
    __build_path="$(realpath "${__build_dir}")"
    __install_path="$(realpath "${__install_dir}")"

    if [ ${__clean_before_build} = true ]; then
        echo "-- Removing ${__build_path}"
        rm -rf "${__build_path}";
    fi

    cmake -S . -B "$__build_path"  \
        -DCMAKE_TOOLCHAIN_FILE="$__next_home_native/share/cmake/Modules/next-toolchain.cmake" \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_BUILD_TYPE=$__build_type \
        -DCMAKE_INSTALL_PREFIX="$__install_path" \
        -DKokkos_ENABLE_BENCHMARKS=$__build_benchmarks \
        -DKokkos_ENABLE_TESTS=$__build_tests \
        -DKokkos_ENABLE_SERIAL=ON  \
        -DKokkos_ENABLE_NEXTSILICON=ON \
        -DKokkos_ENABLE_OPENMP=$__openmp \
        -DKokkos_ENABLE_IMPL_NEXTAPI_ADD_TELEM_REGIONS=ON \
        -DKokkos_ENABLE_IMPL_NEXTSILICON_UNIFIED_MEMORY=$__uvm \
        -DKokkos_ENABLE_IMPL_NEXTSILICON_DISTRIBUTE_MEMORY=$__distribute \
        -DKokkos_ENABLE_IMPL_NEXTSILICON_STATIC_PARALLEL_WD=$__static_wd \
        -DKokkos_ENABLE_IMPL_VIEW_LEGACY=$__legacy_view \
        -DKokkos_ENABLE_COMPILER_WARNINGS=ON \
        -DCMAKE_CXX_FLAGS="$__cxx_flags" \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

    local __available_threads
    __available_threads="$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))"

        ## set up clangd config
    local __nexthome_abs_path
    local __kokkos_src_abs_path
    local __kokkos_build_abs_path
    __nexthome_abs_path="$(realpath -s "$__next_home_native")"
    __kokkos_src_abs_path="$(realpath -s "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)")"
    __kokkos_build_abs_path="$(realpath -s "$__build_dir")"

    cat <<EOF > "$__kokkos_src_abs_path/.clangd"
# Auto-generated by ./build.sh
CompileFlags:
  CompilationDatabase: $(realpath --relative-to="$__kokkos_src_abs_path" "$__kokkos_build_abs_path")
  Add:
    - -std=c++20
    - -DKOKKOS_ENABLE_NEXTSILICON
    - -I$__nexthome_abs_path/include
    - -I$__nexthome_abs_path/include/nextapi
    - -I$__nexthome_abs_path/nextcrt/include
    - -I$__kokkos_src_abs_path/core
    - -I$__kokkos_build_abs_path/core
    - -isystem
    - -I$__kokkos_src_abs_path/tpls/desul/include
    - -isystem
    - -I$__kokkos_src_abs_path/tpls/mdspan/include
EOF

    ## skip target building if configure only flag is passed
    if [[ ${__configure_only} = true ]]; then
        return
    fi

    local __target_args=()
    if [[ ${#__targets[@]} -gt 0 ]]; then
        for __t in "${__targets[@]}"; do
            __target_args+=(--target "$__t")
        done
    fi

    cmake --build "$__build_dir" --parallel "$__available_threads" $__verbose "${__target_args[@]}"

    ## install if flag is passed
    if [[ $__should_install == true ]]; then
        cmake --install "$__build_dir"
    fi

}

build_kokkos "$@" && \
printf "\nElapsed time: %02u:%02u:%02u \n\n" $((SECONDS / 3600)) $(((SECONDS / 60) % 60)) $((SECONDS % 60))
