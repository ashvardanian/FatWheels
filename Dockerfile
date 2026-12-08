# syntax=docker/dockerfile:1

# Toolchain images for building and validating code that ships multi-versioned CPU kernels and
# NVIDIA and AMD GPU code in one package. FatWheels' CI runs in them, and so can any other project's.
#
# - `core-cpu`: Clang 23, Clang 22 with libc++ 22, GCC 16.2 and 15, CMake 4.4.5, static QEMU user-mode, GCC 15
#   sysroots and, on x86-64, Intel SDE, to cross-compile every CPU capability and run it under emulation, plus
#   glibc 2.28 sysroots and one `<arch>-portable-linux-gnu-clang` per architecture, for binaries that load on RHEL 8.
# - `core-gpu`: `core-cpu` plus CUDA 13.5, and ROCm 10.0 on x86-64, to compile NVIDIA and AMD device code side by side.
# - `core-verify`: `core-cpu` plus GenMC and Spin, to model-check concurrent code.
# - `sdk-python`, `sdk-rust`: `core-cpu` plus CPython at manylinux paths, or Rust.
# - `sdk-wasm`, `sdk-android`: `sdk-rust` plus the WebAssembly toolchains, or the Android NDK.
#
# Each publishes as `ghcr.io/ashvardanian/fatwheels:<target>-<commit>`, and every pin is an `ARG`.

ARG UBUNTU=ubuntu:26.04
# ROCm 10.0's Clang is LLVM 23 too, matching `LLVM`; 10.1 moved to 24.
ARG ROCM=rocm/dev-ubuntu-26.04:10.0.0-full
ARG LLVM=23
ARG LLVM_APT_VERSION=1:23.1.8~++20261201073802+07d1eed783f3-1~exp1~20261201193827.102
ARG TARGETARCH
# The layered images' bases: local stages by default, the just-published images when CI builds them.
ARG CORE_BASE=core-cpu
ARG SDK_RUST_BASE=sdk-rust

# Installs the given packages of one LLVM major version from apt.llvm.org, by default Clang, clang-format, LLD, the
# LLVM tools and the sanitizer and OpenMP runtimes.
FROM scratch AS scripts
COPY --chmod=755 <<'EOF' /install-llvm
#!/bin/sh
set -eu
. /etc/os-release
version=$1
shift
pin=${LLVM_APT_VERSION:+=$LLVM_APT_VERSION}
[ $# -gt 0 ] || set -- "clang-$version$pin" "clang-format-$version$pin" "lld-$version$pin" "llvm-$version$pin" \
    "libclang-rt-$version-dev$pin" "libomp-$version-dev$pin"
keyring=/usr/share/keyrings/llvm.gpg
[ -f "$keyring" ] || curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o "$keyring"
echo "deb [signed-by=$keyring] http://apt.llvm.org/$VERSION_CODENAME/ llvm-toolchain-$VERSION_CODENAME-$version main" \
    >"/etc/apt/sources.list.d/llvm-$version.list"
apt-get update
apt-get install -y --no-install-recommends "$@"
EOF
# Keeps out what no build or check runs: GCC's LTO dumpers, LLVM's benchmark generator, every CUDA static archive but
# the runtime's, and the CUDA libraries no project links. Headers always stay whole, as Clang's CUDA prelude includes
# SDK headers no project calls.
COPY <<'EOF' /dpkg-excludes
path-exclude=/usr/bin/*lto-dump-*
path-exclude=/usr/lib/llvm-*/bin/llvm-exegesis
path-exclude=/usr/local/cuda-*/targets/*/lib/*_static.a
path-include=/usr/local/cuda-*/targets/*/lib/libcudart_static.a
path-exclude=/usr/local/cuda-*/targets/*/lib/libcufft*
path-exclude=/usr/local/cuda-*/targets/*/lib/libcurand*
path-exclude=/usr/local/cuda-*/targets/*/lib/libcusolver*
path-exclude=/usr/local/cuda-*/targets/*/lib/libcusparse*
path-exclude=/usr/local/cuda-*/targets/*/lib/libnvrtc*
path-exclude=/usr/local/cuda-*/targets/*/lib/libnpp*
path-include=/usr/local/cuda-*/targets/*/lib/libnppc.so*
path-include=/usr/local/cuda-*/targets/*/lib/libnppig.so*
EOF

FROM ${UBUNTU} AS qemu
ARG QEMU_VERSION=11.1.3
ARG QEMU_SHA256=5a8289c7940dc77d3873c81a6c29ba3afe1446fc9d36e77fa1658cdbecb84b22
ARG JOBS=
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils build-essential ninja-build pkg-config python3 python3-venv flex bison \
        libglib2.0-dev libpcre2-dev zlib1g-dev
# Distribution qemu-user lags the extensions dispatch probes for, like `Zvbb` and `Zvfh` in `riscv_hwprobe`.
RUN curl -fsSLo /tmp/qemu.tar.xz "https://download.qemu.org/qemu-${QEMU_VERSION}.tar.xz" && \
    echo "${QEMU_SHA256}  /tmp/qemu.tar.xz" | sha256sum -c - && \
    tar -xJf /tmp/qemu.tar.xz -C /tmp && \
    cd "/tmp/qemu-${QEMU_VERSION}" && \
    ./configure --prefix=/opt/qemu --static --disable-system --disable-tools --disable-docs -Dstrip=true \
        --target-list=aarch64-linux-user,x86_64-linux-user,riscv64-linux-user,loongarch64-linux-user,ppc64le-linux-user,arm-linux-user,i386-linux-user,s390x-linux-user,ppc-linux-user,riscv32-linux-user && \
    make -j"${JOBS:-$(nproc)}" install

# Ubuntu's `gcc-16` is a trunk snapshot, so the release builds from source once and the registry cache keeps it.
FROM ${UBUNTU} AS gcc
ARG GCC_VERSION=16.2.0
ARG GCC_SHA256=e6738e29597f733270731aa90600f37ffdc045079dfc27ec7e8192cc81085c3e
ARG JOBS=
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils build-essential libgmp-dev libmpfr-dev libmpc-dev && \
    curl -fsSLo /tmp/gcc.tar.xz "https://ftp.gnu.org/gnu/gcc/gcc-${GCC_VERSION}/gcc-${GCC_VERSION}.tar.xz" && \
    echo "${GCC_SHA256}  /tmp/gcc.tar.xz" | sha256sum -c - && \
    tar -xJf /tmp/gcc.tar.xz -C /tmp && mkdir /tmp/gcc-build && cd /tmp/gcc-build && \
    "/tmp/gcc-${GCC_VERSION}/configure" --prefix=/opt/gcc --program-suffix="-${GCC_VERSION%.*}" \
        --enable-languages=c,c++ --disable-multilib --disable-bootstrap && \
    make -j"${JOBS:-$(nproc)}" && make install-strip && \
    cd / && rm -rf /tmp/gcc.tar.xz "/tmp/gcc-${GCC_VERSION}" /tmp/gcc-build

# Ubuntu's CMake predates the `CUDA_STANDARD 23` mapping that 4.3 added for NVCC 13.3 and newer.
FROM ${UBUNTU} AS cmake
ARG CMAKE_VERSION=4.4.5
ARG CMAKE_SHA256_AARCH64=301d5063ab259577c1b57ce5490b1aab9ea5c56dc4c822f73499553dab94925f
ARG CMAKE_SHA256_X86_64=ed85135c5a5135b45e50423cb406dea04ca3338da0b8ef3c9ede963559680be0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && \
    machine=$(uname -m) && \
    curl -fsSLo /tmp/cmake.tar.gz \
        "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${machine}.tar.gz" && \
    if [ "$machine" = aarch64 ]; then sum=${CMAKE_SHA256_AARCH64}; else sum=${CMAKE_SHA256_X86_64}; fi && \
    echo "${sum}  /tmp/cmake.tar.gz" | sha256sum -c - && \
    mkdir -p /opt/cmake && tar -xzf /tmp/cmake.tar.gz --strip-components=1 -C /opt/cmake

# No distribution packages an RV32 glibc, so riscv32 builds take the RISC-V toolchain release's sysroot and GCC runtime,
# with its target `lib`, which the sysroot's libraries hard-link into.
FROM ${UBUNTU} AS riscv32
ARG RISCV32_RELEASE=2026.10.29
ARG RISCV32_SHA256=aa0388192008d85aa75aa665fc81831ef51808749cfbd1c725e16776c1cc9f64
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils && \
    curl -fsSLo /tmp/riscv32.tar.xz \
        "https://github.com/riscv-collab/riscv-gnu-toolchain/releases/download/${RISCV32_RELEASE}/riscv32-glibc-ubuntu-24.04-gcc.tar.xz" && \
    echo "${RISCV32_SHA256}  /tmp/riscv32.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/riscv32 && \
    tar -xJf /tmp/riscv32.tar.xz -C /opt/riscv32 --strip-components=1 \
        riscv/sysroot riscv/lib/gcc riscv/riscv32-unknown-linux-gnu/include riscv/riscv32-unknown-linux-gnu/lib && \
    rm /tmp/riscv32.tar.xz

# FreeBSD packages no CMake new enough for the floor, so its jobs cross-compile here with Clang and only run in a FreeBSD
# VM. The sysroot keeps the headers, shared libraries and link-time archives, not FreeBSD's own Clang or static libraries.
FROM ${UBUNTU} AS freebsd
ARG FREEBSD_RELEASE=15.1
ARG FREEBSD_SHA256=3768988b151c20f965679062b065c63a977d6bbb9f47fd83695ec2c40790c18f
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils && \
    curl -fsSLo /tmp/base.txz "https://download.freebsd.org/releases/amd64/${FREEBSD_RELEASE}-RELEASE/base.txz" && \
    echo "${FREEBSD_SHA256}  /tmp/base.txz" | sha256sum -c - && \
    mkdir -p /opt/freebsd && tar -xJf /tmp/base.txz -C /opt/freebsd ./usr/include ./usr/lib ./lib 2>/dev/null && \
    rm -rf /tmp/base.txz /opt/freebsd/usr/lib/clang /opt/freebsd/usr/lib/libprivate* /opt/freebsd/usr/lib/debug && \
    find /opt/freebsd/usr/lib -maxdepth 1 -name '*.a' ! -name 'lib*_nonshared.a' ! -name 'libcompiler_rt.a' \
        ! -name 'libgcc*.a' ! -name 'libcxxrt.a' -delete

# SDE emulates the x86 capabilities QEMU lacks, AVX-512 and AMX among them; Intel's licence allows redistributing it
# unmodified with its notices, which stay in `/opt/sde/Licenses`.
FROM ${UBUNTU} AS sde-amd64
ARG SDE_MIRROR=924984
ARG SDE_VERSION=10.13.1-2026-07-28
ARG SDE_SHA256=94e97d623fec54385686e1e7ba65ebc9941748c05ee451423948334892bf2b50
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils && \
    curl -fsSLo /tmp/sde.tar.xz "https://downloadmirror.intel.com/${SDE_MIRROR}/sde-external-${SDE_VERSION}-lin.tar.xz" && \
    echo "${SDE_SHA256}  /tmp/sde.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/sde && tar -xJf /tmp/sde.tar.xz --strip-components=1 -C /opt/sde

FROM ${UBUNTU} AS sde-arm64
RUN mkdir -p /opt/sde

FROM sde-${TARGETARCH} AS sde

# RISC-V has no AlmaLinux 8 port, so its floor is Ubuntu 24.04's glibc 2.39, GCC 14's libstdc++ and LLVM 18's libomp, as
# manylinux_2_39's. Ubuntu keeps libomp under its LLVM 18 directory, so Clang's `-lomp` gets a multiarch link to it.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS portable-riscv64
RUN dpkg --add-architecture riscv64 && \
    sed -i "/^Components:/a Architectures: $(dpkg --print-architecture)" /etc/apt/sources.list.d/ubuntu.sources && \
    printf '%s\n' 'Types: deb' 'URIs: http://ports.ubuntu.com/ubuntu-ports' 'Suites: noble noble-updates noble-security' \
        'Components: main universe' 'Architectures: riscv64' 'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' \
        >/etc/apt/sources.list.d/riscv64.sources && \
    apt-get update && cd /tmp && \
    apt-get download libc6:riscv64 libc6-dev:riscv64 libcrypt1:riscv64 libcrypt-dev:riscv64 linux-libc-dev:riscv64 \
        libgcc-s1:riscv64 libgcc-14-dev:riscv64 libatomic1:riscv64 libstdc++6:riscv64 libstdc++-14-dev:riscv64 \
        libomp5-18:riscv64 libomp-18-dev:riscv64 && \
    root=/opt/portable/riscv64 && mkdir -p "$root/usr/lib" && ln -s usr/lib "$root/lib" && \
    for deb in *.deb; do dpkg-deb -x "$deb" "$root" || exit 1; done && \
    rm -rf "$root/etc" "$root/usr/share" "$root/usr/lib/riscv64-linux-gnu/gconv" "$root/usr/lib/riscv64-linux-gnu/audit" && \
    ln -s ../llvm-18/lib/libomp.so "$root/usr/lib/riscv64-linux-gnu/libomp.so" && \
    mkdir "$root/runtime" && ln -s ../usr/lib/riscv64-linux-gnu/libomp.so.5 "$root/runtime/libomp.so.5"

# AlmaLinux 8's glibc 2.28 and gcc-toolset-15's libstdc++ per shipped architecture, so binaries built here load on
# RHEL 8, Ubuntu 20.04 and Debian 10. Without scriptlets `--forcearch` needs no emulator, but nothing makes the usrmerge
# links either, so they come first. Only the C, C++, atomics and OpenMP runtimes' own files stay, so the check sees no
# other library, and absolute links point back into the root, where a sysroot resolves them. Clang emits libomp's
# `__kmpc_*` entry points, which GCC's libgomp lacks, so the OpenMP runtime is AlmaLinux 8's LLVM libomp. `runtime/`
# holds only the libraries beyond glibc that wheels may graft.
FROM almalinux:8@sha256:768bedc30fe0a536adb0a65d2eddb7caad364e514fbddd0ae9e026975f590342 AS portable
RUN for arch in x86_64 aarch64 ppc64le s390x; do \
        root=/opt/portable/$arch && mkdir -p "$root/usr/bin" "$root/usr/sbin" "$root/usr/lib" "$root/usr/lib64" && \
        for dir in bin sbin lib lib64; do ln -s "usr/$dir" "$root/$dir"; done && \
        dnf install -y -q --installroot="$root" --forcearch="$arch" --releasever=8 \
            --setopt=tsflags=noscripts --setopt=install_weak_deps=False \
            glibc-devel kernel-headers libstdc++ gcc-toolset-15-gcc gcc-toolset-15-libstdc++-devel libomp libomp-devel \
            libatomic gcc-toolset-15-libatomic-devel && \
        rpm --root="$root" -qa --qf '%{NAME}\n' | \
            grep -vxE 'filesystem|glibc(-devel|-headers)?|kernel-headers|libgcc|libstdc\+\+|libxcrypt(-devel)?|libomp(-devel)?|libatomic|gcc-toolset-15-(gcc|libstdc\+\+-devel|libatomic-devel)' | \
            xargs rpm --root="$root" -ql | while read -r file; do [ -d "$root$file" ] || rm -f "$root$file"; done && \
        rm -rf "$root/bin" "$root/sbin" "$root/etc" "$root/var" "$root/usr/bin" "$root/usr/sbin" "$root/usr/libexec" \
            "$root/usr/share" "$root/usr/lib64/gconv" "$root/usr/lib64/audit" "$root/opt/rh/gcc-toolset-15/root/usr/bin" \
            "$root/opt/rh/gcc-toolset-15/root/usr/libexec" "$root/opt/rh/gcc-toolset-15/root/usr/share" \
            "$root/usr/lib/.build-id" "$root/opt/rh/gcc-toolset-15/root/usr/lib/gcc/"*/15/32 && \
        find "$root" -type l -lname '/*' | while read -r link; do ln -sfn "$root$(readlink "$link")" "$link"; done && \
        mkdir "$root/runtime" && ln -s ../usr/lib64/libomp.so "$root/runtime/libomp.so" || exit 1; \
    done
COPY --from=portable-riscv64 /opt/portable/riscv64 /opt/portable/riscv64

FROM ${UBUNTU} AS core-cpu
ARG LLVM
ARG LLVM_APT_VERSION
ARG LLVM_FLOOR=22
# Every stage inherits Ubuntu's own title, description and version labels unless it sets its own.
LABEL org.opencontainers.image.source=https://github.com/ashvardanian/FatWheels \
      org.opencontainers.image.title="FatWheels Core CPU" \
      org.opencontainers.image.description="Clang 23, Clang ${LLVM_FLOOR} with libc++ ${LLVM_FLOOR}, GCC 16.2 and 15, CMake 4.4.5, QEMU, SDE, cross sysroots and glibc 2.28 portable compilers to build and emulate CPU capabilities" \
      org.opencontainers.image.version=""
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=scripts /install-llvm /usr/local/bin/install-llvm
COPY --from=scripts /dpkg-excludes /etc/dpkg/dpkg.cfg.d/fatwheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git ninja-build make python3 python3-pytest xz-utils binutils patchelf cmake-format \
        gcc-15 g++-15 "clang-${LLVM_FLOOR}" "lld-${LLVM_FLOOR}" "libc++-${LLVM_FLOOR}-dev" "libc++abi-${LLVM_FLOOR}-dev" \
        libblocksruntime-dev pkg-config $([ "$(uname -m)" = x86_64 ] && echo qemu-system-x86) && \
    LLVM_APT_VERSION="${LLVM_APT_VERSION}" install-llvm "${LLVM}" && \
    printf '%s\n' '#include <atomic>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { int x = 0; std::atomic_ref<int>(x).fetch_add(std::to_underlying(ready_t::yes_k)); return x != 1; }' \
        >/tmp/floor.cpp && \
    for library in libstdc++ libc++; do \
        "clang++-${LLVM_FLOOR}" -std=c++23 -stdlib=$library -fuse-ld=lld -Wpedantic -Werror /tmp/floor.cpp -o /tmp/floor && \
        /tmp/floor || exit 1; \
    done && rm /tmp/floor /tmp/floor.cpp && \
    rm -rf /var/lib/apt/lists/*
# Clang cross-compiles against these sysroots: GCC 15 is the first to scope LASX and POWER9 per function. The
# 32-bit and big-endian ones serve cross jobs that build with GCC 15 itself and run under QEMU, as GCC 16's serve
# those that build with Ubuntu's GCC 16 snapshot.
RUN native=$(uname -m | tr _ -) && \
    for triple in aarch64 x86-64 riscv64 loongarch64 powerpc64le; do \
        [ "$triple" = "$native" ] || packages="$packages g++-15-$triple-linux-gnu"; \
    done && \
    packages="$packages g++-15-arm-linux-gnueabihf g++-15-i686-linux-gnu g++-15-s390x-linux-gnu g++-15-powerpc-linux-gnu" && \
    packages="$packages g++-16-loongarch64-linux-gnu g++-16-powerpc64le-linux-gnu g++-16-arm-linux-gnueabihf g++-16-riscv64-linux-gnu" && \
    apt-get update && apt-get install -y --no-install-recommends $packages && \
    strip --strip-unneeded /usr/libexec/gcc-cross/*/*/cc1 /usr/libexec/gcc-cross/*/*/cc1plus /usr/libexec/gcc-cross/*/*/lto1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=qemu /opt/qemu/bin/ /usr/local/bin/
RUN for emulator in /usr/local/bin/qemu-*; do ln -s "${emulator##*/}" "${emulator}-static"; done && \
    for pair in loongarch64-linux-gnu:loongarch64 powerpc64le-linux-gnu:ppc64le arm-linux-gnueabihf:arm riscv64-linux-gnu:riscv64; do \
        triple=${pair%:*} && \
        printf '%s\n' '#include <format>' 'int main() { return std::format("{}", 23) != "23"; }' | \
            "$triple-g++-16" -std=c++23 -x c++ - -o /tmp/cross && \
        "qemu-${pair#*:}" -L "/usr/$triple" /tmp/cross || exit 1; \
    done && rm /tmp/cross
COPY --from=sde /opt/sde /opt/sde
COPY --from=riscv32 /opt/riscv32 /opt/riscv32
COPY --from=freebsd /opt/freebsd /opt/freebsd
RUN if [ -x /opt/sde/sde64 ]; then ln -s /opt/sde/sde64 /usr/local/bin/sde64; else rm -r /opt/sde; fi
# Last, so a GCC or CMake bump rebuilds only these layers; the loader takes GCC 16.2's newer libstdc++.
COPY --from=cmake /opt/cmake /opt/cmake
COPY --from=gcc /opt/gcc /opt/gcc
RUN realpath "$(dirname "$(/opt/gcc/bin/g++-16.2 -print-file-name=libstdc++.so.6)")" >/etc/ld.so.conf.d/00-gcc.conf && ldconfig
# Unversioned `clang`, `lld` and the LLVM tools are the current release; a job picks another compiler through CC and CXX.
ENV PATH=/opt/cmake/bin:/opt/gcc/bin:/usr/lib/llvm-${LLVM}/bin:${PATH} CC=clang CXX=clang++
COPY --from=portable /opt/portable /opt/portable
COPY --chmod=755 portable-check.sh /usr/local/bin/fatwheels-portable-check
# A release row names `<arch>-portable-linux-gnu-clang` in CC, and Clang reads the config file named after it. The
# kernel's uapi headers come from Ubuntu, as they only fix constants and syscall numbers, never a library version.
RUN for arch in x86_64 aarch64 ppc64le s390x riscv64; do \
        root=/opt/portable/$arch && triple=$(echo "$arch" | sed 's/ppc64le/powerpc64le/')-linux-gnu && \
        asm=$(ls -d "/usr/include/$triple/asm" "/usr/$triple/include/asm" 2>/dev/null | head -n 1) && [ -n "$asm" ] && \
        for pair in linux:/usr/include/linux asm-generic:/usr/include/asm-generic "asm:$asm" "$triple/asm:$asm"; do \
            dir=$root/usr/include/${pair%%:*} && \
            if [ -d "$dir" ]; then rm -rf "$dir" && ln -s "${pair#*:}" "$dir"; fi || exit 1; \
        done && \
        gcc=$(dirname "$(find "$root" -path '*/lib/gcc/*' -name crtbeginS.o)") && \
        printf '%s\n' "--target=$arch-linux-gnu" "--sysroot=$root" "-fuse-ld=lld" "--gcc-install-dir=$gcc" \
            >"/usr/lib/llvm-${LLVM}/bin/$arch-portable-linux-gnu.cfg" && \
        ln -s "/usr/lib/llvm-${LLVM}/bin/clang" "/usr/local/bin/$arch-portable-linux-gnu-clang" && \
        ln -s "/usr/lib/llvm-${LLVM}/bin/clang++" "/usr/local/bin/$arch-portable-linux-gnu-clang++" || exit 1; \
    done
# Fails the build unless Clang links a threaded C++23 program against the FreeBSD sysroot.
RUN printf '%s\n' '#include <format>' '#include <thread>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { std::thread([] {}).join(); return std::format("{}", std::to_underlying(ready_t::yes_k)) != "1"; }' | \
        clang++ --target=x86_64-unknown-freebsd15 --sysroot=/opt/freebsd -fuse-ld=lld -std=c++23 -pthread -x c++ - \
            -o /tmp/freebsd && rm /tmp/freebsd
# Fails the build unless every compiler builds a C and a C++ shared library, natively and against every sysroot, so a
# trim can never drop a header or runtime one of them reaches for.
RUN check=$(mktemp -d) && \
    printf '%s\n' '#include <math.h>' '#include <stdatomic.h>' '#include <stdio.h>' \
        'int check(double x) { atomic_int n = 1; return snprintf(0, 0, "%f", sqrt(x)) + atomic_load(&n); }' \
        >"$check/check.c" && \
    printf '%s\n' '#include <atomic>' '#include <format>' '#include <thread>' \
        'int check() { std::atomic<int> n {0}; std::thread([&] { ++n; }).join(); return std::format("{}", n.load()).size(); }' \
        >"$check/check.cpp" && \
    for compiler in clang "clang-${LLVM_FLOOR}" gcc-15 gcc-16.2; do \
        "$compiler" -std=c17 -shared -fPIC "$check/check.c" -o "$check/lib.so" || exit 1; \
    done && \
    for compiler in clang++ "clang++-${LLVM_FLOOR}" g++-15 g++-16.2 /usr/bin/*-linux-gnu*-g++-1[56]; do \
        "$compiler" -std=c++23 -shared -fPIC "$check/check.cpp" -o "$check/lib.so" || exit 1; \
    done && \
    "clang++-${LLVM_FLOOR}" -std=c++23 -stdlib=libc++ -shared -fPIC "$check/check.cpp" -o "$check/lib.so" && \
    clang --target=riscv32-unknown-linux-gnu --sysroot=/opt/riscv32/sysroot --gcc-toolchain=/opt/riscv32 -fuse-ld=lld \
        -std=c17 -shared -fPIC "$check/check.c" -o "$check/lib.so" && \
    clang++ --target=x86_64-unknown-freebsd15 --sysroot=/opt/freebsd -fuse-ld=lld -std=c++23 -shared -fPIC \
        "$check/check.cpp" -o "$check/lib.so" && \
    rm -rf "$check"
# Fails the build unless every portable compiler links a threaded library, with no symbol left undefined, that the
# floor's runtime loads, sees Ubuntu's uapi constants, and runs 16-byte atomics and OpenMP on several threads. No floor
# runtime defines `<stacktrace>`, nor ppc64le's `<format>` and `<print>`, which need IEEE128 `to_chars`, so shipped code
# avoids them.
# Under QEMU the sysroot's loader would read the host's `ld.so.cache`, and libomp finds no x86 core topology.
RUN check=$(mktemp -d) && \
    printf '%s\n' '#include <linux/io_uring.h>' '#include <pthread.h>' '#include <stdio.h>' \
        'static void *run(void *x) { return x; }' \
        'int check(void) { pthread_t t; pthread_create(&t, 0, run, 0); pthread_join(t, 0); return printf("%d", IORING_OP_SEND_ZC); }' \
        >"$check/check.c" && \
    printf '%s\n' '#include <asm/hwcap.h>' 'unsigned long check_sve2(void) { return HWCAP2_SVE2; }' >"$check/hwcap.c" && \
    printf '%s\n' '#include <atomic>' '#include <charconv>' '#include <chrono>' '#include <thread>' \
        'long check(char const *text, std::atomic<int> &flag) {' \
        '    double value = 0; std::from_chars(text, text + 3, value); flag.wait(0); flag.notify_all();' \
        '    std::jthread([](std::stop_token token) { (void)token.stop_requested(); }).join();' \
        '    auto now = std::chrono::zoned_time("Europe/London", std::chrono::system_clock::now());' \
        '    return now.get_local_time().time_since_epoch().count() + long(value); }' >"$check/check.cpp" && \
    printf '%s\n' '#include <format>' '#include <print>' \
        'void check_format(double value) { std::print("{}", std::format("{:.3f}", value)); }' >"$check/format.cpp" && \
    printf '%s\n' '#include <omp.h>' '#include <stdio.h>' 'int main(void) {' '    int seen = 0;' \
        '#pragma omp parallel for reduction(max : seen)' \
        '    for (int i = 0; i < 64; ++i) seen = seen > omp_get_thread_num() + 1 ? seen : omp_get_thread_num() + 1;' \
        '    printf("%d\n", seen); return seen < 2 || omp_get_max_threads() < 2; }' >"$check/omp.c" && \
    printf '%s\n' '#include <stdatomic.h>' 'struct pair { long low, high; };' 'static _Atomic struct pair value;' \
        'int main(void) { struct pair expected = {0, 0}, desired = {1, 2};' \
        '    return !atomic_compare_exchange_strong(&value, &expected, desired) || atomic_load(&value).high != 2; }' \
        >"$check/atomic.c" && \
    aarch64-portable-linux-gnu-clang -c "$check/hwcap.c" -o "$check/hwcap.o" && \
    for arch in x86_64 aarch64 ppc64le s390x riscv64; do \
        "$arch-portable-linux-gnu-clang" -std=c17 -shared -fPIC -pthread -Wl,-z,defs "$check/check.c" -o "$check/c.so" && \
        fatwheels-portable-check "$check/c.so" && \
        "$arch-portable-linux-gnu-clang" -std=c17 "$check/atomic.c" -latomic -Wl,-z,defs -o "$check/atomic" && \
        LD_LIBRARY_PATH=/lib64 "qemu-$arch" -L "/opt/portable/$arch" "$check/atomic" && \
        fatwheels-portable-check "$check/atomic" || exit 1; \
        sources="$check/check.cpp" && { [ "$arch" = ppc64le ] || sources="$sources $check/format.cpp"; } && \
        "$arch-portable-linux-gnu-clang++" -std=c++23 -shared -fPIC -pthread -Wl,-z,defs $sources -o "$check/cpp.so" && \
        fatwheels-portable-check "$check/cpp.so" && \
        "$arch-portable-linux-gnu-clang" -fopenmp -Wl,-z,defs "$check/omp.c" -o "$check/omp" && \
        OMP_NUM_THREADS=4 KMP_AFFINITY=disabled LD_LIBRARY_PATH=/lib64 "qemu-$arch" -L "/opt/portable/$arch" "$check/omp" && \
        fatwheels-portable-check "$check/omp" || exit 1; \
    done && \
    rm -rf "$check"

# Every other image layers over `core-cpu`. Published builds pass the `core-cpu` image just pushed as `CORE_BASE`, and
# the `sdk-rust` one as `SDK_RUST_BASE`, so their C layer is that image's, byte for byte.

# Every supported CPython at the paths, and with the auditwheel settings, of a manylinux image, so cibuildwheel takes
# this image as one and Linux wheels build with the portable compilers like every other artifact.
FROM ${CORE_BASE} AS sdk-python-base
ARG UV=0.13.13
ARG UV_SHA256_AARCH64=0fde2c32458c8679c6abfd391a99a3c313527d777859ac2331aa9882bff0aa9e
ARG UV_SHA256_X86_64=f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9
ARG PYTHONS="3.12 3.13 3.14 3.14t 3.15 3.15t"
ARG AUDITWHEEL=6.8.2
ARG BUILD=1.6.1
ARG PATCHELF=0.19.3.0
LABEL org.opencontainers.image.title="FatWheels SDK Python" \
      org.opencontainers.image.description="The core-cpu image plus CPython ${PYTHONS} with build ${BUILD} at manylinux paths, uv ${UV}, auditwheel ${AUDITWHEEL} and patchelf ${PATCHELF}"
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python UV_TOOL_DIR=/opt/uv/tools UV_TOOL_BIN_DIR=/usr/local/bin
# uv marks its interpreters externally managed, unlike manylinux's, and cibuildwheel expects each to carry `build`.
# `cp39-cp39` is cibuildwheel's hard-coded utility interpreter path, pointed at the oldest interpreter here.
# auditwheel would find libraries through the host's loader cache, so it searches the sysroot's graftable ones first.
RUN arch=$(uname -m) && sha=$([ "$arch" = aarch64 ] && echo "$UV_SHA256_AARCH64" || echo "$UV_SHA256_X86_64") && \
    curl -fsSLo /tmp/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/${UV}/uv-${arch}-unknown-linux-gnu.tar.gz" && \
    echo "$sha  /tmp/uv.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz && \
    uv python install ${PYTHONS} && mkdir /opt/python && \
    for version in ${PYTHONS}; do \
        minor=${version%t} && tag=cp$(echo "$minor" | tr -d .) && \
        python=$(uv python find --managed-python "$version") && \
        ln -s "$(dirname "$(dirname "$python")")" "/opt/python/$tag-$tag${version#"$minor"}" || exit 1; \
    done && \
    ln -s "$(ls /opt/python | head -n 1)" /opt/python/cp39-cp39 && \
    rm -f "${UV_PYTHON_INSTALL_DIR}"/*/lib/python3*/EXTERNALLY-MANAGED && \
    for python in /opt/python/cp3*-cp3*/bin/python; do uv pip install --python "$python" "build==${BUILD}" || exit 1; done && \
    uv tool install "auditwheel==${AUDITWHEEL}" && uv tool install "patchelf==${PATCHELF}" && \
    rm /usr/local/bin/auditwheel && \
    printf '%s\n' '#!/bin/sh' \
        'LD_LIBRARY_PATH="/opt/portable/$(uname -m)/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec /opt/uv/tools/auditwheel/bin/auditwheel "$@"' \
        >/usr/local/bin/auditwheel && chmod 755 /usr/local/bin/auditwheel
# Fails the build unless auditwheel grafts the sysroot's libomp into a manylinux_2_28 wheel.
RUN arch=$(uname -m) && check=$(mktemp -d) && mkdir -p "$check/w/probe" "$check/w/probe-0.dist-info" && \
    printf '%s\n' 'void scale(float *x, int n) {' '#pragma omp parallel for' '    for (int i = 0; i < n; ++i) x[i] *= 2;' '}' \
        >"$check/omp.c" && \
    "$arch-portable-linux-gnu-clang" -fopenmp -shared -fPIC "$check/omp.c" -o "$check/w/probe/omp.so" && \
    printf '%s\n' 'Metadata-Version: 2.1' 'Name: probe' 'Version: 0' >"$check/w/probe-0.dist-info/METADATA" && \
    printf '%s\n' 'Wheel-Version: 1.0' 'Generator: fatwheels' 'Root-Is-Purelib: false' "Tag: py3-none-linux_$arch" \
        >"$check/w/probe-0.dist-info/WHEEL" && \
    printf '%s\n' 'probe/omp.so,,' 'probe-0.dist-info/METADATA,,' 'probe-0.dist-info/WHEEL,,' 'probe-0.dist-info/RECORD,,' \
        >"$check/w/probe-0.dist-info/RECORD" && \
    cd "$check/w" && /opt/python/cp312-cp312/bin/python -m zipfile -c "$check/probe-0-py3-none-linux_$arch.whl" probe probe-0.dist-info && \
    auditwheel repair --plat "manylinux_2_28_$arch" -w "$check/out" "$check/probe-0-py3-none-linux_$arch.whl" && \
    /opt/python/cp312-cp312/bin/python -m zipfile -l "$check"/out/*.whl | grep -q 'libs/libomp' && \
    cd / && rm -rf "$check"

# cibuildwheel and auditwheel read the architecture from manylinux's variables, and builds take the portable compilers.
FROM sdk-python-base AS sdk-python-amd64
ENV AUDITWHEEL_ARCH=x86_64 AUDITWHEEL_PLAT=manylinux_2_28_x86_64 AUDITWHEEL_POLICY=manylinux_2_28 \
    CC=x86_64-portable-linux-gnu-clang CXX=x86_64-portable-linux-gnu-clang++

FROM sdk-python-base AS sdk-python-arm64
ENV AUDITWHEEL_ARCH=aarch64 AUDITWHEEL_PLAT=manylinux_2_28_aarch64 AUDITWHEEL_POLICY=manylinux_2_28 \
    CC=aarch64-portable-linux-gnu-clang CXX=aarch64-portable-linux-gnu-clang++

FROM sdk-python-${TARGETARCH} AS sdk-python

FROM ${CORE_BASE} AS sdk-rust
ARG RUST=1.100.1
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_SHA256_AARCH64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
ARG RUSTUP_SHA256_X86_64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
LABEL org.opencontainers.image.title="FatWheels SDK Rust" \
      org.opencontainers.image.description="The core-cpu image plus Rust ${RUST} with clippy, rustfmt, and its Armv7 and i686 targets"
# Cargo links with the compilers the image names, as it otherwise calls a bare `cc` the image does not carry.
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:${PATH} \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=clang CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
    CARGO_TARGET_ARMV7_UNKNOWN_LINUX_GNUEABIHF_LINKER=arm-linux-gnueabihf-gcc-15 \
    CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_LINKER=i686-linux-gnu-gcc-15
RUN arch=$(uname -m) && sha=$([ "$arch" = aarch64 ] && echo "$RUSTUP_SHA256_AARCH64" || echo "$RUSTUP_SHA256_X86_64") && \
    curl -fsSLo /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${arch}-unknown-linux-gnu/rustup-init" && \
    echo "$sha  /tmp/rustup-init" | sha256sum -c - && chmod +x /tmp/rustup-init && \
    /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST}" --component clippy,rustfmt \
        --target armv7-unknown-linux-gnueabihf,i686-unknown-linux-gnu && \
    rm /tmp/rustup-init && \
    cargo new -q --vcs none /tmp/check && \
    cargo build -q --offline --manifest-path /tmp/check/Cargo.toml && /tmp/check/target/debug/check && \
    cargo build -q --offline --manifest-path /tmp/check/Cargo.toml --target armv7-unknown-linux-gnueabihf && \
    qemu-arm -L /usr/arm-linux-gnueabihf /tmp/check/target/armv7-unknown-linux-gnueabihf/debug/check && \
    cargo build -q --offline --manifest-path /tmp/check/Cargo.toml --target i686-unknown-linux-gnu && \
    qemu-i386 -L /usr/i686-linux-gnu /tmp/check/target/i686-unknown-linux-gnu/debug/check && rm -rf /tmp/check

FROM ${SDK_RUST_BASE} AS sdk-wasm
ARG EMSCRIPTEN=7.0.1
ARG EMSDK_COMMIT=a7c808831a666cc903fedb906c171a718cd97341
ARG NODE=26.14.0
ARG NODE_SHA256_AARCH64=99064162db575e6a4cf77a6c34ea278b41d535808078766ec6ebd833915e872b
ARG NODE_SHA256_X86_64=9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1
ARG WASM_TOOLS=1.263.0
ARG WASM_TOOLS_SHA256_AARCH64=773b5e6bf957f0d93a9a337c9c5fc4c35509706301a80799f57a76fa367fd1ca
ARG WASM_TOOLS_SHA256_X86_64=21c036c1740a0552124c79c6e2170cb61c5b016005671a6d5bc06cf642165431
ARG WASI_SDK=34
ARG WASI_SDK_SHA256_AARCH64=f7e243dff54d60bcc576e94d6166b69f410f2500ae4a9ceef34315be10e77971
ARG WASI_SDK_SHA256_X86_64=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
ARG WASMTIME=51.0.0
ARG WASMTIME_SHA256_AARCH64=a263f34aefad1b24ba4d9ca635ddfea415f4acfe3f3f1bb6d4525c34fc6a7397
ARG WASMTIME_SHA256_X86_64=a18020674fac4107f329bc9ed720ea9c88e4b30a61e8a527787bcce051123d32
# wasi-threads runs on Wasmtime 46 and older, so threaded programs run under the 36 LTS line, as `wasmtime-threads`.
ARG WASMTIME_THREADS=36.0.23
ARG WASMTIME_THREADS_SHA256_AARCH64=22f4ce82a6b31df2f9f62e27bb1f6ae08e88c4fc4455eb831306018945f701da
ARG WASMTIME_THREADS_SHA256_X86_64=f2887b12e6a53dd5c2b6649b99e39a4cbf242ee50f246e9cbd31baa32e80a835
ARG WASMER=7.5.0
ARG WASMER_SHA256_AARCH64=903dadb34ba984d981a9bdd2ed1e456dab862c4489d65d2498ad5e7cf1a1fe87
ARG WASMER_SHA256_X86_64=23f99818deaad93859f8bb8292af81f0c39f25aea19eaccfb72fc7c9e8a3fae9
LABEL org.opencontainers.image.title="FatWheels SDK Wasm" \
      org.opencontainers.image.description="The sdk-rust image plus its Wasm targets, Emscripten ${EMSCRIPTEN}, Node ${NODE}, WASI SDK ${WASI_SDK}, Wasmtime ${WASMTIME} and ${WASMTIME_THREADS} LTS, Wasmer ${WASMER} and wasm-tools ${WASM_TOOLS}"
RUN rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-unknown-unknown
# Emscripten keeps its prebuilt `cache` sysroot, which every job would otherwise rebuild, and drops the editor and
# fuzzing tools.
RUN git init -q /opt/emsdk && \
    git -C /opt/emsdk fetch -q --depth 1 https://github.com/emscripten-core/emsdk "${EMSDK_COMMIT}" && \
    git -C /opt/emsdk checkout -q FETCH_HEAD && \
    /opt/emsdk/emsdk install "${EMSCRIPTEN}" >/dev/null && /opt/emsdk/emsdk activate "${EMSCRIPTEN}" >/dev/null && \
    rm -rf /opt/emsdk/.git /opt/emsdk/downloads /opt/emsdk/upstream/emscripten/test \
        /opt/emsdk/upstream/bin/clangd /opt/emsdk/upstream/bin/clang-scan-deps /opt/emsdk/upstream/bin/wasm-fuzz-* \
        /opt/emsdk/upstream/bin/wasm-reduce /opt/emsdk/upstream/bin/wasm-shell
RUN arch=$(uname -m) && pick() { [ "$arch" = aarch64 ] && echo "$1" || echo "$2"; } && \
    node_arch=$(pick arm64 x64) && \
    curl -fsSLo /tmp/node.tar.xz "https://nodejs.org/dist/v${NODE}/node-v${NODE}-linux-${node_arch}.tar.xz" && \
    echo "$(pick "$NODE_SHA256_AARCH64" "$NODE_SHA256_X86_64")  /tmp/node.tar.xz" | sha256sum -c - && \
    mkdir /opt/node && tar -xJf /tmp/node.tar.xz -C /opt/node --strip-components=1 && rm /tmp/node.tar.xz && \
    ln -s /opt/node/bin/node /opt/node/bin/npm /opt/node/bin/npx /usr/local/bin/ && \
    wasm_tools_archive="wasm-tools-${WASM_TOOLS}-${arch}-linux" && \
    curl -fsSLo /tmp/wasm-tools.tar.gz \
        "https://github.com/bytecodealliance/wasm-tools/releases/download/v${WASM_TOOLS}/${wasm_tools_archive}.tar.gz" && \
    echo "$(pick "$WASM_TOOLS_SHA256_AARCH64" "$WASM_TOOLS_SHA256_X86_64")  /tmp/wasm-tools.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/wasm-tools.tar.gz -C /usr/local/bin --strip-components=1 "${wasm_tools_archive}/wasm-tools" && \
    rm /tmp/wasm-tools.tar.gz && \
    sdk_arch=$(pick arm64 x86_64) && \
    curl -fsSLo /tmp/wasi-sdk.tar.gz \
        "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-${WASI_SDK}/wasi-sdk-${WASI_SDK}.0-${sdk_arch}-linux.tar.gz" && \
    echo "$(pick "$WASI_SDK_SHA256_AARCH64" "$WASI_SDK_SHA256_X86_64")  /tmp/wasi-sdk.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/wasi-sdk.tar.gz -C /opt && mv "/opt/wasi-sdk-${WASI_SDK}.0-${sdk_arch}-linux" /opt/wasi-sdk && \
    rm -rf /tmp/wasi-sdk.tar.gz /opt/wasi-sdk/share/wasi-sysroot/*/wasm32-wasip2 /opt/wasi-sdk/lib/liblldb* && \
    for runtime in "${WASMTIME}:wasmtime:$(pick "$WASMTIME_SHA256_AARCH64" "$WASMTIME_SHA256_X86_64")" \
            "${WASMTIME_THREADS}:wasmtime-threads:$(pick "$WASMTIME_THREADS_SHA256_AARCH64" "$WASMTIME_THREADS_SHA256_X86_64")"; do \
        version=${runtime%%:*} && rest=${runtime#*:} && name=${rest%%:*} && sha=${rest#*:} && \
        curl -fsSLo /tmp/wasmtime.tar.xz \
            "https://github.com/bytecodealliance/wasmtime/releases/download/v${version}/wasmtime-v${version}-${arch}-linux.tar.xz" && \
        echo "$sha  /tmp/wasmtime.tar.xz" | sha256sum -c - && \
        tar -xJf /tmp/wasmtime.tar.xz -O "wasmtime-v${version}-${arch}-linux/wasmtime" >"/usr/local/bin/$name" && \
        chmod +x "/usr/local/bin/$name" && rm /tmp/wasmtime.tar.xz || exit 1; \
    done && \
    curl -fsSLo /tmp/wasmer.tar.gz \
        "https://github.com/wasmerio/wasmer/releases/download/v${WASMER}/wasmer-linux-$(pick aarch64 amd64).tar.gz" && \
    echo "$(pick "$WASMER_SHA256_AARCH64" "$WASMER_SHA256_X86_64")  /tmp/wasmer.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/wasmer.tar.gz -C /usr/local bin/wasmer && rm /tmp/wasmer.tar.gz
ENV EMSDK=/opt/emsdk EM_CONFIG=/opt/emsdk/.emscripten WASI_SDK_PATH=/opt/wasi-sdk PATH=/opt/emsdk/upstream/emscripten:${PATH}
# Check Emscripten in Node, Preview 1 on both Wasmtime runners and Wasmer, and cooperative threads in Preview 3.
RUN test "$(node --version)" = "v${NODE}" && \
    printf '%s\n' '#include <cstdio>' '#include <thread>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { int ready = 0; std::thread([&] { ready = std::to_underlying(ready_t::yes_k); }).join();' \
        '    std::printf("%d\n", ready); }' >/tmp/check.cpp && \
    printf '%s\n' 'fn main() { let ready = std::thread::spawn(|| 1).join().unwrap(); println!("{ready}"); }' >/tmp/check.rs && \
    threads='-W relaxed-simd=y,threads=y,exceptions=y -S threads=y,inherit-env=y --dir .' && \
    em++ -std=c++23 -pthread /tmp/check.cpp -o /tmp/check.js && out=$(node /tmp/check.js) && test "$out" = 1 && \
    /opt/wasi-sdk/bin/clang++ -std=c++23 -fno-exceptions --target=wasm32-wasip1-threads -pthread \
        -Wl,--import-memory,--export-memory,--max-memory=67108864 /tmp/check.cpp -o /tmp/check-threads.wasm && \
    out=$(wasmtime-threads run $threads /tmp/check-threads.wasm) && test "$out" = 1 && \
    /opt/wasi-sdk/bin/clang++ --target=wasm32-wasip3 \
        --sysroot=/opt/wasi-sdk/share/wasi-sysroot/experimental-coop-threads -std=c++23 -fno-exceptions -pthread \
        /tmp/check.cpp -o /tmp/check-coop.wasm && \
    out=$(wasmtime run -W component-model-threading=y /tmp/check-coop.wasm) && test "$out" = 1 && \
    rustc --edition 2024 --target wasm32-wasip1-threads /tmp/check.rs -o /tmp/check-threads-rust.wasm && \
    out=$(wasmtime-threads run $threads /tmp/check-threads-rust.wasm) && test "$out" = 1 && \
    printf '%s\n' '#include <cstdio>' 'int main() { std::printf("1\n"); }' >/tmp/check.cpp && \
    /opt/wasi-sdk/bin/clang++ -std=c++23 -fno-exceptions /tmp/check.cpp -o /tmp/check.wasm && \
    wasm-tools validate /tmp/check.wasm && \
    out=$(wasmtime /tmp/check.wasm) && test "$out" = 1 && out=$(wasmer run /tmp/check.wasm) && test "$out" = 1 && \
    printf '%s\n' 'int main() { try { throw 1; } catch (int value) { return value != 1; } }' >/tmp/check.cpp && \
    /opt/wasi-sdk/bin/clang++ --target=wasm32-wasip1 -std=c++23 -fwasm-exceptions \
        -mllvm -wasm-use-legacy-eh=false /tmp/check.cpp -lunwind -o /tmp/check-eh.wasm && \
    wasmtime run /tmp/check-eh.wasm && \
    printf '%s\n' 'fn main() { println!("1"); }' >/tmp/check.rs && \
    rustc --edition 2024 --target wasm32-wasip1 /tmp/check.rs -o /tmp/check-rust.wasm && \
    out=$(wasmtime /tmp/check-rust.wasm) && test "$out" = 1 && \
    rustc --edition 2024 --target wasm32-unknown-unknown --crate-type cdylib /tmp/check.rs -o /tmp/check-rust-unknown.wasm && \
    rm -f /tmp/check*

# Google ships the NDK's host binaries for x86-64 alone, so `sdk-android` publishes for amd64. The jobs target API level
# 28, so the other levels' libraries, the debugger, Python and the profilers go.
FROM ${SDK_RUST_BASE} AS sdk-android
ARG NDK=r29
ARG NDK_SHA256=4abbbcdc842f3d4879206e9695d52709603e52dd68d3c1fff04b3b5e7a308ecf
ARG ANDROID_API=28
LABEL org.opencontainers.image.title="FatWheels SDK Android" \
      org.opencontainers.image.description="The sdk-rust image plus its Android targets and Android NDK ${NDK}"
RUN rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
RUN apt-get update && apt-get install -y --no-install-recommends unzip && \
    curl -fsSLo /tmp/ndk.zip "https://dl.google.com/android/repository/android-ndk-${NDK}-linux.zip" && \
    echo "${NDK_SHA256}  /tmp/ndk.zip" | sha256sum -c - && \
    unzip -q /tmp/ndk.zip -d /opt && mv "/opt/android-ndk-${NDK}" /opt/android-ndk && rm /tmp/ndk.zip && \
    apt-get purge -y unzip && rm -rf /var/lib/apt/lists/* && \
    prebuilt=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 && \
    rm -rf /opt/android-ndk/simpleperf /opt/android-ndk/shader-tools /opt/android-ndk/prebuilt "$prebuilt/python3" \
        "$prebuilt"/bin/lldb* "$prebuilt"/lib/liblldb* "$prebuilt"/lib/lldb* "$prebuilt/bin/clangd" "$prebuilt/bin/clang-tidy" && \
    for level in "$prebuilt"/sysroot/usr/lib/*/[0-9]*; do \
        [ "${level##*/}" = "${ANDROID_API}" ] || rm -rf "$level" || exit 1; \
    done
# Cargo and the `cc` crate build for each Android target through the NDK's Clang at the API level the jobs target.
ENV ANDROID_NDK_HOME=/opt/android-ndk ANDROID_NDK_ROOT=/opt/android-ndk \
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang \
    CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_LINKER=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/armv7a-linux-androideabi${ANDROID_API}-clang \
    CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android${ANDROID_API}-clang \
    CC_aarch64_linux_android=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang \
    CXX_aarch64_linux_android=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang++ \
    CC_armv7_linux_androideabi=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/armv7a-linux-androideabi${ANDROID_API}-clang \
    CXX_armv7_linux_androideabi=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/armv7a-linux-androideabi${ANDROID_API}-clang++ \
    CC_x86_64_linux_android=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android${ANDROID_API}-clang \
    CXX_x86_64_linux_android=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android${ANDROID_API}-clang++
# Fails the build unless the NDK's Clang compiles and links a C++23 program, and Cargo links a crate through those
# defaults, for each Android target; no emulator runs Android here.
RUN prebuilt=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin && \
    printf '%s\n' '#include <cstdio>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { std::printf("%d\n", std::to_underlying(ready_t::yes_k)); }' >/tmp/check.cpp && \
    for target in aarch64-linux-android armv7a-linux-androideabi x86_64-linux-android; do \
        "$prebuilt/${target}${ANDROID_API}-clang++" -std=c++23 /tmp/check.cpp -o /tmp/check || exit 1; \
    done && \
    cargo new -q --vcs none /tmp/check-rust && \
    for target in aarch64-linux-android armv7-linux-androideabi x86_64-linux-android; do \
        cargo build -q --offline --manifest-path /tmp/check-rust/Cargo.toml --target "$target" || exit 1; \
    done && rm -rf /tmp/check*

# GenMC v0.20 supports LLVM 19 to 22, and its passes lack the `printPipeline` LLVM 23's pass manager requires, so the
# model checker and its clients compile with Clang 22 until a GenMC release supports 23.
FROM ${UBUNTU} AS genmc
ARG GENMC_COMMIT=fab5bba7d9efaf76990227c2f59d62c11c7ea2a3
ARG JOBS=
COPY --from=scripts /install-llvm /usr/local/bin/install-llvm
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git cmake ninja-build libffi-dev zlib1g-dev libedit-dev && \
    install-llvm 22 clang-22 llvm-22-dev
RUN git init -q /tmp/genmc && \
    git -C /tmp/genmc fetch -q --depth 1 https://github.com/MPI-SWS/genmc "${GENMC_COMMIT}" && \
    git -C /tmp/genmc checkout -q FETCH_HEAD && \
    cmake -S /tmp/genmc -B /tmp/genmc/build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/opt/genmc \
        -D CMAKE_C_COMPILER=clang-22 -D CMAKE_CXX_COMPILER=clang++-22 -D CMAKE_PREFIX_PATH=/usr/lib/llvm-22 && \
    cmake --build /tmp/genmc/build --parallel ${JOBS:-$(nproc)} && \
    cmake --install /tmp/genmc/build --strip

# Spin's last tag, 6.5.2, dates from 2019; its master carries 6.5.3. `char` is unsigned on Arm, where the LTL
# lexer's `c != -1` would never see the end of its input.
FROM ${UBUNTU} AS spin
ARG SPIN_COMMIT=e21106ff7e58afe79275b3ca10179556afa97aa2
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git make gcc libc6-dev bison && \
    git init -q /tmp/spin && \
    git -C /tmp/spin fetch -q --depth 1 https://github.com/nimble-code/Spin "${SPIN_COMMIT}" && \
    git -C /tmp/spin checkout -q FETCH_HEAD && \
    make -C /tmp/spin/Src CC="gcc -fsigned-char" && \
    install -D /tmp/spin/Src/spin /opt/spin/bin/spin

FROM ${CORE_BASE} AS core-verify
LABEL org.opencontainers.image.title="FatWheels Core Verify" \
      org.opencontainers.image.description="The core-cpu image plus GenMC and Spin, to model-check concurrent code"
# Spin hard-codes the bare `gcc` and `cc`, which `core-cpu` names only by version.
RUN ln -s /usr/bin/gcc-15 /usr/local/bin/gcc && ln -s /usr/bin/gcc-15 /usr/local/bin/cc
COPY --from=spin /opt/spin/bin/spin /usr/local/bin/
# `genmc` links `libLLVM` from Clang 22 and includes its runtime headers in every client it compiles.
COPY --from=genmc /opt/genmc/bin/genmc /opt/genmc/bin/
COPY --from=genmc /opt/genmc/include/genmc/runtime/ /opt/genmc/include/genmc/runtime/
ENV GENMC=/opt/genmc/bin/genmc GENMC_CLANG=clang++-22

# AMD's image carries every precompiled ROCm math and ML library, about 30 GB of them. HIP compilation
# needs only ROCm's Clang, without its Fortran and MLIR parts, the HIP runtime and the headers: about 1 GB.
FROM ${ROCM} AS rocm-amd64
RUN mkdir -p /rocm && cd /opt/rocm/core && \
    tar -cf - --no-wildcards-match-slash \
        --exclude='lib/llvm/lib/*.a' --exclude='lib/llvm/lib/*MLIR*' --exclude='lib/llvm/lib/*mlir*' \
        --exclude='lib/llvm/bin/*flang*' --exclude='lib/llvm/bin/mlir-*' --exclude='lib/llvm/bin/fir-opt' \
        --exclude='lib/llvm/bin/bbc' --exclude='lib/llvm/bin/tco' \
        include libexec share/hip lib/cmake lib/llvm lib/rocm_sysdeps bin/hip* lib/libamdhip64.so* \
        lib/libhsa-runtime64.so* lib/libamd_comgr.so* lib/librocm_kpack.so* lib/librocprofiler-register.so* | \
        tar -xf - -C /rocm

# AMD publishes ROCm for x86-64 alone, so the Arm image, as for Grace Hopper, carries CUDA only.
FROM ${UBUNTU} AS rocm-arm64
RUN mkdir -p /rocm

FROM rocm-${TARGETARCH} AS rocm

# ROCm's Clang compiles AMD code objects. NVCC 13.5 supports Clang hosts up to 22, and with 23, even under
# `-allow-unsupported-compiler`, its front end rejects libstdc++ 15's `<atomic>`, so every unit using it fails.
FROM ${CORE_BASE} AS core-gpu-base
ARG CUDA=13.5
LABEL org.opencontainers.image.title="FatWheels Core GPU" \
      org.opencontainers.image.description="The core-cpu image plus CUDA 13.5, and ROCm 10.0 on x86-64, for NVIDIA and AMD device code"
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev python3-venv && \
    repository=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604 && \
    platform=$(uname -m | sed 's/aarch64/sbsa/') && \
    curl -fsSLo /tmp/cuda-keyring.deb "${repository}/${platform}/cuda-keyring_1.1-1_all.deb" && \
    dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb && apt-get update && \
    suffix=$(echo "${CUDA}" | tr . -) && \
    apt-get install -y --no-install-recommends \
        "cuda-minimal-build-${suffix}" "cuda-driver-dev-${suffix}" "cuda-nvdisasm-${suffix}" \
        "cuda-libraries-dev-${suffix}" "cuda-nvml-dev-${suffix}" && \
    rm -rf /var/lib/apt/lists/*
# AMD's own layout: the versioned tree behind `core`, and the paths CMake and Clang look for linked to it.
COPY --from=rocm /rocm /opt/rocm/core
RUN if [ -d /opt/rocm/core/lib ]; then \
        for path in bin include lib libexec; do ln -s core/$path /opt/rocm/$path; done && \
        ln -s core/lib/llvm /opt/rocm/llvm && ln -s core/lib/llvm/amdgcn /opt/rocm/amdgcn && \
        echo /opt/rocm/core/lib >/etc/ld.so.conf.d/rocm.conf && ldconfig; \
    else rm -r /opt/rocm; fi
# NVCC's host compiler hosts every unit, so CMake needs no compiler flags.
ENV PATH=/usr/local/cuda-${CUDA}/bin:${PATH} CC=clang-22 CXX=clang++-22 CUDAHOSTCXX=clang++-22
# Fails the build unless C, C++ and CUDA configure from those defaults and `CUDA_STANDARD 23` reaches NVCC as C++23.
RUN check=$(mktemp -d) && \
    printf '%s\n' 'cmake_minimum_required(VERSION 3.28)' 'project(cuda_standard LANGUAGES C CXX CUDA)' \
        'add_library(cuda_standard OBJECT check.cu host.cpp)' \
        'set_target_properties(cuda_standard PROPERTIES CUDA_STANDARD 23 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 23)' \
        >"$check/CMakeLists.txt" && \
    printf '%s\n' 'static_assert(__cplusplus > 202002L);' '__global__ void check() {}' >"$check/check.cu" && \
    printf '%s\n' 'static_assert(__cplusplus > 202002L);' 'int host() { return 0; }' >"$check/host.cpp" && \
    cmake -S "$check" -B "$check/build" -G Ninja -D CMAKE_CUDA_ARCHITECTURES=80 >/dev/null && \
    cmake --build "$check/build" && rm -rf "$check"
# Fails the build unless NVCC and Clang's CUDA mode each build a kernel into a shared library, so a trim can never
# drop a header Clang's CUDA prelude includes.
RUN check=$(mktemp -d) && \
    printf '%s\n' '#include <cuda_runtime.h>' '__global__ void twice(float *x) { x[threadIdx.x] *= 2; }' \
        'extern "C" int launch(float *x) { twice<<<1, 32>>>(x); return cudaGetLastError(); }' >"$check/check.cu" && \
    nvcc -ccbin clang++-22 -std=c++23 -arch=sm_80 -shared -Xcompiler -fPIC "$check/check.cu" -o "$check/libnvcc.so" && \
    clang++ -x cuda --cuda-path="/usr/local/cuda-${CUDA}" --cuda-gpu-arch=sm_80 -std=c++23 -fPIC -c "$check/check.cu" \
        -o "$check/check.o" && \
    clang++ -shared "$check/check.o" -L"/usr/local/cuda-${CUDA}/lib64" -lcudart -o "$check/libclang.so" && \
    rm -rf "$check"

FROM core-gpu-base AS core-gpu-arm64

# ROCm's Clang compiles HIP, and CMake finds ROCm's packages, only where ROCm ships.
FROM core-gpu-base AS core-gpu-amd64
ENV HIPCXX=/opt/rocm/llvm/bin/clang++ CMAKE_PREFIX_PATH=/opt/rocm
# Fails the build unless ROCm's Clang builds a HIP kernel into a shared library.
RUN check=$(mktemp -d) && \
    printf '%s\n' '#include <hip/hip_runtime.h>' '__global__ void twice(float *x) { x[threadIdx.x] *= 2; }' \
        'extern "C" int launch(float *x) { twice<<<1, 32>>>(x); return hipGetLastError(); }' >"$check/check.hip" && \
    "$HIPCXX" -x hip --offload-arch=gfx942 --rocm-path=/opt/rocm -std=c++23 -shared -fPIC "$check/check.hip" \
        -L/opt/rocm/lib -lamdhip64 -o "$check/libhip.so" && \
    rm -rf "$check"

FROM core-gpu-${TARGETARCH} AS core-gpu
