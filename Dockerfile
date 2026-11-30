# syntax=docker/dockerfile:1

# Toolchain images for building and validating code that ships multi-versioned CPU kernels and
# NVIDIA and AMD GPU code in one package. FatWheels' CI runs in them, and so can any other project's.
#
# - `cpu`: Clang 23, Clang 22 with libc++ 22, GCC 16.2 and 15, CMake 4.4.5, static QEMU user-mode, GCC 15 sysroots
#   and, on x86-64, Intel SDE, to cross-compile every CPU capability and run it under emulation.
# - `verify`: GenMC, Spin and the Clang 22 that GenMC compiles its clients with, to model-check concurrent code.
# - `gpu`: CUDA 13.5, plus ROCm 10.0 on x86-64, and CMake 4.4.5, to compile NVIDIA and AMD device code side by side.
# - `manylinux`: PyPA's manylinux with GCC 15, to build Python wheels.
# - `rust`, `wasm`, `android`: SDK images over `cpu`, adding Rust, the WebAssembly toolchains and the Android NDK.
#
# Each publishes as `ghcr.io/ashvardanian/fatwheels:<target>-<commit>`, and every pin is an `ARG`.

ARG UBUNTU=ubuntu:26.04
# ROCm 10.0's Clang is LLVM 23 too, matching `LLVM`; 10.1 moved to 24.
ARG ROCM=rocm/dev-ubuntu-26.04:10.0.0-full
ARG LLVM=23
ARG TARGETARCH
# The SDK images' bases: local stages by default, the just-published images when CI builds them.
ARG CPU_BASE=cpu
ARG RUST_BASE=rust

# Installs the given packages of one LLVM major version from apt.llvm.org, by default Clang, LLD, the LLVM tools and
# the sanitizer runtimes.
FROM scratch AS scripts
COPY --chmod=755 <<'EOF' /install-llvm
#!/bin/sh
set -eu
. /etc/os-release
version=$1
shift
[ $# -gt 0 ] || set -- "clang-$version" "lld-$version" "llvm-$version" "libclang-rt-$version-dev"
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

FROM ${UBUNTU} AS cpu
ARG LLVM
ARG LLVM_FLOOR=22
# Every stage inherits Ubuntu's own title, description and version labels unless it sets its own.
LABEL org.opencontainers.image.source=https://github.com/ashvardanian/FatWheels \
      org.opencontainers.image.title="FatWheels CPU" \
      org.opencontainers.image.description="Clang 23, Clang ${LLVM_FLOOR} with libc++ ${LLVM_FLOOR}, GCC 16.2 and 15, CMake 4.4.5, QEMU, SDE and cross sysroots to build and emulate CPU capabilities" \
      org.opencontainers.image.version=""
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=scripts /install-llvm /usr/local/bin/install-llvm
COPY --from=scripts /dpkg-excludes /etc/dpkg/dpkg.cfg.d/fatwheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git ninja-build make python3 python3-pytest xz-utils binutils \
        gcc-15 g++-15 "clang-${LLVM_FLOOR}" "lld-${LLVM_FLOOR}" "libc++-${LLVM_FLOOR}-dev" "libc++abi-${LLVM_FLOOR}-dev" \
        libblocksruntime-dev pkg-config $([ "$(uname -m)" = x86_64 ] && echo qemu-system-x86) && \
    install-llvm "${LLVM}" && \
    apt-get install -y --no-install-recommends "libomp-${LLVM}-dev" && \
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
    packages="$packages g++-16-loongarch64-linux-gnu g++-16-powerpc64le-linux-gnu g++-16-arm-linux-gnueabihf" && \
    apt-get update && apt-get install -y --no-install-recommends $packages && \
    strip --strip-unneeded /usr/libexec/gcc-cross/*/*/cc1 /usr/libexec/gcc-cross/*/*/cc1plus /usr/libexec/gcc-cross/*/*/lto1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=qemu /opt/qemu/bin/ /usr/local/bin/
RUN for emulator in /usr/local/bin/qemu-*; do ln -s "${emulator##*/}" "${emulator}-static"; done && \
    for pair in loongarch64-linux-gnu:loongarch64 powerpc64le-linux-gnu:ppc64le arm-linux-gnueabihf:arm; do \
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

# Language and platform SDKs layer over `cpu`. Published builds pass the `cpu` image just pushed as `CPU_BASE`, and the
# `rust` one as `RUST_BASE`, so their C layer is that image's, byte for byte.
FROM ${CPU_BASE} AS rust
ARG RUST=1.100.1
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_SHA256_AARCH64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
ARG RUSTUP_SHA256_X86_64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
LABEL org.opencontainers.image.title="FatWheels Rust" \
      org.opencontainers.image.description="The cpu image plus Rust ${RUST} with clippy, rustfmt, and its Armv7 and i686 targets"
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

FROM ${RUST_BASE} AS wasm
ARG EMSCRIPTEN=6.0.9
ARG EMSDK_COMMIT=5eb0bde7585670252e8ba05e9d361627bffd08b5
ARG WASI_SDK=34
ARG WASI_SDK_SHA256_AARCH64=f7e243dff54d60bcc576e94d6166b69f410f2500ae4a9ceef34315be10e77971
ARG WASI_SDK_SHA256_X86_64=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
ARG WASMTIME=50.0.1
ARG WASMTIME_SHA256_AARCH64=d737e077416d78fbfb0a008229ec27d6a0fd5a4924874b8c38b293c850cf4094
ARG WASMTIME_SHA256_X86_64=685466455dd42a14774a86c36c8f2e45cbb9bd6d92a850139315df60a75498a5
# wasi-threads runs on Wasmtime 46 and older, so threaded programs run under the 36 LTS line, as `wasmtime-threads`.
ARG WASMTIME_THREADS=36.0.20
ARG WASMTIME_THREADS_SHA256_AARCH64=5b98344e0d53758b0584dda6b57afbf26a86ba3b5bbd38f9b0003b2a23b3761a
ARG WASMTIME_THREADS_SHA256_X86_64=66d843c88cd9ecd5ca31004301ee337b8750bf08a839d06c2e7598e531b06de8
ARG WASMER=7.5.0
ARG WASMER_SHA256_AARCH64=903dadb34ba984d981a9bdd2ed1e456dab862c4489d65d2498ad5e7cf1a1fe87
ARG WASMER_SHA256_X86_64=23f99818deaad93859f8bb8292af81f0c39f25aea19eaccfb72fc7c9e8a3fae9
LABEL org.opencontainers.image.title="FatWheels Wasm" \
      org.opencontainers.image.description="The rust image plus its Wasm targets, Emscripten ${EMSCRIPTEN}, WASI SDK ${WASI_SDK}, Wasmtime ${WASMTIME} and Wasmer ${WASMER}"
RUN rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-unknown-unknown
# Emscripten keeps its prebuilt `cache` sysroot, which every job would otherwise rebuild, and drops the editor and
# fuzzing tools; the WASI SDK drops the sysroots past Preview 1.
RUN git init -q /opt/emsdk && \
    git -C /opt/emsdk fetch -q --depth 1 https://github.com/emscripten-core/emsdk "${EMSDK_COMMIT}" && \
    git -C /opt/emsdk checkout -q FETCH_HEAD && \
    /opt/emsdk/emsdk install "${EMSCRIPTEN}" >/dev/null && /opt/emsdk/emsdk activate "${EMSCRIPTEN}" >/dev/null && \
    ln -s /opt/emsdk/node/*/bin/node /opt/emsdk/node/*/bin/npm /opt/emsdk/node/*/bin/npx /usr/local/bin/ && \
    rm -rf /opt/emsdk/.git /opt/emsdk/downloads /opt/emsdk/upstream/emscripten/test \
        /opt/emsdk/upstream/bin/clangd /opt/emsdk/upstream/bin/clang-scan-deps /opt/emsdk/upstream/bin/wasm-fuzz-* \
        /opt/emsdk/upstream/bin/wasm-reduce /opt/emsdk/upstream/bin/wasm-shell
RUN arch=$(uname -m) && pick() { [ "$arch" = aarch64 ] && echo "$1" || echo "$2"; } && \
    sdk_arch=$(pick arm64 x86_64) && \
    curl -fsSLo /tmp/wasi-sdk.tar.gz \
        "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-${WASI_SDK}/wasi-sdk-${WASI_SDK}.0-${sdk_arch}-linux.tar.gz" && \
    echo "$(pick "$WASI_SDK_SHA256_AARCH64" "$WASI_SDK_SHA256_X86_64")  /tmp/wasi-sdk.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/wasi-sdk.tar.gz -C /opt && mv "/opt/wasi-sdk-${WASI_SDK}.0-${sdk_arch}-linux" /opt/wasi-sdk && \
    rm -rf /tmp/wasi-sdk.tar.gz /opt/wasi-sdk/share/wasi-sysroot/*/wasm32-wasip2 /opt/wasi-sdk/share/wasi-sysroot/*/wasm32-wasip3 \
        /opt/wasi-sdk/share/wasi-sysroot/experimental-coop-threads /opt/wasi-sdk/lib/liblldb* && \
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
# Fails the build unless Emscripten, the WASI SDK and Rust each build a program, single- and multi-threaded for WASI,
# that Node, Wasmtime and Wasmer run to the expected output and a zero exit.
RUN printf '%s\n' '#include <cstdio>' '#include <thread>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { int ready = 0; std::thread([&] { ready = std::to_underlying(ready_t::yes_k); }).join();' \
        '    std::printf("%d\n", ready); }' >/tmp/check.cpp && \
    printf '%s\n' 'fn main() { let ready = std::thread::spawn(|| 1).join().unwrap(); println!("{ready}"); }' >/tmp/check.rs && \
    threads='-W threads=y -S threads=y' && \
    em++ -std=c++23 -pthread /tmp/check.cpp -o /tmp/check.js && out=$(node /tmp/check.js) && test "$out" = 1 && \
    /opt/wasi-sdk/bin/clang++ -std=c++23 -fno-exceptions --target=wasm32-wasip1-threads -pthread \
        -Wl,--import-memory,--export-memory,--max-memory=67108864 /tmp/check.cpp -o /tmp/check-threads.wasm && \
    out=$(wasmtime-threads run $threads /tmp/check-threads.wasm) && test "$out" = 1 && \
    rustc --edition 2024 --target wasm32-wasip1-threads /tmp/check.rs -o /tmp/check-threads-rust.wasm && \
    out=$(wasmtime-threads run $threads /tmp/check-threads-rust.wasm) && test "$out" = 1 && \
    printf '%s\n' '#include <cstdio>' 'int main() { std::printf("1\n"); }' >/tmp/check.cpp && \
    /opt/wasi-sdk/bin/clang++ -std=c++23 -fno-exceptions /tmp/check.cpp -o /tmp/check.wasm && \
    out=$(wasmtime /tmp/check.wasm) && test "$out" = 1 && out=$(wasmer run /tmp/check.wasm) && test "$out" = 1 && \
    printf '%s\n' 'fn main() { println!("1"); }' >/tmp/check.rs && \
    rustc --edition 2024 --target wasm32-wasip1 /tmp/check.rs -o /tmp/check-rust.wasm && \
    out=$(wasmtime /tmp/check-rust.wasm) && test "$out" = 1 && \
    rustc --edition 2024 --target wasm32-unknown-unknown --crate-type cdylib /tmp/check.rs -o /tmp/check-rust-unknown.wasm && \
    rm -f /tmp/check*

# Google ships the NDK's host binaries for x86-64 alone, so `android` publishes for amd64. The jobs target API level
# 28, so the other levels' libraries, the debugger, Python and the profilers go.
FROM ${RUST_BASE} AS android
ARG NDK=r29
ARG NDK_SHA256=4abbbcdc842f3d4879206e9695d52709603e52dd68d3c1fff04b3b5e7a308ecf
ARG ANDROID_API=28
LABEL org.opencontainers.image.title="FatWheels Android" \
      org.opencontainers.image.description="The rust image plus its Android targets and Android NDK ${NDK}"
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

# Neither checker needs the CPU image's emulators or sysroots, so this one starts from Ubuntu itself.
FROM ${UBUNTU} AS verify
LABEL org.opencontainers.image.source=https://github.com/ashvardanian/FatWheels \
      org.opencontainers.image.title="FatWheels Verify" \
      org.opencontainers.image.description="GenMC, Spin and Clang 22, to model-check concurrent code" \
      org.opencontainers.image.version=""
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=scripts /install-llvm /usr/local/bin/install-llvm
# Spin preprocesses its models with `gcc`, the runner compiles them with `cc`, and GenMC's clients take the C and C++
# standard headers from `g++`; `git` lists the cited sources.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg git g++ && \
    install-llvm 22 clang-22 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=spin /opt/spin/bin/spin /usr/local/bin/
# `genmc` links `libLLVM` from Clang 22 and includes its runtime headers in every client it compiles.
COPY --from=genmc /opt/genmc/bin/genmc /opt/genmc/bin/
COPY --from=genmc /opt/genmc/include/genmc/runtime/ /opt/genmc/include/genmc/runtime/
ENV GENMC=/opt/genmc/bin/genmc GENMC_CLANG=clang++-22

# Python wheels build in PyPA's manylinux image, whose default GCC 14 is below the C++ floor. GCC 15 comes from the
# same AppStream toolset family, and its linker script links the newer libstdc++ parts statically, so the wheels still
# load on the base glibc and libstdc++, and neither they nor the toolset need its libraries on the loader path.
FROM quay.io/pypa/manylinux_2_28_x86_64@sha256:138aa47510791068def4919c447e639cbcf5b40ccd70950015782bfda3f0503f AS manylinux-amd64
FROM quay.io/pypa/manylinux_2_28_aarch64@sha256:e54f92a88be36c7a085264875afa7d21251f20dd9dccc9e2fbddaa554f45ba82 AS manylinux-arm64
FROM manylinux-${TARGETARCH} AS manylinux
LABEL org.opencontainers.image.source=https://github.com/ashvardanian/FatWheels \
      org.opencontainers.image.title="FatWheels Manylinux" \
      org.opencontainers.image.description="PyPA manylinux_2_28 with GCC 15 to build C++23 wheels" \
      org.opencontainers.image.version=""
ARG NINJA_VERSION=1.13.2
ARG NINJA_SHA256_AARCH64=fd2cacc8050a7f12a16a2e48f9e06fca5c14fc4c2bee2babb67b58be17a607fc
ARG NINJA_SHA256_X86_64=5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6
# AlmaLinux 8 packages Ninja 1.8 from 2017, so Ninja comes from its release.
RUN dnf install -y gcc-toolset-15-gcc-c++ unzip && dnf clean all && rm -rf /var/cache/dnf && \
    arch=$(uname -m) && suffix=$([ "$arch" = aarch64 ] && echo -aarch64 || true) && \
    sha=$([ "$arch" = aarch64 ] && echo "$NINJA_SHA256_AARCH64" || echo "$NINJA_SHA256_X86_64") && \
    curl -fsSLo /tmp/ninja.zip "https://github.com/ninja-build/ninja/releases/download/v${NINJA_VERSION}/ninja-linux${suffix}.zip" && \
    echo "$sha  /tmp/ninja.zip" | sha256sum -c - && unzip -q /tmp/ninja.zip -d /usr/local/bin && rm /tmp/ninja.zip && \
    ninja --version
ENV PATH=/opt/rh/gcc-toolset-15/root/usr/bin:${PATH} LD_LIBRARY_PATH=
# Fails the build unless a C++23 program from GCC 15 links and runs on the base runtime alone.
RUN printf '%s\n' '#include <format>' '#include <utility>' 'enum class ready_t { yes_k = 1 };' \
        'int main() { return std::format("{}", std::to_underlying(ready_t::yes_k)) != "1"; }' | \
        g++ -std=c++23 -O2 -Wall -Werror -x c++ - -o /tmp/floor && /tmp/floor && rm /tmp/floor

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
FROM ${UBUNTU} AS gpu-base
ARG CUDA=13.5
ARG LLVM
LABEL org.opencontainers.image.source=https://github.com/ashvardanian/FatWheels \
      org.opencontainers.image.title="FatWheels GPU" \
      org.opencontainers.image.description="CUDA 13.5, plus ROCm 10.0 on x86-64, and CMake 4.4.5, for NVIDIA and AMD device code" \
      org.opencontainers.image.version=""
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=scripts /install-llvm /usr/local/bin/install-llvm
COPY --from=scripts /dpkg-excludes /etc/dpkg/dpkg.cfg.d/fatwheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git ninja-build make python3 python3-dev python3-pytest python3-venv xz-utils binutils && \
    repository=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604 && \
    platform=$(uname -m | sed 's/aarch64/sbsa/') && \
    curl -fsSLo /tmp/cuda-keyring.deb "${repository}/${platform}/cuda-keyring_1.1-1_all.deb" && \
    dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb && \
    install-llvm 22 clang-22 && install-llvm "${LLVM}" && \
    suffix=$(echo "${CUDA}" | tr . -) && \
    apt-get install -y --no-install-recommends "libomp-${LLVM}-dev" \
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
COPY --from=cmake /opt/cmake /opt/cmake
# NVCC's host compiler hosts every unit, so CMake needs no compiler flags.
ENV PATH=/opt/cmake/bin:/usr/local/cuda-${CUDA}/bin:/usr/lib/llvm-${LLVM}/bin:${PATH} \
    CC=clang-22 CXX=clang++-22 CUDAHOSTCXX=clang++-22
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

FROM gpu-base AS gpu-arm64

# ROCm's Clang compiles HIP, and CMake finds ROCm's packages, only where ROCm ships.
FROM gpu-base AS gpu-amd64
ENV HIPCXX=/opt/rocm/llvm/bin/clang++ CMAKE_PREFIX_PATH=/opt/rocm
# Fails the build unless ROCm's Clang builds a HIP kernel into a shared library.
RUN check=$(mktemp -d) && \
    printf '%s\n' '#include <hip/hip_runtime.h>' '__global__ void twice(float *x) { x[threadIdx.x] *= 2; }' \
        'extern "C" int launch(float *x) { twice<<<1, 32>>>(x); return hipGetLastError(); }' >"$check/check.hip" && \
    "$HIPCXX" -x hip --offload-arch=gfx942 --rocm-path=/opt/rocm -std=c++23 -shared -fPIC "$check/check.hip" \
        -L/opt/rocm/lib -lamdhip64 -o "$check/libhip.so" && \
    rm -rf "$check"

FROM gpu-${TARGETARCH} AS gpu
