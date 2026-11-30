# FatWheels

FatWheels validates the design of hardware-tuned builds, multiversioned and monoversioned alike: one package or binary carrying many SIMD generations side by side, and GPU kernels for several generations and both NVIDIA and AMD in one build.
It is small enough to read in an afternoon, so the build design is what you read:

- __SIMD generations that combine.__
  Each capability builds on the ones below it, reusing their building blocks without duplicating their kernels: Haswell `vfmadd231ps` on 8 lanes, Skylake on 16 over Haswell's edges, Sapphire Rapids AMX `tdpbf16ps` tiles over Skylake's bf16 rounding, and on Arm SVE `fmla` under SME `fmopa` outer products.
- __GPU kernels that come together.__
  One build holds a shared-memory tile for every GPU, Ampere `mma.sync` in bf16, Ada `mma.sync` in e4m3, and AMD's CDNA3 `v_mfma_f32_16x16x16_bf16`, and the driver's loader says which of them a device runs.
- __Both build kinds.__
  A multiversioned build carries every capability the toolchain compiles and picks the best at runtime, for distributing to a diverse fleet.
  A monoversioned one keeps what its `-march` floor implies, for identical machines, with shorter builds and smaller binaries that run only there.
- __Validated without the hardware.__
  `test/conventions.py` turns every rule below into a test, and the [images](#images) carry every tool it needs: Intel SDE for AVX-512 and AMX, QEMU for SVE and SME, CUDA and ROCm for both GPU vendors.

There is one operation, `matmul`, written once per capability with its hardware's own matrix instruction.
[`example/`](https://github.com/ashvardanian/FatWheels/blob/main/example/README.md) shows how a higher-level project reuses its probe verdicts, kernels and GPU building blocks, and nothing else.

## Scope

FatWheels images carry toolchains only: whatever turns source into running code on some target.
Everything else a project links, loads or reads installs in that project's CI or vendors in its build, never in an image.

| Term                          | Means                                                                                                                                                                                            | Never                                                                                                            |
| :---------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| Toolchain                     | Compilers, standard libraries, linkers, assemblers, cross compilers and their sysroots, emulators (QEMU, SDE), GPU SDKs (CUDA, ROCm), build drivers (CMake, Ninja), model checkers (GenMC, Spin) | A project's own library dependency                                                                               |
| Image                         | A FatWheels container (`cpu`, `gpu`, `verify`, `manylinux`), carrying toolchains only, naming its default compilers, and referenced by digest                                                    | Project dependencies, datasets or secrets                                                                        |
| Project dependency            | Anything a project's code links, loads or reads beyond its toolchain: codecs, RDMA and `io_uring` libraries, jemalloc, language packages, test data                                              | Installed into an image                                                                                          |
| Floor                         | The oldest toolchain a project still supports: GCC 15, Clang 21 with either standard library, NVCC 13.5, MSVC 19.52                                                                              |                                                                                                                  |
| Row                           | One CI job instance: one compiler, standard library, target and build type                                                                                                                       |                                                                                                                  |
| Native, cross or emulated row | Runs on its target, compiles for another target, or compiles for another target and runs under QEMU or SDE                                                                                       |                                                                                                                  |
| Compiler choice               | Made once per row: the image default, or `CC` and `CXX`                                                                                                                                          | Repeated as `-D CMAKE_*_COMPILER`, or installed with `apt`                                                       |
| Workaround                    | Any CI line that patches around a missing image piece: installing a toolchain with `apt`, or editing `PATH`, `GITHUB_PATH` or `LD_LIBRARY_PATH` to reach one                                     | Committed, even for a while: the missing toolchain piece is proposed here instead, for the maintainer's approval |

| Item                                                                                                          | FatWheels image                                                     | Project CI                                      |
| :------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------ | :---------------------------------------------- |
| Compilers, standard libraries, linkers, cross toolchains, sysroots, emulators, CUDA and ROCm, CMake and Ninja | Yes, pinned by `ARG`                                                | Never installed; chosen once per row            |
| Codecs, RDMA, `io_uring`, jemalloc and any other project library                                              | Never                                                               | Installed or vendored by that project           |
| Python, Rust, JavaScript and other language packages                                                          | Never                                                               | The project's lockfile, or `uv`, `cargo`, `npm` |
| Which image and digest a row uses                                                                             |                                                                     | Pinned by digest, bumped in one commit per repo |
| Toolchain floors                                                                                              | Every Linux floor compiler is present; MSVC runs on Windows runners | Floor rows name theirs through `CC` and `CXX`   |
| Pushing `main`                                                                                                | Rebuilds every image when `Dockerfile` or `images.yml` changes      | Only with the maintainer's approval             |

## Two Flags

Every capability carries two flags, and every capability header reads them in the same order: the architecture, the capability's `ARCH` flag around its building blocks, then its `TARGET` around its kernels.

- `FATWHEELS_ARCH_<ARCH>_<CAPABILITY>_` says the capability's code compiles in this unit.
  `c/fatwheels/types.h` detects it from the unit's flags, or from compiling as a GPU vendor.
  The library's own build raises it with its probe's verdict, since only compiling tells that a `target` attribute builds what the flags do not enable.
  It never reads a target, and a capability's flag also holds wherever a capability built on it holds, so Skylake's unit sees Haswell's building blocks.
- `FATWHEELS_TARGET_<CAPABILITY>` says this unit has the capability's kernels.
  A CPU target defaults to its capability's own detection, a GPU floor to its vendor, and a GPU generation to 0, since a unit cannot see which codes it compiles for.
  It is public: `0` drops kernels, and `1` shows the declarations of kernels a linked library holds, even to a unit whose flags enable nothing.

A capability's unit, like `src/capabilities/sapphireamx.c`, sets the targets of the capabilities it builds on to 0, so each kernel is defined once.
GPU building blocks are `static __device__ __forceinline__`, so every generation's blocks compile under every code, and a unit that writes the floor target to 0 gets the blocks it calls and no library kernel at all.

## Device Placement

`fw_devices` lists every GPU of the build's vendors, NVIDIA's then AMD's, with the generations each one loads, asking each loader once.
`fw_placement_resolve` places positions in that table on one vendor and the best generation every listed device loads, and a launch runs on `table[positions[i]].vendor_ordinal`.
It refuses a list that spans vendors or shares no generation, so every device of a job runs the same kernels.
`test/placement.py` checks it on emulated machines, like two Blackwell RTX cards beside two H100s and two MI300Xs, through fake tables that load a generation wherever its compiled codes run.

## Building

The library builds with CMake, and the Python package with scikit-build-core over it:

```sh
cmake --preset clang-floor && cmake --build --preset clang-floor
pip install .         # FATWHEELS_CUDA_ARCH="80;89;120" adds `fatwheels.cuda`
pytest test/matmul.py # every capability this machine runs, against serial
```

- `FATWHEELS_MARCH` sets the floor every unit compiles at, like `x86-64-v3`.
- `FATWHEELS_MULTIVERSIONED=OFF` builds monoversioned, keeping only what the floor implies.
- `FATWHEELS_TARGET_<CAPABILITY>=0` drops a capability, and `=1` vouches for one in a monoversioned build.
- `FATWHEELS_CUDA_ARCH` and `FATWHEELS_ROCM_ARCH` list the GPU codes.
  Each generation's unit compiles only for the codes that run it.

```python
import numpy as np
import fatwheels

a, b = np.ones((64, 32), np.float32), np.ones((32, 48), np.float32)
fatwheels.capabilities()          # ['skylake', 'haswell', 'serial'] on an AVX-512 machine
fatwheels.matmul(a, b)            # the best capability
fatwheels.matmul(a, b, capability="serial")
if fatwheels.cuda:
    fatwheels.cuda.capabilities() # ['ada', 'ampere', 'cuda'], as the driver loads them
```

## Images

Four images, built from the `Dockerfile` here, carry every tool the checks need and serve other projects' CI as they are:

| Tag         | Platforms    | Contents                                                                                                                                                 |
| :---------- | :----------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cpu`       | amd64, arm64 | Ubuntu 26.04, Clang 23, Clang 21 with libc++ 21, GCC 16.2 and 15, CMake 4.4.5, Ninja, static QEMU, GCC 15 and GCC 16 snapshot cross compilers, Intel SDE |
| `verify`    | amd64, arm64 | Ubuntu 26.04, GenMC v0.20, Spin 6.5.3, Clang 22 for GenMC and its clients                                                                                |
| `gpu`       | amd64, arm64 | CUDA 13.5, Clang 23, Clang 22 to host NVCC, CMake 4.4.5, and on amd64 ROCm 10.0                                                                          |
| `manylinux` | amd64, arm64 | PyPA manylinux_2_28 with GCC 15 from gcc-toolset-15                                                                                                      |

Each image has one command:

```sh
docker run --rm -v "$PWD:/work" -w /work ghcr.io/ashvardanian/fatwheels:cpu python3 -m pytest test/conventions.py -m cpu
docker run --rm -v "$PWD:/work" -w /work ghcr.io/ashvardanian/fatwheels:gpu python3 -m pytest test/conventions.py -m "cuda or rocm"
python3 -m pytest test/conventions.py --run-devices # on the host, where the GPU drivers are
```

The `cpu` checks build x86 natively, run Skylake and Sapphire Rapids under SDE, and run AArch64 under QEMU with SVE and SME on and off.
Intel's licence allows redistributing SDE unmodified, and its notices ship in `/opt/sde/Licenses`.
AMD publishes ROCm for x86-64 alone, so the Arm `gpu` image carries CUDA only.
NVCC's front end rejects libstdc++ 15's `<atomic>` under a Clang 23 host, so `gpu` sets `CUDAHOSTCXX=clang++-22`, and GenMC v0.20 in `verify` does not compile against LLVM 23.
Each image names its compilers, so a CMake build inside needs no compiler flags: `cpu` sets `CC=clang` and `CXX=clang++` with Clang 23's tools first on `PATH`, `gpu` sets Clang 22 for C, C++ and NVCC's host and, on amd64, ROCm's Clang for HIP, and `manylinux` puts GCC 15 first.
A job wanting another compiler sets `CC` and `CXX`.
`cpu` also carries an RV32 glibc sysroot in `/opt/riscv32`, which no distribution packages: Clang builds against it with `--target=riscv32-unknown-linux-gnu --sysroot=/opt/riscv32/sysroot --gcc-toolchain=/opt/riscv32 -fuse-ld=lld`, and `qemu-riscv32 -L /opt/riscv32/sysroot` runs the result.
Every pin is an `ARG`: `UBUNTU`, `ROCM` and `LLVM` at the top of the file, and `QEMU_VERSION`, `SDE_VERSION`, `RISCV32_RELEASE`, `GCC_VERSION`, `CMAKE_VERSION`, `GENMC_COMMIT`, `SPIN_COMMIT`, `CUDA` and `LLVM_FLOOR` in their stages, except the manylinux bases, pinned by digest in their `FROM` lines.

## Publishing

The `Images` workflow builds every image natively on x86-64 and Arm runners whenever `main` changes the `Dockerfile`, and on demand.
It pushes `<target>-<commit>-<arch>`, then joins both architectures into `<target>-<commit>` and `<target>`, and lists each digest in the run's summary for workflows to pin.
A registry cache per target and architecture and timestamps pinned to the commit keep unchanged stages byte-identical, so a bumped pin uploads only the layers it changes.
