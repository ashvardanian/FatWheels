#!/bin/sh
# Fails unless every given ELF needs only libraries, and versions of them, that the portable sysroot of its own
# architecture defines, so no version constant is written down here.
set -eu
status=0
for file in "$@"; do
    header=$(readelf -h "$file")
    field() { printf '%s\n' "$header" | sed -n "s/^ *$1: *//p"; }
    case "$(field Class) $(field Data) $(field Machine)" in
        "ELF64 "*"little endian Advanced Micro Devices X86-64") arch=x86_64 ;;
        "ELF64 "*"little endian AArch64") arch=aarch64 ;;
        "ELF64 "*"little endian PowerPC64") arch=ppc64le ;;
        "ELF64 "*"big endian IBM S/390") arch=s390x ;;
        "ELF64 "*"little endian RISC-V") arch=riscv64 ;;
        *) echo "$file: no portable sysroot for $(field Class) $(field Machine)"; status=1; continue ;;
    esac
    root=/opt/portable/$arch
    for needed in $(readelf -d "$file" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
        library=
        for dir in lib64 "lib/$arch-linux-gnu" lib; do
            if [ -e "$root/$dir/$needed" ]; then library=$root/$dir/$needed && break; fi
        done
        if [ -z "$library" ]; then
            echo "$file: needs $needed, which the $arch floor lacks"
            status=1
            continue
        fi
        defined=$(readelf -V --wide "$library" |
            awk '/^Version/ { d = /definition/ } d { for (i = 1; i < NF; i++) if ($i == "Name:") print $(i + 1) }')
        for version in $(readelf -V --wide "$file" | awk -v lib="$needed" '
            /^Version/ { r = /needs/; f = 0 }
            r { for (i = 1; i < NF; i++) { if ($i == "File:") f = $(i + 1) == lib; if (f && $i == "Name:") print $(i + 1) } }'); do
            if ! printf '%s\n' "$defined" | grep -qxF "$version"; then
                echo "$file: needs $needed@$version, newer than the $arch floor"
                status=1
            fi
        done
    done
done
exit $status
