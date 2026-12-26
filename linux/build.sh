#!/bin/sh
# Build the streaming worker and the second-pass network on x86-64 Linux.
# Needs GCC 13 or later, the OpenSSL headers and a processor with AVX512-VNNI.
set -eu
cd "$(dirname "$0")"
grep -q avx512_vnni /proc/cpuinfo || { echo "This processor has no AVX512-VNNI." >&2; exit 1; }
arch="-march=${ASR_ARCH:-native} -mprefer-vector-width=512"
build=$(mktemp -d ./build.XXXXXXXX)
trap 'rm -rf "$build"' EXIT
engine="-std=c++20 -O3 $arch -fopenmp -fno-math-errno -Wall -Wextra -Icompat -I../solution/src
    -include compat/prelude.h -DASR_EXTERNAL_DATA -DASR_DESKTOP_DATA ${CXXFLAGS:-}"
compile() { g++ $engine "$@" & jobs="$jobs $!"; }
jobs=
for name in math model features encoder decoder packed; do
    compile -ffp-contract=fast -c "../solution/src/$name.cpp" -o "$build/$name.o"
done
compile -ffp-contract=fast -c kernels.cpp -o "$build/kernels.o"
compile -ffast-math -c accel.cpp -o "$build/accel.o"
compile -c stream_worker.cpp -o "$build/stream_worker.o"
g++ -std=c++20 -O3 $arch -ffast-math -fopenmp -shared -fPIC -Wall -Wextra network.cpp -o "$build/libnet.so" & jobs="$jobs $!"
for job in $jobs; do wait "$job"; done
g++ -fopenmp "$build"/*.o -lcrypto -o "$build/stream-worker"
if [ -n "${KEEP_OBJECTS:-}" ]; then mkdir -p "$KEEP_OBJECTS" && cp "$build"/*.o "$KEEP_OBJECTS"; fi
mv -f "$build/stream-worker" "$build/libnet.so" .
