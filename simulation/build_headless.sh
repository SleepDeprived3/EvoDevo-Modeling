#!/bin/bash
# Builds the headless legacy C++ simulator: simulation/build/app
# Needs only a C++ compiler (macOS: xcode-select --install) and bullet-2.82-r2704/src.
set -euo pipefail
cd "$(dirname "$0")"
BULLET="../bullet-2.82-r2704/src"
OBJ="build/obj"
export CXX="${CXX:-c++}"
# -ffp-contract=off: no fused multiply-adds, so results depend less on the compiler;
# -fwrapv: Bullet's pair hash relies on integer overflow wrapping around
export FLAGS="-O2 -w -std=gnu++11 -ffp-contract=off -fwrapv -DHEADLESS -I$BULLET"
export OBJ
mkdir -p "$OBJ"
compile_one() { "$CXX" $FLAGS -c "$1" -o "$OBJ/$(basename "$1" .cpp).o"; }
export -f compile_one
JOBS="$( (sysctl -n hw.ncpu || nproc) 2>/dev/null | head -1)"
echo "Compiling Bullet 2.82 and the simulator with $CXX ..."
find "$BULLET/LinearMath" "$BULLET/BulletCollision" "$BULLET/BulletDynamics" legacy_cpp_sim/main.cpp \
  -name '*.cpp' -print0 | xargs -0 -n 1 -P "${JOBS:-4}" bash -c 'compile_one "$1"' _
"$CXX" "$OBJ"/*.o -o build/app
echo "Built $(pwd)/build/app"
