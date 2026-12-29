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

# macOS: an SDK newer than the linker can't be linked against ("unknown architecture ... .tbd").
# Build a small test program; if that fails, try Apple's compiler and the other installed SDKs.
SDKS="/Library/Developer/CommandLineTools/SDKs"
toolchain_works() {
  printf '#include <iostream>\n#include <string>\nint main(){std::cout << std::stof("1.5");}\n' > build/test.cpp
  "$CXX" $FLAGS build/test.cpp -o build/test > build/toolchain.log 2>&1 && [ "$(./build/test)" = "1.5" ]
}
find_toolchain() {
  toolchain_works && return 0
  local sdk
  for CXX in "$CXX" /usr/bin/c++; do
    unset SDKROOT
    toolchain_works && return 0
    for sdk in $(ls -d "$SDKS"/MacOSX*.*.sdk 2>/dev/null | sort -Vr); do
      export SDKROOT="$sdk"
      toolchain_works && return 0
    done
  done
  return 1
}
if [ "$(uname)" = "Darwin" ]; then
  if ! find_toolchain; then
    cat build/toolchain.log >&2
    echo "No working C++ compiler and SDK found. Update Apple's Command Line Tools and try again." >&2
    exit 1
  fi
  echo "Using $CXX with SDK ${SDKROOT:-(default)}"
fi

compile_one() { "$CXX" $FLAGS -c "$1" -o "$OBJ/$(basename "$1" .cpp).o"; }
export -f compile_one
JOBS="$( (sysctl -n hw.ncpu || nproc) 2>/dev/null | head -1)"
echo "Compiling Bullet 2.82 and the simulator with $CXX ..."
find "$BULLET/LinearMath" "$BULLET/BulletCollision" "$BULLET/BulletDynamics" legacy_cpp_sim/main.cpp \
  -name '*.cpp' -print0 | xargs -0 -n 1 -P "${JOBS:-4}" bash -c 'compile_one "$1"' _
"$CXX" "$OBJ"/*.o -o build/app
echo "Built $(pwd)/build/app"
