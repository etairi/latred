#!/usr/bin/env bash
# Builds the tools that latred is compared against, at pinned versions:
#   fplll 5.5.0 (the fplll and latticegen commands), flatter and BLASter.
# Everything goes under bench/ (gitignored): sources in bench/src, installs in bench/opt, and
# bench/opt/VERSIONS.txt records what was built. Rerunning skips the parts already built.
#
# Usage: tools/setup/competitors.sh
# Environment: JOBS (parallel build jobs, default 4), PYTHON (interpreter for BLASter's
# virtual environment, default python3).
#
# Linux needs a C++ compiler, autotools, CMake, GMP, MPFR, Eigen 3, LAPACK and the Python headers
# and venv module. On Ubuntu: build-essential autoconf automake libtool pkg-config libgmp-dev
# libmpfr-dev libeigen3-dev libopenblas-dev liblapack-dev python3-venv python3-dev cmake.
# macOS uses Homebrew's fplll, gmp, mpfr, eigen, libomp and cmake, which must already be installed.
set -euo pipefail

FPLLL_VERSION=5.5.0
FLATTER_COMMIT=d2b8026f29b4a69e987b15d4b240f8a5053275d3
BLASTER_COMMIT=a3ce954887025be4f74020c05862f069dbf2cf29
EIGEN_VERSION=5.0.0
# flatter asks CMake for Eigen 3.3-compatible headers, which Eigen 5 does not claim to be. On
# Linux the distribution's Eigen 3.4 is used. On macOS, whose Homebrew has Eigen 5, this one.
FLATTER_EIGEN_VERSION=3.4.0

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC=$ROOT/bench/src
OPT=$ROOT/bench/opt
JOBS=${JOBS:-4}
PYTHON=${PYTHON:-python3}
OS=$(uname -s)
mkdir -p "$SRC" "$OPT/bin"
log() { printf '== %s\n' "$*"; }

# fplll and latticegen. On macOS, Homebrew's build of the same version is used.
if [ "$OS" = Darwin ]; then
  fplll --version 2>&1 | head -1 | grep -q "fplll $FPLLL_VERSION" ||
    { echo "Homebrew fplll $FPLLL_VERSION is required (brew install fplll)"; exit 1; }
  FPLLL_PREFIX=$(brew --prefix)
  ln -sf "$(command -v fplll)" "$OPT/bin/fplll"
  ln -sf "$(command -v latticegen)" "$OPT/bin/latticegen"
  log "fplll $FPLLL_VERSION from Homebrew"
else
  FPLLL_PREFIX=$OPT
  if [ ! -x "$OPT/bin/fplll" ]; then
    log "building fplll $FPLLL_VERSION"
    rm -rf "$SRC/fplll"
    git clone -q --depth 1 --branch "$FPLLL_VERSION" https://github.com/fplll/fplll.git "$SRC/fplll"
    (cd "$SRC/fplll" && ./autogen.sh >/dev/null && ./configure -q --prefix="$OPT" &&
      make -s -j"$JOBS" && make -s install) > "$OPT/fplll-build.log" 2>&1
  fi
  log "fplll: $("$OPT/bin/fplll" --version 2>&1 | head -1)"
fi

# flatter, against that fplll.
if [ ! -x "$OPT/bin/flatter" ]; then
  log "building flatter $FLATTER_COMMIT"
  rm -rf "$SRC/flatter"
  git clone -q https://github.com/keeganryan/flatter.git "$SRC/flatter"
  git -C "$SRC/flatter" checkout -q "$FLATTER_COMMIT"
  cmake_args=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$OPT"
    -DCMAKE_PREFIX_PATH="$FPLLL_PREFIX" -DCMAKE_INSTALL_RPATH="$OPT/lib"
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON)
  if [ "$OS" = Darwin ]; then
    E=$SRC/eigen-$FLATTER_EIGEN_VERSION
    if [ ! -d "$OPT/eigen-$FLATTER_EIGEN_VERSION" ]; then
      log "installing Eigen $FLATTER_EIGEN_VERSION for flatter"
      curl -sSL "https://gitlab.com/libeigen/eigen/-/archive/$FLATTER_EIGEN_VERSION/eigen-$FLATTER_EIGEN_VERSION.tar.gz" |
        tar -xz -C "$SRC"
      cmake -S "$E" -B "$E/build" -DCMAKE_INSTALL_PREFIX="$OPT/eigen-$FLATTER_EIGEN_VERSION" \
        -DBUILD_TESTING=OFF > "$OPT/eigen-install.log" 2>&1
      cmake --install "$E/build" >> "$OPT/eigen-install.log" 2>&1
    fi
    cmake_args+=(-DOpenMP_ROOT="$(brew --prefix libomp)"
      -DEigen3_DIR="$OPT/eigen-$FLATTER_EIGEN_VERSION/share/eigen3/cmake")
  fi
  build_flatter() {
    rm -rf "$SRC/flatter/build"
    cmake -S "$SRC/flatter" -B "$SRC/flatter/build" "${cmake_args[@]}" &&
      cmake --build "$SRC/flatter/build" -j "$JOBS" && cmake --install "$SRC/flatter/build"
  }
  if ! build_flatter > "$OPT/flatter-build.log" 2>&1; then
    # flatter compiles with -Werror, so a newer compiler can stop it on a warning. Retry without
    # it only then, and record it.
    grep -q -- '-Werror' "$OPT/flatter-build.log" ||
      { echo "flatter failed, see $OPT/flatter-build.log"; exit 1; }
    log "flatter stopped on a warning under -Werror, retrying without it (recorded in VERSIONS.txt)"
    sed -i.orig 's/-Wall -Werror/-Wall/' "$SRC/flatter/src/CMakeLists.txt"
    build_flatter >> "$OPT/flatter-build.log" 2>&1
  fi
fi
log "flatter built at $FLATTER_COMMIT"

# BLASter in its own virtual environment, with Eigen 5.0.0 as its README pins.
B=$SRC/BLASter
if [ ! -d "$B" ]; then
  git clone -q https://github.com/ludopulles/BLASter.git "$B"
  git -C "$B" checkout -q "$BLASTER_COMMIT"
fi
if [ ! -d "$B/eigen3" ]; then
  log "downloading Eigen $EIGEN_VERSION"
  curl -sSL -o "$B/eigen.tar.gz" \
    "https://gitlab.com/libeigen/eigen/-/archive/$EIGEN_VERSION/eigen-$EIGEN_VERSION.tar.gz"
  tar -xzf "$B/eigen.tar.gz" -C "$B" && rm "$B/eigen.tar.gz"
  ln -s "eigen-$EIGEN_VERSION" "$B/eigen3"
fi
if [ "$OS" = Darwin ] && ! grep -q "latred: macOS OpenMP" "$B/setup.py"; then
  # Apple clang rejects -fopenmp, so the build flags (not the algorithms) are patched to use
  # Homebrew's libomp.
  "$PYTHON" - "$B/setup.py" <<'EOF'
import sys
path = sys.argv[1]
src = open(path).read()
patch = '''# latred: macOS OpenMP. Apple clang needs -Xpreprocessor -fopenmp and Homebrew's libomp.
if platform == "darwin":
    import subprocess
    _omp = subprocess.run(["brew", "--prefix", "libomp"], capture_output=True, text=True).stdout.strip()
    compile_args = [a for a in compile_args if a != openmp_arg] + ["-Xpreprocessor", "-fopenmp", f"-I{_omp}/include"]
    link_args = [a for a in link_args if a != openmp_arg] + [f"-L{_omp}/lib", "-lomp"]

'''
marker = "extensions = [Extension("
assert marker in src
open(path, "w").write(src.replace(marker, patch + marker, 1))
EOF
fi
if ! ls "$B"/src/blaster/_core*.so >/dev/null 2>&1; then
  log "building BLASter $BLASTER_COMMIT"
  "$PYTHON" -m venv "$B/venv"
  "$B/venv/bin/pip" install -q --upgrade pip
  "$B/venv/bin/pip" install -q cython numpy cysignals setuptools matplotlib
  (cd "$B" && venv/bin/python setup.py -q build_ext) > "$OPT/blaster-build.log" 2>&1
fi
"$B/venv/bin/python" "$B/src/app.py" -h > /dev/null
log "BLASter built at $BLASTER_COMMIT"

# Record what was built.
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -srm)"
  echo "fplll: $("$OPT/bin/fplll" --version 2>&1 | head -1)"
  echo "flatter: $FLATTER_COMMIT$(test -f "$SRC/flatter/src/CMakeLists.txt.orig" && echo ' (built without -Werror)')"
  echo "BLASter: $BLASTER_COMMIT$(grep -q 'latred: macOS OpenMP' "$B/setup.py" && echo ' (setup.py OpenMP flags patched for macOS)')"
  echo "Eigen for BLASter: $EIGEN_VERSION"
  if [ "$OS" = Darwin ]; then echo "Eigen for flatter: $FLATTER_EIGEN_VERSION"; else echo "Eigen for flatter: system $(pkg-config --modversion eigen3 2>/dev/null)"; fi
  echo "BLASter python: $("$B/venv/bin/python" --version 2>&1)"
  echo "BLASter packages: $("$B/venv/bin/pip" freeze | tr '\n' ' ')"
  echo "NumPy BLAS: $("$B/venv/bin/python" -c 'import numpy; c = numpy.show_config(mode="dicts"); print(c["Build Dependencies"]["blas"]["name"], c["Build Dependencies"]["blas"].get("version", ""))' 2>/dev/null)"
  echo "C++ compiler: $(c++ --version 2>&1 | head -1)"
} > "$OPT/VERSIONS.txt"
log "done, see $OPT/VERSIONS.txt"
