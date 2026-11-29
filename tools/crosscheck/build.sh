#!/usr/bin/env bash
# Builds xcheck (tools/crosscheck/xcheck.c) into bench/opt/bin, against FLINT 3.0 or later.
#
# Usage: tools/crosscheck/build.sh
# macOS: brew install flint pkg-config. Ubuntu: apt install libflint-dev pkg-config. pkg-config
# supplies the include and library directories only, since the flint.pc of Ubuntu's FLINT 3.0.1
# does not list -lflint. Environment: CC (default cc), CFLAGS, LDFLAGS, PKG_CONFIG_PATH.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=$ROOT/bench/opt/bin/xcheck
mkdir -p "$(dirname "$OUT")"
INC=$(pkg-config --cflags flint gmp mpfr 2>/dev/null || pkg-config --cflags flint 2>/dev/null || true)
LIB=$(pkg-config --libs-only-L flint gmp mpfr 2>/dev/null || pkg-config --libs-only-L flint 2>/dev/null || true)
# shellcheck disable=SC2086
"${CC:-cc}" -O2 -std=c11 -Wall -Wextra ${CFLAGS:-} $INC -o "$OUT" "$ROOT/tools/crosscheck/xcheck.c" \
  $LIB ${LDFLAGS:-} -lflint -lmpfr -lgmp -lm
"$OUT" --version
