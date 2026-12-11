#!/bin/sh
#
# install.sh - fetch the cwick source into your current directory, build it,
#              and install the binary.
#
# Bootstrap (once this file is on the main branch):
#
#   curl -fsSL https://raw.githubusercontent.com/landpai/cwick/main/install.sh | sh
#
# What it does
#   1. sanity-check the host (macOS, Apple Silicon, clang, git)
#   2. clone the source from GitHub into ./cwick (your current directory)
#   3. build with make
#   4. install ./cwick into PREFIX (default ~/.local/bin, no root password needed)
#   5. self-check the installed binary with `cwick help`
#
# The checkout is kept, so download_model.sh / start.sh and the docs stay
# available next to the source tree.
#
# Why ~/.local/bin: it lives under your home directory, so no sudo and no SIP
# trouble. Add it to PATH once if your shell does not already have it:
#   export PATH="$HOME/.local/bin:$PATH"     # in ~/.zshrc
#
# Environment overrides
#   CWICK_REPO_URL   git URL to clone from            (default: upstream GitHub)
#   CWICK_REF        git ref to check out              (default: main)
#   PREFIX           install directory                (default: ~/.local/bin)
#   CWICK_SRC_DIR    checkout destination              (default: $PWD/cwick)
#
# Model weights are not bundled. Fetch a checkpoint with download_model.sh
# afterwards; see README for the supported checkpoints and disk requirements.
#
set -eu

PROG=${0##*/}
log()  { printf '%s: %s\n' "$PROG" "$*"; }
die()  { printf '%s: ERROR: %s\n' "$PROG" "$*" >&2; exit 1; }

REPO_URL=${CWICK_REPO_URL:-https://github.com/landpai/cwick.git}
REF=${CWICK_REF:-main}
PREFIX=${PREFIX:-$HOME/.local/bin}
SRC_DIR=${CWICK_SRC_DIR:-$PWD/cwick}

# --- 1. host checks ---------------------------------------------------------
[ "$(uname -s)" = "Darwin" ] || die "cwick builds on macOS only (found $(uname -s))."
case "$(uname -m)" in
    arm64) ;;
    *) die "cwick needs Apple Silicon (arm64); found $(uname -m)." ;;
esac
command -v clang >/dev/null 2>&1 || die "clang not found; run: xcode-select --install"
command -v git   >/dev/null 2>&1 || die "git not found."

# --- 2. source (into the current directory) ---------------------------------
mkdir -p "$SRC_DIR" || die "cannot create source directory $SRC_DIR"
[ -w "$SRC_DIR" ] || die "$SRC_DIR is not writable; re-run with CWICK_SRC_DIR=<a directory you own>"

if [ -d "$SRC_DIR/.git" ]; then
    log "reusing existing checkout at $SRC_DIR"
else
    if [ -d "$SRC_DIR" ] && [ -n "$(ls -A "$SRC_DIR")" ]; then
        die "$SRC_DIR exists, is not empty and is not a git checkout; choose another CWICK_SRC_DIR"
    fi
    log "fetching source from $REPO_URL (ref: $REF) into $SRC_DIR"
    GIT_HTTP_LOW_SPEED_LIMIT=1024 GIT_HTTP_LOW_SPEED_TIME=20 \
        git clone --depth 1 --branch "$REF" "$REPO_URL" "$SRC_DIR" >&2
fi

# --- 3. build ---------------------------------------------------------------
cd "$SRC_DIR"
log "building cwick ..."
make -j4 >&2
[ -x ./cwick ] || die "make finished but ./cwick is missing"

# --- 4. install (no root password needed) -----------------------------------
mkdir -p "$PREFIX" || die "cannot create install directory $PREFIX"
[ -w "$PREFIX" ] || die "$PREFIX is not writable; re-run with PREFIX=<a directory you own>"
install -m 755 ./cwick "$PREFIX/cwick"

# --- 5. verify --------------------------------------------------------------
"$PREFIX/cwick" help >/dev/null 2>&1 || die "self-check failed for $PREFIX/cwick"
log "installed $PREFIX/cwick"

case ":$PATH:" in
    *":$PREFIX:"*) ;;
    *) log "NOTE: $PREFIX is not on PATH. Add once: export PATH=\"$PREFIX:\$PATH\" (in ~/.zshrc)" ;;
esac

cat <<EOF

cwick is installed. Source is kept at $SRC_DIR (download_model.sh / start.sh / docs are there).
Model weights are not bundled:
  * fetch a checkpoint with $SRC_DIR/download_model.sh (see README for sizes and names)
  * start the server with $SRC_DIR/start.sh
EOF
