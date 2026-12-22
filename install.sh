#!/bin/sh
# Install OMERO Annotate on Linux or macOS, for this user, without Python or
# administrator rights:
#
#     sh install.sh                                  asks which models to install
#     sh install.sh --target /shared/omero-annotate --models microsam,cellpose4
#     sh install.sh --target /shared/omero-annotate --shortcut
#                                                    only a menu entry, for a colleague
#     sh install.sh --help                           everything else (installer/install.py)
#
# Without a terminal nothing is asked. It fetches uv, which fetches Python and the
# locked packages; everything goes into one folder. In a copy of the repository it
# installs that version, on its own it downloads the release it belongs to.
set -eu

RELEASE=""  # set in the copy attached to a release, with the SHA-256 of its bundle
RELEASE_SUM=""
REPOSITORY=https://github.com/Leiden-Cell-Observatory/omero_annotate_ai
UV_VERSION=0.11.32
PYTHON=3.12.13

fail() { echo "$*" >&2; exit 1; }

case "$(uname -s) $(uname -m)" in
    "Linux x86_64")
        platform=x86_64-unknown-linux-gnu
        sum=aab924fd522efd06f1c5f3b93a243864fc453132c94b2dc49f1371b528a4b967 ;;
    "Linux aarch64")
        platform=aarch64-unknown-linux-gnu
        sum=4d4fa08d95b06642e5800df6a22bd71455f23f988269e18da2847971d8c0bf31 ;;
    "Darwin arm64")
        platform=aarch64-apple-darwin
        sum=ed336d0ba49db8ef89b2b41fffa372ce63bd032f22a56f001c265891aec32829 ;;
    "Darwin x86_64")
        fail "OMERO Annotate needs a Mac with an Apple processor (M1 or later): PyTorch and TensorFlow are no longer made for Intel Macs." ;;
    *) fail "OMERO Annotate is not made for $(uname -s) on $(uname -m)." ;;
esac

if [ "$(uname -s)" = Darwin ]; then
    target="$HOME/Library/Application Support/OMERO Annotate"
else
    target="${XDG_DATA_HOME:-$HOME/.local/share}/omero-annotate"
fi
only_setup=no
previous=""
for argument in "$@"; do
    case "$argument" in
        --target=*) target="${argument#--target=}" ;;
        --shortcut | --status | --uninstall | --remove | --remove=*) only_setup=yes ;;
        -h | --help) sed -n '2,/^set -eu/{/^#/s/^# \{0,1\}//p;}' "$0" 2>/dev/null; exit 0 ;;
    esac
    [ "$previous" != --target ] || target="$argument"
    previous="$argument"
done
case "$target" in /*) ;; *) target="$PWD/$target" ;; esac

find_python() {  # the one of the installed folder
    for python in "$target"/python/cpython-"$PYTHON"-*/bin/python3.12; do
        [ -x "$python" ] || fail "OMERO Annotate is not installed in $target."
        echo "$python"
        return
    done
}

run() {
    python="$(find_python)"
    "$python" "$target/setup/install.py" "$@" --target "$target"
}

if [ "$only_setup" = yes ]; then
    run "$@"
    exit
fi

download() {  # URL FILE
    if command -v curl >/dev/null; then
        curl -fsSL --retry 3 -o "$2" "$1"
    elif command -v wget >/dev/null; then
        wget -q -O "$2" "$1"
    else
        fail "This needs curl or wget. Install one of them and start again."
    fi || fail "Could not download $1. Check the network (behind a proxy, set HTTPS_PROXY) and start again."
}

check_sum() {  # FILE SUM
    if command -v sha256sum >/dev/null; then
        found="$(sha256sum "$1")"
    else
        found="$(shasum -a 256 "$1")"
    fi
    [ "${found%% *}" = "$2" ] || fail "The download of $(basename "$1") is damaged. Start again."
}

if [ ! -f "$target/setup/uv.lock" ]; then  # uninstalling removes these folders
    for name in app envs weights cache python setup; do
        [ ! -e "$target/$name" ] ||
            fail "$target already has a folder $name of something else. Choose another folder with --target."
    done
fi
mkdir -p "$target" 2>/dev/null && [ -w "$target" ] ||
    fail "You cannot write in $target. Choose another folder with --target."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT TERM

here=""
case "$0" in  # piped into a shell there is no folder of this file, only a current one
    install.sh | */install.sh) here="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)" ;;
esac
if [ -z "$here" ] || [ ! -f "$here/installer/install.py" ]; then
    [ -n "$RELEASE" ] || fail "Start install.sh in a copy of $REPOSITORY, or use the one attached to a release."
    echo "Downloading OMERO Annotate $RELEASE"
    download "$REPOSITORY/releases/download/$RELEASE/omero-annotate-installer.tar.gz" "$work/installer.tar.gz"
    check_sum "$work/installer.tar.gz" "$RELEASE_SUM"
    mkdir "$work/release"
    tar -xzf "$work/installer.tar.gz" -C "$work/release"
    here="$work/release"
fi

setup="$target/setup"
mkdir -p "$setup"
cp "$here/install.sh" "$here"/installer/install.py "$here"/installer/check.py \
    "$here"/installer/pyproject.toml "$here"/installer/uv.lock "$setup/"
if [ ! -x "$setup/uv" ] || [ "$("$setup/uv" --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
    download "https://releases.astral.sh/github/uv/releases/download/$UV_VERSION/uv-$platform.tar.gz" "$work/uv.tar.gz"
    check_sum "$work/uv.tar.gz" "$sum"
    tar -xzf "$work/uv.tar.gz" -C "$work"
    mv "$work/uv-$platform/uv" "$setup/uv"
fi
"$setup/uv" python install --quiet --no-bin --install-dir "$target/python" \
    --cache-dir "$target/cache" "$PYTHON" ||
    fail "Python could not be downloaded. Check the network (behind a proxy, set HTTPS_PROXY) and start again."
rm -f "$setup"/omero_annotate_ai-*.whl
if ls "$here"/omero_annotate_ai-*.whl >/dev/null 2>&1; then
    cp "$here"/omero_annotate_ai-*.whl "$setup/"
else
    "$setup/uv" build --quiet --wheel --python "$(find_python)" \
        --cache-dir "$target/cache" --out-dir "$work/wheel" "$here"
    cp "$work"/wheel/*.whl "$setup/"
fi

code=0
run "$@" || code=$?
if [ "$code" = 3 ] && [ ! -d "$target/app" ]; then
    run --uninstall </dev/null >/dev/null  # this computer cannot run it: leave nothing behind
fi
exit "$code"
