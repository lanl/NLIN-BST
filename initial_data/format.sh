#!/bin/sh
set -eu

case "${1:-}" in
  format) set -- -i ;;
  check-format) set -- --dry-run --Werror ;;
  *) echo "Usage: sh format.sh format|check-format" >&2; exit 2 ;;
esac

here=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
root=${BSID_SOURCE_DIR:-"$here"}
# The previous layout kept format.sh in bsid/ beside the driver directory.
if [ -z "${BSID_SOURCE_DIR:-}" ] && [ "${here##*/}" = bsid ] &&
   [ -f "$here/../bs_id.cpp" ] && [ ! -f "$here/bs_id.cpp" ]; then
  root="$here/.."
fi
formatter=${CLANG_FORMAT:-clang-format}
if ! command -v "$formatter" >/dev/null 2>&1; then
  echo "Cannot find $formatter. Set CLANG_FORMAT to the executable path." >&2
  exit 1
fi

sources() {
  find "$root" \
    -type d \( -name .git -o -name bld -o -name 'bld-*' -o -name build \
      -o -name 'build-*' -o -name 'cmake-build-*' -o -name CMakeFiles \
      -o -name _deps -o -name third_party -o -name vendor \) -prune -o \
    -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cc' \
      -o -name '*.hh' -o -name '*.cxx' -o -name '*.hxx' -o -name '*.h' \) "$@"
}

if [ -z "$(sources -print -quit)" ]; then
  echo "No C++ sources under $root. Set BSID_SOURCE_DIR to the source directory." >&2
  exit 1
fi
# Pass real paths as individual arguments, including paths containing spaces.
sources -exec "$formatter" --style=file "$@" {} +

