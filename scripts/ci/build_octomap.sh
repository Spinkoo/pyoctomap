#!/usr/bin/env bash
# Build OctoMap + dynamicEDT3D from the distribution CMake under src/octomap,
# install to a local prefix, stage shared libs into src/octomap/lib for pyoctomap.
set -euo pipefail

PROJECT_ROOT="$(cd "${1:?Usage: build_octomap.sh <project_root>}" && pwd)"

OCTO="${PROJECT_ROOT}/src/octomap"
LIB_STAGING="${OCTO}/lib"
INSTALL_PREFIX="${OCTO}/install"

CMAKE_BIN="cmake"
if command -v cmake3 >/dev/null 2>&1; then
  CMAKE_BIN="cmake3"
fi

echo "==> OctoMap CI build (Unix)"
echo "    PROJECT_ROOT=${PROJECT_ROOT}"
echo "    OCTO=${OCTO}"
echo "    cmake=${CMAKE_BIN}"

rm -rf "${OCTO}/build" "${OCTO}/install" "${LIB_STAGING}"
mkdir -p "${LIB_STAGING}" "${OCTO}/build"

RPATH_FLAGS=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  RPATH_FLAGS=(
    -DCMAKE_MACOSX_RPATH=ON
    -DCMAKE_INSTALL_RPATH=@loader_path
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  )
else
  RPATH_FLAGS=(
    '-DCMAKE_INSTALL_RPATH=$ORIGIN'
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  )
fi

(
  cd "${OCTO}/build"
  "${CMAKE_BIN}" .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DCMAKE_CXX_STANDARD=14 \
    -DBUILD_SHARED_LIBS=ON \
    "${RPATH_FLAGS[@]}" \
    -DBUILD_OCTOVIS_SUBPROJECT=OFF \
    -DBUILD_DYNAMICETD3D_SUBPROJECT=ON \
    -DDYNAMICEDT3D_BUILD_EXAMPLES=OFF \
    -DBUILD_TESTING=OFF
  "${CMAKE_BIN}" --build . --parallel "$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  "${CMAKE_BIN}" --install .
)

# Stage for setuptools / cibuildwheel (predictable layout)
mkdir -p "${LIB_STAGING}"
for sub in lib lib64; do
  d="${INSTALL_PREFIX}/${sub}"
  [[ -d "${d}" ]] || continue
  while IFS= read -r -d '' f; do
    cp -av "${f}" "${LIB_STAGING}/"
  done < <(find "${d}" -maxdepth 1 \( -type f -o -type l \) \( \
    -name 'liboctomap*' -o -name 'liboctomath*' -o -name 'libdynamicedt3d*' \) -print0 2>/dev/null)
done

echo "==> Staged under ${LIB_STAGING}:"
ls -la "${LIB_STAGING}"

# Verify we have the three shared libs (.so / .so.* on Linux, .dylib on macOS)
missing=0
for base in liboctomap liboctomath libdynamicedt3d; do
  shopt -s nullglob
  candidates=(
    "${LIB_STAGING}/${base}.so"
    "${LIB_STAGING}/${base}.so."*
    "${LIB_STAGING}/${base}"*.dylib
  )
  shopt -u nullglob
  ok=0
  for f in "${candidates[@]}"; do
    if [[ -f "${f}" ]]; then
      ok=1
      break
    fi
  done
  if [[ "${ok}" -ne 1 ]]; then
    echo "ERROR: missing ${base} (.so / .so.* / .dylib) under ${LIB_STAGING}"
    missing=1
  fi
done
if [[ "${missing}" -ne 0 ]]; then
  exit 1
fi

# manylinux / Linux CI: put SONAME libs on the loader path so auditwheel repair
# does not depend on {project} inside CIBW_REPAIR_WHEEL_COMMAND (not substituted there).
if [[ "$(uname -s)" == "Linux" ]] && [[ -w /usr/local/lib || "$(id -u)" -eq 0 ]]; then
  echo "==> Copying staged .so into /usr/local/lib (auditwheel + linker visibility)"
  mkdir -p /usr/local/lib
  shopt -s nullglob
  for f in "${LIB_STAGING}"/liboctomap*.so* "${LIB_STAGING}"/liboctomath*.so* "${LIB_STAGING}"/libdynamicedt3d*.so*; do
    [[ -e "${f}" || -L "${f}" ]] || continue
    cp -afv "${f}" /usr/local/lib/
  done
  shopt -u nullglob
  ldconfig 2>/dev/null || true
fi

echo "==> OctoMap CI build OK"
