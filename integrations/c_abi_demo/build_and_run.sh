#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LIB_DIR="${LSI4_LIB_DIR:-${REPO_ROOT}/engine/target/release}"
if [[ ! -f "${LIB_DIR}/liblsi4.so" && -f "${REPO_ROOT}/engine/bin/liblsi4.so" ]]; then
  LIB_DIR="${REPO_ROOT}/engine/bin"
fi

/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra \
  -I"${REPO_ROOT}/include" \
  "${SCRIPT_DIR}/lsi4_c_abi_demo.cpp" \
  -L"${LIB_DIR}" -Wl,-rpath,"${LIB_DIR}" -llsi4 \
  -o "${SCRIPT_DIR}/lsi4_c_abi_demo"

"${SCRIPT_DIR}/lsi4_c_abi_demo" "$@"
