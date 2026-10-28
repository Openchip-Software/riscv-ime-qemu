#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Run a test command with extra arguments after the test binary.
# The tcg meson.build puts the binary last on the command line, so a
# test that reads argv needs this wrapper.

set -euo pipefail

usage="run_with_args: arg... -- cmd [args]..."
args=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    args+=("$1"); shift
done
if [ $# -lt 2 ]; then
    echo "$usage" 1>&2
    exit 1
fi
shift
set -x
"$@" "${args[@]}"
