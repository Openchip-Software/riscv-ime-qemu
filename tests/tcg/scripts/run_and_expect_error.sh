#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Run a command that must fail, and check that its output contains an
# expected error message.

set -uo pipefail

if [ $# -lt 2 ]; then
    echo "run_and_expect_error: 'expected error' cmd [args]..." 1>&2
    exit 1
fi
expected="$1"; shift
output=$("$@" 2>&1)
rc=$?
echo "$output"
if [ $rc -eq 0 ]; then
    echo "command succeeded, expected an error: $expected" 1>&2
    exit 1
fi
if ! echo "$output" | grep -qF -- "$expected"; then
    echo "output does not contain the expected error: $expected" 1>&2
    exit 1
fi
exit 0
