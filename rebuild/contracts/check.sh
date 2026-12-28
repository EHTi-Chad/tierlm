#!/usr/bin/env bash
# The contract headers moved to engine/include/tlm (review R4); this forwards to their check.
exec "$(cd "$(dirname "$0")/../.." && pwd)/engine/include/check.sh" "$@"
