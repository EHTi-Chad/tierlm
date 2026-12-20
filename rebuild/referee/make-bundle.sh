#!/bin/sh
# Makes the file that carries the rebuild branch to Chad's PC without pushing it anywhere:
#     sh rebuild/referee/make-bundle.sh [OUT]        (default OUT: /mnt/user-data/outputs/tierlm-rebuild.bundle)
# The whole history of the branch (about 7 MB). On the PC it goes to C:\dev\referee\tierlm-rebuild.bundle, where
# gate.bat clones or updates C:\dev\tierlm-rebuild from it. (ggml, the submodule, is not in it: gate.bat borrows it
# from C:\dev\tierlm, or fetches it from GitHub.)
set -e
OUT="${1:-/mnt/user-data/outputs/tierlm-rebuild.bundle}"
cd "$(dirname "$0")/../.."
mkdir -p "$(dirname "$OUT")"
git bundle create "$OUT" refs/heads/rebuild
git bundle verify "$OUT" >/dev/null
echo "$OUT: rebuild at $(git rev-parse --short refs/heads/rebuild), $(du -h "$OUT" | cut -f1)"
