#!/bin/sh
# Device-library folder for gfx1200/gfx1201 compile checks where the installed ROCm device libraries predate RDNA4
# (Ubuntu 24.04's rocm-device-libs-17): copies them and adds oclc_isa_version_1200/1201.bc (one constant each).
#   tools/gfx12_isa_bc.sh /usr/lib/llvm-17/lib/clang/17/amdgcn/bitcode build/dl   then   make check-rocm ROCM_PATH=/usr ROCM_DL=build/dl
# Compile checks only: a real RDNA4 build uses ROCm's own device libraries.
set -e
src=${1:?bitcode folder}; dst=${2:?output folder}; dis=${LLVM_DIS:-llvm-dis-18}; as=${LLVM_AS:-llvm-as-18}
mkdir -p "$dst"; cp "$src"/*.bc "$dst"/
for v in "1200 12000" "1201 12001"; do set -- $v
  [ -f "$dst/oclc_isa_version_$1.bc" ] || "$dis" "$src/oclc_isa_version_1100.bc" -o - | sed "s/i32 11000,/i32 $2,/" | "$as" -o "$dst/oclc_isa_version_$1.bc"
done
echo "gfx12 device-library folder: $dst"
