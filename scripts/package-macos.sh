#!/bin/bash
# tierlm macOS package (test builds): builds with Metal (Apple's GPU interface) and packs dist/tierlm-<ver>-macos-arm64.tar.gz.
# Usage: scripts/package-macos.sh <version>   (Apple silicon; needs Xcode's command line tools, cmake and ninja)
set -euo pipefail
VER="${1:-dev}"
cd "$(dirname "$0")/.."
BDIR=build-macos
OUT="dist/tierlm-${VER}-macos-arm64"
cmake -S . -B "$BDIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_VERSION="$VER" -DTIERLM_OPENMP=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3
cmake --build "$BDIR" -j
rm -rf "$OUT" && mkdir -p "$OUT/web/vendor" "$OUT/web/fonts" "$OUT/models" "$OUT/licenses" "$OUT/docs"
for t in server run bench devices inspect plan kv embed; do cp "$BDIR/tierlm-$t" "$OUT/"; done
cp web/index.html web/bench.html web/bench-data.js "$OUT/web/"
cp web/vendor/katex.min.js "$OUT/web/vendor/"; cp web/fonts/*.woff2 "$OUT/web/fonts/"
cp web/fonts/OFL.txt "$OUT/licenses/fonts-OFL.txt"
cp docs/*.md "$OUT/docs/"
cp LICENSE "$OUT/licenses/tierlm-LICENSE.txt"; cp THIRD_PARTY_NOTICES.md "$OUT/licenses/"
cp third_party/ggml/LICENSE "$OUT/licenses/ggml-LICENSE.txt"; cp third_party/httplib/LICENSE "$OUT/licenses/cpp-httplib-LICENSE.txt"
cp third_party/json/LICENSE.MIT "$OUT/licenses/nlohmann-json-LICENSE.txt"; cp web/vendor/katex-LICENSE.txt "$OUT/licenses/"
cp third_party/stb/LICENSE "$OUT/licenses/stb_image-LICENSE.txt"
echo "Put your .gguf models here, or choose another folder on tierlm's page." > "$OUT/models/PUT-MODEL-HERE.txt"
cat > "$OUT/start-tierlm.command" <<'S'
#!/bin/bash
# tierlm launcher for macOS: double-click it in Finder. It starts tierlm and opens its page in your browser.
# Close this window (or press Ctrl+C) to stop tierlm.
cd "$(dirname "$0")"
PORT="${1:-8040}"
(sleep 3; open "http://127.0.0.1:$PORT") &
./tierlm-server --web web --port "$PORT"
S
chmod +x "$OUT/start-tierlm.command" "$OUT"/tierlm-*
cat > "$OUT/README-FIRST.txt" <<R
tierlm $VER for macOS (Apple silicon), a test build

This build isn't signed by Apple yet, so macOS blocks it at first. Once, in Terminal:
  xattr -dr com.apple.quarantine "<the folder you unpacked>"
Then:
1. Put a supported .gguf model in the models folder.
2. Double-click start-tierlm.command.

Start here: docs/GETTING_STARTED.md   Problems: docs/FAQ.md   Project page: https://github.com/EHTi-Chad/tierlm
R
tar -C dist -czf "$OUT.tar.gz" "$(basename "$OUT")"
shasum -a 256 "$OUT.tar.gz" | sed 's#dist/##' > "$OUT.tar.gz.sha256"
echo "Done: $OUT.tar.gz"
