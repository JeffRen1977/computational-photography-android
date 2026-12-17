#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="/tmp/ch17-qnn-build"
AAR_DIR="/tmp/ort-qnn"
SDK_DIR="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
BUILD_TOOLS="$SDK_DIR/build-tools/36.1.0"
PLATFORM_JAR="$SDK_DIR/platforms/android-36.1/android.jar"
KEYSTORE="$(cd "$SCRIPT_DIR/../../common" && pwd)/debug.keystore"

if [ ! -f "$AAR_DIR/ort-qnn.aar" ] || [ ! -f "$AAR_DIR/qnn-runtime.aar" ]; then
  echo "ERROR: Missing $AAR_DIR/ort-qnn.aar or qnn-runtime.aar" >&2
  exit 1
fi

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/ort" "$BUILD_DIR/qnn" "$BUILD_DIR/classes" "$BUILD_DIR/dex" "$BUILD_DIR/stage/lib/arm64-v8a"

unzip -qo "$AAR_DIR/ort-qnn.aar" -d "$BUILD_DIR/ort"
unzip -qo "$AAR_DIR/qnn-runtime.aar" -d "$BUILD_DIR/qnn"

# 1. Compile QnnBenchActivity against android.jar + ORT classes.jar
javac --release 11 \
  -classpath "$PLATFORM_JAR:$BUILD_DIR/ort/classes.jar" \
  -d "$BUILD_DIR/classes" \
  "$SCRIPT_DIR"/src/com/book/qnnbench/*.java

# 2. Dex app classes + ORT Java API
"$BUILD_TOOLS/d8" \
  --min-api 30 \
  --lib "$PLATFORM_JAR" \
  --output "$BUILD_DIR/dex" \
  "$BUILD_DIR"/classes/com/book/qnnbench/*.class \
  "$BUILD_DIR/ort/classes.jar"

# 3. Link AndroidManifest
"$BUILD_TOOLS/aapt2" link \
  -I "$PLATFORM_JAR" \
  --manifest "$SCRIPT_DIR/AndroidManifest.xml" \
  -o "$BUILD_DIR/unsigned.apk"

# 4. Pack DEX + native arm64-v8a libraries (ORT + QNN CPU/GPU/HTP + Hexagon skels)
cp "$BUILD_DIR"/ort/jni/arm64-v8a/*.so "$BUILD_DIR/stage/lib/arm64-v8a/"
cp "$BUILD_DIR"/qnn/jni/arm64-v8a/*.so "$BUILD_DIR/stage/lib/arm64-v8a/"
cp "$BUILD_DIR"/dex/classes*.dex "$BUILD_DIR/stage/"

(cd "$BUILD_DIR/stage" && zip -q "$BUILD_DIR/unsigned.apk" classes*.dex && zip -q -r -0 "$BUILD_DIR/unsigned.apk" lib)

# 5. Zipalign (page-aligned 4096 bytes for uncompressed native .so!)
"$BUILD_TOOLS/zipalign" -f -p 4 "$BUILD_DIR/unsigned.apk" "$BUILD_DIR/aligned.apk"

# 6. Sign
"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --ks-key-alias androiddebugkey \
  --out "$BUILD_DIR/book-ch17-qnn.apk" \
  "$BUILD_DIR/aligned.apk"

echo "Built signed QNN benchmark APK: $BUILD_DIR/book-ch17-qnn.apk"
ls -lh "$BUILD_DIR/book-ch17-qnn.apk"
