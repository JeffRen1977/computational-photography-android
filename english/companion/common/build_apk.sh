#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$SCRIPT_DIR/android_app"
BUILD_DIR="$SCRIPT_DIR/build"
SDK_DIR="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
BUILD_TOOLS="$SDK_DIR/build-tools/36.1.0"
PLATFORM_JAR="$SDK_DIR/platforms/android-36.1/android.jar"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/classes" "$BUILD_DIR/dex"

# 1. Compile Java sources
javac --release 11 \
  -classpath "$PLATFORM_JAR" \
  -d "$BUILD_DIR/classes" \
  "$APP_DIR"/src/com/book/camcapture/*.java

# 2. Convert bytecode to DEX
"$BUILD_TOOLS/d8" \
  --lib "$PLATFORM_JAR" \
  --output "$BUILD_DIR/dex" \
  "$BUILD_DIR"/classes/com/book/camcapture/*.class

# 3. Link AndroidManifest into base APK
"$BUILD_TOOLS/aapt2" link \
  -I "$PLATFORM_JAR" \
  --manifest "$APP_DIR/AndroidManifest.xml" \
  -o "$BUILD_DIR/unsigned.apk"

# 4. Pack classes.dex into APK
(cd "$BUILD_DIR/dex" && zip -q "$BUILD_DIR/unsigned.apk" classes.dex)

# 5. Zipalign
"$BUILD_TOOLS/zipalign" -f 4 "$BUILD_DIR/unsigned.apk" "$BUILD_DIR/aligned.apk"

# 6. Create ephemeral debug keystore if needed and sign APK
KEYSTORE="$SCRIPT_DIR/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
  keytool -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android -keypass android \
    -alias androiddebugkey \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=BookCamCapture,O=Textbook,C=US" >/dev/null 2>&1
fi

"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --ks-key-alias androiddebugkey \
  --out "$BUILD_DIR/book-camcapture.apk" \
  "$BUILD_DIR/aligned.apk"

echo "Built signed APK: $BUILD_DIR/book-camcapture.apk"
