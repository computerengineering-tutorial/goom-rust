#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ANDROID_SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
BUILD_TOOLS="${ANDROID_SDK}/build-tools/35.0.0"
PLATFORM_JAR="${ANDROID_SDK}/platforms/android-35/android.jar"
NDK_DIR="${ANDROID_SDK}/ndk/27.0.12077973"
NDK_CLANG="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang"
NDK_AR="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar"

JAVA_HOME_17="/usr/lib/jvm/java-1.17.0-openjdk-amd64"
if [[ -d "${JAVA_HOME_17}" ]]; then
  JAVAC="${JAVA_HOME_17}/bin/javac"
  KEYTOOL="${JAVA_HOME_17}/bin/keytool"
else
  JAVAC="javac"
  KEYTOOL="keytool"
fi

BUILD_DIR="${SCRIPT_DIR}/build"
OBJ_DIR="${BUILD_DIR}/obj"
DEX_DIR="${BUILD_DIR}/dex"
APK_UNALIGNED="${BUILD_DIR}/goom-example-unaligned.apk"
APK_ALIGNED="${BUILD_DIR}/goom-example-aligned.apk"
APK_FINAL="${BUILD_DIR}/goom-example-debug.apk"
KEYSTORE="${BUILD_DIR}/debug.keystore"

rm -rf "${BUILD_DIR}"
mkdir -p "${OBJ_DIR}" "${DEX_DIR}" "${BUILD_DIR}/lib/arm64-v8a"

echo "[1/5] Building Rust JNI library (aarch64-linux-android)..."
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${NDK_CLANG}" \
CC_aarch64_linux_android="${NDK_CLANG}" \
AR_aarch64_linux_android="${NDK_AR}" \
cargo build --release --target aarch64-linux-android -p goom-android \
  --manifest-path "${ROOT_DIR}/Cargo.toml"

cp "${ROOT_DIR}/target/aarch64-linux-android/release/libgoom_android.so" \
   "${BUILD_DIR}/lib/arm64-v8a/libgoom_android.so"

echo "[2/5] Packaging AndroidManifest with aapt2..."
"${BUILD_TOOLS}/aapt2" link \
  --manifest "${SCRIPT_DIR}/AndroidManifest.xml" \
  -I "${PLATFORM_JAR}" \
  -o "${APK_UNALIGNED}"

echo "[3/5] Compiling Java sources..."
"${JAVAC}" --release 11 \
  -classpath "${PLATFORM_JAR}" \
  -d "${OBJ_DIR}" \
  "${SCRIPT_DIR}/src/org/goom/GoomEngine.java" \
  "${SCRIPT_DIR}/src/org/goom/example/MainActivity.java"

echo "[4/5] Converting bytecode to classes.dex with d8..."
find "${OBJ_DIR}" -name '*.class' -print0 | xargs -0 \
  "${BUILD_TOOLS}/d8" --min-api 24 --lib "${PLATFORM_JAR}" --output "${DEX_DIR}"

echo "[5/5] Adding classes.dex + libgoom_android.so, aligning, and signing APK..."
(
  cd "${DEX_DIR}"
  zip -q -u "${APK_UNALIGNED}" classes.dex
)
(
  cd "${BUILD_DIR}"
  zip -q -u "${APK_UNALIGNED}" lib/arm64-v8a/libgoom_android.so
)

"${BUILD_TOOLS}/zipalign" -f 4 "${APK_UNALIGNED}" "${APK_ALIGNED}"

if [[ ! -f "${KEYSTORE}" ]]; then
  "${KEYTOOL}" -genkeypair -v -keystore "${KEYSTORE}" \
    -storepass android -alias androiddebugkey -keypass android \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi

"${BUILD_TOOLS}/apksigner" sign \
  --ks "${KEYSTORE}" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --out "${APK_FINAL}" \
  "${APK_ALIGNED}"

echo ""
echo "APK built successfully: ${APK_FINAL}"
echo "Install on device with: adb install -r ${APK_FINAL}"
