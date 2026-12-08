#!/bin/bash
# Builds Pommier.app in Release and packs it into build/Pommier-<version>.dmg, with a link to
# /Applications so it can be dragged in.
#
# Signing: $POMMIER_SIGN_IDENTITY (a "Developer ID Application: …" identity from the keychain),
# ad hoc ("-") by default. No notarization, no upload: an ad hoc signed app opens with
# right-click > Open the first time (or System Settings > Privacy & Security > Open Anyway).
#
# Environment:
#   POMMIER_SIGN_IDENTITY  codesign identity (default "-", ad hoc)
#   POMMIER_DERIVED_DATA   xcodebuild derived data (default build/DerivedData)
#   POMMIER_SKIP_BUILD=1   pack the app already built in the derived data
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="0.1"
IDENTITY="${POMMIER_SIGN_IDENTITY:--}"
if [[ -n "${POMMIER_DERIVED_DATA:-}" ]]; then
    DERIVED="$POMMIER_DERIVED_DATA"
else
    DERIVED="$ROOT/build/DerivedData"
fi
APP="$DERIVED/Build/Products/Release/Pommier.app"
OUT="$ROOT/build"
DMG="$OUT/Pommier-$VERSION.dmg"

if [[ "${POMMIER_SKIP_BUILD:-0}" != "1" ]]; then
    if pgrep -x xcodebuild > /dev/null; then
        echo "another xcodebuild is running: wait for it to finish" >&2
        exit 1
    fi
    echo "building Pommier (Release)…"
    xcodebuild -project "$ROOT/App/Pommier.xcodeproj" -scheme Pommier -configuration Release \
        -destination 'platform=macOS' -derivedDataPath "$DERIVED" \
        -skipMacroValidation -skipPackagePluginValidation build | tail -n 3
fi
[[ -d "$APP" ]] || { echo "no app at $APP" >&2; exit 1; }

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/Pommier.app"

echo "signing with identity '$IDENTITY'…"
# Nested code first (frameworks, bundles), then the app, with the hardened runtime.
find "$STAGE/Pommier.app/Contents" -depth \( -name "*.framework" -o -name "*.dylib" -o -name "*.bundle" \) -print0 2>/dev/null \
    | while IFS= read -r -d '' item; do
        codesign --force --options runtime --timestamp=none --sign "$IDENTITY" "$item"
    done
codesign --force --options runtime --timestamp=none --sign "$IDENTITY" "$STAGE/Pommier.app"
codesign --verify --deep --strict "$STAGE/Pommier.app"

ln -s /Applications "$STAGE/Applications"
mkdir -p "$OUT"
rm -f "$DMG"
hdiutil create -volname "Pommier $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$DMG" > /dev/null
echo "$DMG ($(du -h "$DMG" | cut -f1))"
