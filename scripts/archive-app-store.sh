#!/bin/bash
# Archives Pommier for the App Store: the Mac app (sandboxed) and the iPad app.
# It builds and exports; it uploads nothing. Upload the results with Transporter or Xcode.
#
# Needs, in the Apple developer account of the team given below:
#   - the bundle identifier passed here, registered as an App ID;
#   - on that App ID, the capabilities "Increased Memory Limit" and
#     "Extended Virtual Addressing";
#   - distribution certificates (Xcode creates them with -allowProvisioningUpdates).
#
# Environment:
#   POMMIER_TEAM_ID        Apple developer team id (required; never commit it)
#   POMMIER_BUNDLE_ID      default app.pommier: one identifier for both apps, so the store
#                          lists them as one app (the disk image build keeps its own)
#   POMMIER_DERIVED_DATA   xcodebuild derived data (default build/DerivedData)
#   POMMIER_ONLY           "mac" or "ipad" to archive one of the two
#
# See docs/release/app-store.md for the whole procedure.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${POMMIER_TEAM_ID:?set POMMIER_TEAM_ID to your Apple developer team id}"
MAC_ID="${POMMIER_BUNDLE_ID:-app.pommier}"
IPAD_ID="$MAC_ID"
DERIVED="${POMMIER_DERIVED_DATA:-$ROOT/build/DerivedData}"
OUT="$ROOT/build/app-store"
ONLY="${POMMIER_ONLY:-}"
mkdir -p "$OUT"

if pgrep -x xcodebuild > /dev/null; then
    echo "another xcodebuild is running: wait for it to finish" >&2
    exit 1
fi

OPTIONS="$OUT/ExportOptions.plist"
cat > "$OPTIONS" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>method</key>
	<string>app-store-connect</string>
	<key>destination</key>
	<string>export</string>
	<key>teamID</key>
	<string>$POMMIER_TEAM_ID</string>
	<key>signingStyle</key>
	<string>automatic</string>
</dict>
</plist>
EOF

archive() {  # scheme, destination, archive name, then extra build settings
    local scheme="$1" destination="$2" name="$3"
    shift 3
    echo "archiving ${scheme}..."
    xcodebuild -project "$ROOT/App/Pommier.xcodeproj" -scheme "$scheme" -configuration Release \
        -destination "$destination" -derivedDataPath "$DERIVED" \
        -archivePath "$OUT/$name.xcarchive" \
        -skipMacroValidation -skipPackagePluginValidation -allowProvisioningUpdates \
        DEVELOPMENT_TEAM="$POMMIER_TEAM_ID" "$@" archive | tail -n 3
    echo "exporting ${scheme}..."
    xcodebuild -exportArchive -archivePath "$OUT/$name.xcarchive" -exportPath "$OUT/$name" \
        -exportOptionsPlist "$OPTIONS" -allowProvisioningUpdates | tail -n 3
}

if [[ "$ONLY" != "ipad" ]]; then
    archive Pommier 'generic/platform=macOS' Pommier-mac \
        PRODUCT_BUNDLE_IDENTIFIER="$MAC_ID" \
        ARCHS=arm64 \
        ENABLE_APP_SANDBOX=YES CODE_SIGN_ENTITLEMENTS=Mac/Pommier-AppStore.entitlements
fi
if [[ "$ONLY" != "mac" ]]; then
    archive PommierNode 'generic/platform=iOS' Pommier-ipad \
        PRODUCT_BUNDLE_IDENTIFIER="$IPAD_ID"
fi

echo "done: $OUT"
ls "$OUT"
