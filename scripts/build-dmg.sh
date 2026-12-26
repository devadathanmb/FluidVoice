#!/bin/bash
# Build the unsigned ARM64 Release app and package it as a DMG.
# The personal DMG workflow runs this same script, so a local pass predicts CI.
#
# Usage: scripts/build-dmg.sh [output.dmg]
# FLUID_DMG_DERIVED_DATA overrides the DerivedData directory.
set -euo pipefail
cd "$(dirname "$0")/.."

dmg_path="${1:-build/FluidVoice-freedom-arm64.dmg}"
# DerivedData is excluded from SwiftLint, which would otherwise scan package checkouts.
derived_data="${FLUID_DMG_DERIVED_DATA:-$PWD/DerivedData/dmg}"

wanted_xcode="$(cat .xcode-version)"
actual_xcode="$(xcodebuild -version | awk 'NR == 1 { print $2 }')"
if [ "$actual_xcode" != "$wanted_xcode" ]; then
    echo "warning: building with Xcode $actual_xcode, but CI uses $wanted_xcode (.xcode-version); this build does not predict CI." >&2
fi

# The app target compiles per file: whole-module mode is one long serial step
# that peaks above 8 GB of memory. Packages keep whole-module optimization.
# Coverage, dSYMs and the index are not shipped, so they are not built.
xcodebuild build \
    -project Fluid.xcodeproj \
    -scheme Fluid \
    -configuration Release \
    -destination 'platform=macOS,arch=arm64' \
    -derivedDataPath "$derived_data" \
    -disableAutomaticPackageResolution \
    -showBuildTimingSummary \
    COMPILATION_CACHE_ENABLE_CACHING=YES \
    FLUID_SWIFT_MODE_fluid=singlefile \
    'SWIFT_COMPILATION_MODE=$(FLUID_SWIFT_MODE_$(TARGET_NAME):default=wholemodule)' \
    DEBUG_INFORMATION_FORMAT=dwarf \
    ENABLE_CODE_COVERAGE=NO \
    CLANG_COVERAGE_MAPPING=NO \
    COMPILER_INDEX_STORE_ENABLE=NO \
    CODE_SIGN_IDENTITY= \
    CODE_SIGNING_REQUIRED=NO \
    CODE_SIGNING_ALLOWED=NO

app_path="$derived_data/Build/Products/Release/FluidVoice.app"
test -d "$app_path"

staging_dir="$(mktemp -d)"
trap 'rm -rf "$staging_dir"' EXIT
ditto "$app_path" "$staging_dir/FluidVoice.app"
ln -s /Applications "$staging_dir/Applications"
mkdir -p "$(dirname "$dmg_path")"
hdiutil create -volname FluidVoice -srcfolder "$staging_dir" -format UDZO -ov "$dmg_path"
echo "DMG: $dmg_path"
