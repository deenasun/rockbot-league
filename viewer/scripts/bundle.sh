#!/bin/sh
# Build Rockbot.app from the Swift package using only the Command Line Tools. Xcode is not needed.
#   sh scripts/bundle.sh            -> build/Rockbot.app (release, ad-hoc signed)
#   sh scripts/bundle.sh --install  -> also copy it to ~/Applications
set -e
cd "$(dirname "$0")/.."
swift build -c release --product Rockbot
APP=build/Rockbot.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$(swift build -c release --show-bin-path)/Rockbot" "$APP/Contents/MacOS/Rockbot"
# The app draws its own icon (AppIconView), so the icon always matches the logo inside the app.
# It is redrawn only when its source changes. Each render differs by a few bytes, and the bundle's
# signature includes the icon, so redrawing every time would make every build look like a new app.
if [ ! -s build/AppIcon.icns ] || [ Sources/Rockbot/Icon.swift -nt build/AppIcon.icns ] || [ Sources/Rockbot/Theme.swift -nt build/AppIcon.icns ]; then
  rm -rf build/AppIcon.iconset
  "$APP/Contents/MacOS/Rockbot" --icon build/AppIcon.iconset
  iconutil -c icns -o build/AppIcon.icns build/AppIcon.iconset
fi
cp build/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
VERSION=$(cat VERSION 2>/dev/null || echo 0.1.0)
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Rockbot</string>
  <key>CFBundleDisplayName</key><string>Rockbot</string>
  <key>CFBundleIdentifier</key><string>local.rockbot.mac</string>
  <key>CFBundleExecutable</key><string>Rockbot</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
# Ad-hoc signature: the app runs on this Mac. On anyone else's Mac, they must click Open Anyway the first time.
codesign --force --sign - "$APP"
echo "built $APP"
if [ "$1" = "--install" ]; then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/Rockbot.app"
  cp -R "$APP" "$HOME/Applications/Rockbot.app"
  echo "installed $HOME/Applications/Rockbot.app"
fi
