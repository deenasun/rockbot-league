#!/bin/sh
# Run the tests. With only the Command Line Tools installed, Swift Testing is outside the default search path, so add it.
set -e
cd "$(dirname "$0")/.."
FRAMEWORKS=/Library/Developer/CommandLineTools/Library/Developer/Frameworks
LIBRARIES=/Library/Developer/CommandLineTools/Library/Developer/usr/lib
if [ -d "$FRAMEWORKS" ] && ! xcode-select -p | grep -q Xcode.app; then
  exec swift test -Xswiftc -F -Xswiftc "$FRAMEWORKS" -Xlinker -F -Xlinker "$FRAMEWORKS" \
    -Xlinker -rpath -Xlinker "$FRAMEWORKS" -Xlinker -rpath -Xlinker "$LIBRARIES" "$@"
fi
exec swift test "$@"
