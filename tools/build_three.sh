#!/usr/bin/env bash
# Usage: tools/build_three.sh VERSION
#
# Bundle three.js VERSION (e.g. 0.187.0) and its OrbitControls into src/focalplane/three.min.js: one minified plain
# script defining the global THREE, with THREE.OrbitControls. FocalPlane.view copies it into each viewer HTML, so
# the viewer opens offline. Run it from the repository root, only to change the three.js version; it needs node,
# npm and network, and works in a temporary folder (npm cache included) that it removes at the end.
set -euo pipefail

version=${1:?usage: tools/build_three.sh VERSION}
out="$(pwd)/src/focalplane/three.min.js"
[[ -d src/focalplane ]] || { echo "run from the repository root" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export npm_config_cache="$work/npm-cache"
npm init -y > /dev/null
npm install --no-save --silent "three@$version" esbuild
cat > entry.js <<'EOF'
export * from "three";
export { OrbitControls } from "three/addons/controls/OrbitControls.js";
EOF
npx esbuild entry.js --bundle --minify --format=iife --global-name=THREE --outfile="$out" \
    --banner:js="/* three.js $version with OrbitControls (MIT licence, https://threejs.org), bundled by tools/build_three.sh */"
echo "wrote $out ($(du -k "$out" | cut -f1) kB)"
