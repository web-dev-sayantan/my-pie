#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repo="$PWD"
version="$(node -p 'require("./package.json").version')"
runtime="$(node -p 'process.execPath')"
store="$(pnpm store path)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
payload="$work/my-pie-$version"
output="$repo/dist/homebrew"

mkdir -p "$payload" "$work/project"
pnpm build --outDir "$payload/dist"
rm "$payload/dist/verify.js"
cp package.json pnpm-lock.yaml "$payload/"
pnpm --dir "$payload" install --prod --frozen-lockfile --ignore-scripts --store-dir "${store%/*}" "$@"
rm "$payload/pnpm-lock.yaml"
cp LICENSE README.md models.json .env.example "$payload/"

archive="my-pie-$version.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$work/$archive" -C "$work" "my-pie-$version"
mkdir "$work/unpacked"
tar -xzf "$work/$archive" -C "$work/unpacked"
(
  cd "$work/project"
  "$runtime" "$work/unpacked/my-pie-$version/dist/index.js" --help |
    grep -Fq 'Usage: my-pie [options]'
)

checksum="$(shasum -a 256 "$work/$archive" | cut -d ' ' -f 1)"
sed -e "s/@VERSION@/$version/g" -e "s/@SHA256@/$checksum/g" \
  packaging/my-pie.rb.in > "$work/my-pie.rb"
mkdir -p "$output"
mv "$work/$archive" "$work/my-pie.rb" "$output/"
printf 'Created %s and %s\n' "$output/$archive" "$output/my-pie.rb"
