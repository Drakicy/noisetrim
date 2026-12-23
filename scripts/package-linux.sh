#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

binary=${1:-${CARGO_TARGET_DIR:-target}/release/noisetrim}
destination=${2:-dist}
version=$(awk -F '"' '/^version = "/ { print $2; exit }' Cargo.toml)
if [[ ! -x "$binary" || -z "$version" ]]; then
    printf 'Build the Linux x86-64 release binary before packaging.\n' >&2
    exit 1
fi

name="noisetrim-$version-linux-x86_64"
staging=$(mktemp -d)
trap 'rm -rf -- "$staging"' EXIT
package="$staging/$name"
licenses="$package/share/licenses/noisetrim"
archive="$name.tar.gz"

install -Dm755 "$binary" "$package/bin/noisetrim"
install -Dm644 assets/noisetrim.desktop "$package/share/applications/noisetrim.desktop"
install -Dm644 assets/noisetrim.png "$package/share/icons/hicolor/256x256/apps/noisetrim.png"
install -Dm644 LICENSE "$licenses/NoiseTrim-MIT.txt"
install -Dm644 src/dsp/dpdfnet/LICENSE-Apache "$licenses/DPDFNet-Apache-2.0.txt"
install -Dm644 src/dsp/dpdfnet/SOURCE.md "$licenses/DPDFNet-source.md"
install -Dm644 src/dsp/echo/SOURCE.md "$licenses/Echo-cancellation-source.md"
cargo about generate --fail --offline --locked --target x86_64-unknown-linux-gnu \
    -o "$licenses/THIRD-PARTY-NOTICES.txt" scripts/notices.hbs

mkdir -p -- "$destination"
tar -czf "$destination/$archive" -C "$staging" "$name"
(
    cd -- "$destination"
    sha256sum "$archive" > "$archive.sha256"
)
printf '%s\n' "$destination/$archive" "$destination/$archive.sha256"
