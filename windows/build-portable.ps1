param(
    [string] $Binary,
    [string] $Target = 'x86_64-pc-windows-msvc'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-Cargo {
    param([string[]] $Arguments)
    & cargo @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Cargo exited with code $LASTEXITCODE"
    }
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$previousRustFlags = $env:RUSTFLAGS
$previousExternalModels = $env:NOISETRIM_EXTERNAL_MODELS
if ($Binary) {
    $Binary = (Resolve-Path -LiteralPath $Binary).Path
}

Push-Location $repo
try {
    $manifest = Get-Content -Raw 'Cargo.toml'
    if ($manifest -notmatch '(?m)^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"\s*$') {
        throw 'Set a stable major.minor.patch version in Cargo.toml before packaging NoiseTrim.'
    }
    $version = $Matches[1]
    New-Item -ItemType Directory -Force 'dist' | Out-Null
    Invoke-Cargo @('about', 'generate', '--fail', '--locked', '--target', $Target,
        '-o', 'dist/THIRD-PARTY-NOTICES.txt', 'scripts/notices.hbs')

    if (!$Binary) {
        $env:NOISETRIM_EXTERNAL_MODELS = '1'
        $env:RUSTFLAGS = "$previousRustFlags -C target-feature=+crt-static".Trim()
        $targetDir = Join-Path $repo 'target'
        Invoke-Cargo @('build', '--release', '--locked', '--target', $Target,
            '--target-dir', $targetDir, '--bin', 'noisetrim')
        $Binary = Join-Path $targetDir "$Target/release/noisetrim.exe"
    }

    $files = [ordered]@{
        'noisetrim.exe' = $Binary
        "resources/$version/dpdfnet2_48khz_hr.onnx" = 'src/dsp/dpdfnet/dpdfnet2_48khz_hr.onnx'
        "resources/$version/dpdfnet2-weights.f32.gz" = 'src/dsp/dpdfnet/native/weights.f32.gz'
        "resources/$version/localvqe-v1.4-aec-2.7k.f32" = 'src/dsp/localvqe/weights.f32'
        "resources/$version/NoiseTrim-MIT.txt" = 'LICENSE'
        "resources/$version/DPDFNet-Apache-2.0.txt" = 'src/dsp/dpdfnet/LICENSE-Apache'
        "resources/$version/DPDFNet-source.md" = 'src/dsp/dpdfnet/SOURCE.md'
        "resources/$version/LocalVQE-Apache-2.0.txt" = 'src/dsp/localvqe/LICENSE-Apache'
        "resources/$version/LocalVQE-source.md" = 'src/dsp/localvqe/SOURCE.md'
        "resources/$version/THIRD-PARTY-NOTICES.txt" = 'dist/THIRD-PARTY-NOTICES.txt'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $repo "dist/noisetrim-$version-windows-x64.zip"
    $temporary = "$zip.$([Guid]::NewGuid()).tmp"
    try {
        $archive = [System.IO.Compression.ZipFile]::Open($temporary, 'Create')
        try {
            foreach ($entry in $files.GetEnumerator()) {
                $source = (Resolve-Path -LiteralPath $entry.Value).Path
                [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                    $archive, $source, $entry.Key, 'Optimal') | Out-Null
            }
        } finally {
            $archive.Dispose()
        }
        Move-Item -LiteralPath $temporary -Destination $zip -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary
        }
    }
    Get-Item -LiteralPath $zip
} finally {
    $env:RUSTFLAGS = $previousRustFlags
    $env:NOISETRIM_EXTERNAL_MODELS = $previousExternalModels
    Pop-Location
}
