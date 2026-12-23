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
$staging = $null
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
    $staging = Join-Path $repo "dist/.package-$([Guid]::NewGuid())"
    New-Item -ItemType Directory $staging | Out-Null
    $dependencyNotices = Join-Path $staging 'dependency-notices.txt'
    $licenseBundle = Join-Path $staging 'LICENSES.txt'
    Invoke-Cargo @('about', 'generate', '--fail', '--locked', '--target', $Target,
        '-o', $dependencyNotices, 'scripts/notices.hbs')
    $notices = [ordered]@{
        'NoiseTrim license' = 'LICENSE'
        'DPDFNet license' = 'src/dsp/dpdfnet/LICENSE-Apache'
        'DPDFNet source' = 'src/dsp/dpdfnet/SOURCE.md'
        'Echo cancellation model' = 'src/dsp/echo/SOURCE.md'
        'Dependency licenses' = $dependencyNotices
    }
    $sections = foreach ($notice in $notices.GetEnumerator()) {
        "$($notice.Key)`n`n$(Get-Content -Raw -LiteralPath $notice.Value)"
    }
    [IO.File]::WriteAllText($licenseBundle, ($sections -join "`n`n"))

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
        'resources/dpdfnet.onnx' = 'src/dsp/dpdfnet/dpdfnet2_48khz_hr.onnx'
        'resources/dpdfnet-weights.f32.gz' = 'src/dsp/dpdfnet/native/weights.f32.gz'
        # Older updaters require this exact archive path. Store the new model here.
        'resources/localvqe-weights.f32' = 'src/dsp/echo/weights.f32'
        'LICENSES.txt' = $licenseBundle
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $repo "dist/noisetrim-$version-windows-x64.zip"
    $temporary = Join-Path $staging 'package.zip'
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
    Get-Item -LiteralPath $zip
} finally {
    if ($staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
    $env:RUSTFLAGS = $previousRustFlags
    $env:NOISETRIM_EXTERNAL_MODELS = $previousExternalModels
    Pop-Location
}
