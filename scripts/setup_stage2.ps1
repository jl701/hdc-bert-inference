# Reproduce the isolated Stage 2 dependencies without altering the training venv.
# This script never elevates, changes firewall rules, or starts a GPU workload.
[CmdletBinding()]
param(
    [switch]$Offline,
    [switch]$VerifyOnly,
    [switch]$SkipToolchain
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$stageRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$stageOutput = Join-Path $stageRoot 'outputs/stage2_20261207'
$stageRuntime = Join-Path $stageRoot 'outputs/moe_agnews_20261205/process_runtime'
$stagePython = Join-Path $stageRuntime 'python.exe'
$stageInstallerPython = Join-Path (Split-Path $stageRoot -Parent) 'hdc-latency-20261108/.venv/Scripts/python.exe'
$stageIdentity = Get-Content -LiteralPath (Join-Path $stageRuntime 'identity.json') -Raw | ConvertFrom-Json
$stageBase = [string]$stageIdentity.source
$stagePythonVersion = '313'
$stageReceipt = [ordered]@{time_utc=[DateTime]::UtcNow.ToString('o'); offline=[bool]$Offline; verify_only=[bool]$VerifyOnly; packages=@(); copied_headers=@(); toolchain=$null}

function Assert-StagePath([string]$Path) {
    $absolute = [System.IO.Path]::GetFullPath($Path)
    $prefix = $stageRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    if (-not $absolute.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Target must remain inside the project: $absolute"
    }
    return $absolute
}

function Get-Sha([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-VerifiedDownload([string]$Url, [string]$Destination, [string]$Sha256) {
    $target = Assert-StagePath $Destination
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        if ((Get-Sha $target) -ne $Sha256.ToLowerInvariant()) {
            throw "Existing download hash differs; preserve and inspect this file: $target"
        }
        return $target
    }
    if ($Offline -or $VerifyOnly) { throw "Required cached download is missing: $target" }
    New-Item -ItemType Directory -Path (Split-Path $target -Parent) -Force | Out-Null
    $partial = Assert-StagePath ($target + '.' + [Guid]::NewGuid().ToString('N') + '.download')
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partial
    if ((Get-Sha $partial) -ne $Sha256.ToLowerInvariant()) {
        throw "Download hash mismatch; retained for inspection: $partial"
    }
    # Both exact paths were checked above; no recursive moves/deletions.
    Move-Item -LiteralPath $partial -Destination $target
    return $target
}

function Get-CompatibleWheel([string]$Name, [string]$Version) {
    $metadataPath = Assert-StagePath (Join-Path $stageOutput "downloads/$Name-$Version.metadata.json")
    if (Test-Path -LiteralPath $metadataPath) {
        $metadata = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
    } else {
        if ($Offline -or $VerifyOnly) { throw "Cached PyPI metadata absent: $metadataPath" }
        $metadataUrl = "https://pypi.org/pypi/$Name/$Version/json"
        $metadata = Invoke-RestMethod -Uri $metadataUrl
        New-Item -ItemType Directory -Path (Split-Path $metadataPath -Parent) -Force | Out-Null
        $metadata | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $metadataPath -Encoding UTF8
    }
    if ([string]$metadata.info.version -ne $Version) { throw "Unexpected PyPI version for $Name" }
    $candidates = @($metadata.urls | Where-Object {
        $_.filename -match '-(cp313-(cp313|none)-win_amd64|cp3(8|9|10|11|12|13)-abi3-win_amd64|py3-none-win_amd64|py3-none-any|py2.py3-none-any)\.whl$'
    } | Sort-Object filename)
    # Protobuf publishes both a Windows ABI3 wheel and a pure-Python wheel.
    # Prefer its compatible native artifact, matching the tested installation.
    $native = @($candidates | Where-Object { $_.filename -like '*-win_amd64.whl' })
    if ($native.Count -gt 0) { $candidates = $native }
    if ($candidates.Count -ne 1) {
        throw "Expected exactly one CPython 3.13 Windows x64 wheel for $Name; found $($candidates.Count)"
    }
    $wheel = $candidates[0]
    if (([Uri]$wheel.url).Host -ne 'files.pythonhosted.org' -or ([Uri]$wheel.url).Scheme -ne 'https') {
        throw "Unexpected package download origin for $Name"
    }
    $path = Get-VerifiedDownload $wheel.url (Join-Path $stageOutput ('downloads/' + $wheel.filename)) $wheel.digests.sha256
    $stageReceipt.packages += [ordered]@{name=$Name; version=$Version; file=$path; sha256=$wheel.digests.sha256; url=$wheel.url}
    return $path
}

function Copy-MatchingTree([string]$Source, [string]$Destination) {
    $sourceRoot = [System.IO.Path]::GetFullPath($Source).TrimEnd('\', '/')
    if (-not (Test-Path -LiteralPath $sourceRoot -PathType Container)) { throw "Missing CPython development files: $sourceRoot" }
    foreach ($file in Get-ChildItem -LiteralPath $sourceRoot -Recurse -File) {
        $relative = $file.FullName.Substring($sourceRoot.Length).TrimStart('\', '/')
        $target = Assert-StagePath (Join-Path $Destination $relative)
        $sha = Get-Sha $file.FullName
        if (Test-Path -LiteralPath $target) {
            if ((Get-Sha $target) -ne $sha) { throw "Refuse to overwrite different CPython development file: $target" }
        } else {
            if ($VerifyOnly) { throw "CPython development file absent: $target" }
            New-Item -ItemType Directory -Path (Split-Path $target -Parent) -Force | Out-Null
            Copy-Item -LiteralPath $file.FullName -Destination $target
        }
        $stageReceipt.copied_headers += [ordered]@{relative_path=$relative; target=$target; sha256=$sha}
    }
}

function Install-Isolated([string]$Folder, [object[]]$Specifications) {
    $target = Assert-StagePath (Join-Path $stageOutput $Folder)
    $wheels = @()
    foreach ($spec in $Specifications) {
        $wheels += Get-CompatibleWheel $spec.name $spec.version
        foreach ($dist in @(Get-ChildItem -LiteralPath $target -Filter '*.dist-info' -Directory -ErrorAction SilentlyContinue)) {
            $lines = Get-Content -LiteralPath (Join-Path $dist.FullName 'METADATA')
            $nameLine = @($lines | Where-Object { $_ -like 'Name: *' })[0]
            $versionLine = @($lines | Where-Object { $_ -like 'Version: *' })[0]
            $foundName = ($nameLine.Substring(6).ToLowerInvariant() -replace '[-_.]+', '-')
            if ($foundName -eq ($spec.name -replace '[-_.]+', '-') -and $versionLine.Substring(9) -ne $spec.version) {
                throw "Refuse to replace an existing isolated package version: $foundName"
            }
        }
    }
    if (-not $VerifyOnly) {
        New-Item -ItemType Directory -Path $target -Force | Out-Null
        & $stageUv --no-config pip install --python $stageInstallerPython --target $target --no-deps --no-index --link-mode copy @wheels
        if ($LASTEXITCODE -ne 0) { throw "Isolated wheel installation failed with exit code $LASTEXITCODE" }
    }
    foreach ($spec in $Specifications) {
        $found = $false
        foreach ($dist in Get-ChildItem -LiteralPath $target -Filter '*.dist-info' -Directory) {
            $lines = Get-Content -LiteralPath (Join-Path $dist.FullName 'METADATA')
            $nameLine = @($lines | Where-Object { $_ -like 'Name: *' })[0]
            $versionLine = @($lines | Where-Object { $_ -like 'Version: *' })[0]
            if (($nameLine.Substring(6).ToLowerInvariant() -replace '[-_.]+', '-') -eq ($spec.name -replace '[-_.]+', '-') -and $versionLine.Substring(9) -eq $spec.version) { $found = $true }
        }
        if (-not $found) { throw "Expected isolated distribution missing: $($spec.name)==$($spec.version)" }
    }
}

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Run this dependency setup as an ordinary user, not an administrator.' }
if ($env:POWERSHELL_TELEMETRY_OPTOUT -notin @('1','true','yes')) { throw 'PowerShell must inherit its official telemetry opt-out before startup. Restart the terminal after applying the existing project setting.' }
if (-not $VerifyOnly -and (Test-Path -LiteralPath (Join-Path $stageRoot 'outputs/moe_agnews_20261205/gpu_job_active.json'))) { throw 'A GPU job is active. Do not mutate dependencies while experiments are running.' }
if (-not (Test-Path -LiteralPath $stagePython) -or -not (Test-Path -LiteralPath $stageInstallerPython)) { throw 'The existing project Python runtimes are required.' }
if ((Get-Sha $stagePython) -ne [string]$stageIdentity.files.'python.exe') { throw 'Dedicated Python identity changed; do not update its development files.' }
if ((Get-Sha (Join-Path $stageBase 'python.exe')) -ne [string]$stageIdentity.files.'python.exe') { throw 'Original CPython binary no longer matches the dedicated runtime.' }
foreach ($header in @('include/Python.h', 'libs/python313.lib')) {
    if (-not (Test-Path -LiteralPath (Join-Path $stageBase $header) -PathType Leaf)) { throw "Missing matching CPython 3.13 development asset: $header" }
}
$stageUv = (Get-Command uv -ErrorAction Stop).Source
$previousUvCache = $env:UV_CACHE_DIR
$previousUvProgress = $env:UV_NO_PROGRESS
try {
    $env:UV_CACHE_DIR = Join-Path $stageOutput 'uv_cache'
    $env:UV_NO_PROGRESS = '1'
    $mainPackages = @(
        @{name='onnx';version='1.19.1'}, @{name='onnxruntime-gpu';version='1.23.2'},
        @{name='triton-windows';version='3.6.0.post26'}, @{name='fastapi';version='0.115.12'},
        @{name='uvicorn';version='0.34.3'}, @{name='starlette';version='0.46.2'},
        @{name='ml-dtypes';version='0.5.4'}, @{name='coloredlogs';version='15.0.1'},
        @{name='humanfriendly';version='10.0'}, @{name='flatbuffers';version='25.12.19'},
        @{name='protobuf';version='6.33.0'}
    )
    $trtPackages = @(@{name='tensorrt-rtx-cu12-bindings';version='1.7.1.116'},
                     @{name='tensorrt-rtx-cu12-libs';version='1.7.1.116'})
    Install-Isolated 'packages' $mainPackages
    Install-Isolated 'trt_packages' $trtPackages
    Copy-MatchingTree (Join-Path $stageBase 'include') (Join-Path $stageRuntime 'include')
    Copy-MatchingTree (Join-Path $stageBase 'libs') (Join-Path $stageRuntime 'libs')
    if (-not $SkipToolchain) {
        $toolchainName = 'llvm-mingw-20261202-ucrt-x86_64'
        $toolchainRoot = Assert-StagePath (Join-Path $stageOutput ('toolchains/' + $toolchainName))
        $zip = Get-VerifiedDownload "https://github.com/mstorsjo/llvm-mingw/releases/download/20261202/$toolchainName.zip" (Join-Path $stageOutput "toolchains/$toolchainName.zip") '89853ceeae5863c9e69b13576d0da910b586aff5b250a3a4c2951cd71b497158'
        if (-not (Test-Path -LiteralPath $toolchainRoot)) {
            if ($VerifyOnly) { throw 'The isolated LLVM-MinGW directory is missing.' }
            Expand-Archive -LiteralPath $zip -DestinationPath (Split-Path $toolchainRoot -Parent)
        }
        $compiler = Join-Path $toolchainRoot 'bin/clang.exe'
        if ((Get-Sha $compiler) -ne '52d71f40514a420c7f3aca15cd8ab9e3f61a31e7b942e82fcf0378fa1d3dea58') { throw 'Isolated compiler hash mismatch; inspect without overwriting.' }
        $stageReceipt.toolchain = [ordered]@{archive=$zip; archive_sha256=(Get-Sha $zip); compiler=$compiler; compiler_sha256=(Get-Sha $compiler); version='LLVM-MinGW 20261202 / Clang 23.1.7 UCRT x86_64'}
    }
    $receiptDir = Assert-StagePath (Join-Path $stageOutput 'setup_receipts')
    New-Item -ItemType Directory -Path $receiptDir -Force | Out-Null
    $receiptPath = Join-Path $receiptDir ([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ') + '.json')
    $stageReceipt | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $receiptPath -Encoding UTF8
    Write-Output "Isolated Stage 2 dependencies verified. Receipt: $receiptPath"
    Write-Output 'No training environment, firewall, approval mechanism, or GPU job was changed.'
} finally {
    $env:UV_CACHE_DIR = $previousUvCache
    $env:UV_NO_PROGRESS = $previousUvProgress
}
