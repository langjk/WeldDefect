param(
    [string]$PythonPath = "$PSScriptRoot\venv\Scripts\python.exe",
    [string]$SampleDir = "$PSScriptRoot\dataset\断针-金属夹杂缺陷\断针-金属夹杂缺陷",
    [switch]$NoSamples,
    [switch]$SkipArchive
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python not found: $PythonPath"
}

Push-Location $PSScriptRoot
try {
    & $PythonPath -m PyInstaller --noconfirm --clean needle_demo.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    $distPath = Join-Path $PSScriptRoot "dist\NeedleDefectDemo"
    $exePath = Join-Path $distPath "NeedleDefectDemo.exe"
    if (-not (Test-Path -LiteralPath $exePath)) {
        throw "Build completed without producing $exePath"
    }

    # 样例图像放在 exe 旁边的“样例图像”文件夹，程序启动时自动载入
    if (-not $NoSamples -and (Test-Path -LiteralPath $SampleDir)) {
        $dst = Join-Path $distPath "样例图像"
        New-Item -ItemType Directory -Path $dst -Force | Out-Null
        Get-ChildItem -LiteralPath $SampleDir -File | Where-Object { $_.Extension -match '^\.(tif|tiff)$' } |
            Copy-Item -Destination $dst -Force
    }

    Write-Host "Executable: $exePath"

    if (-not $SkipArchive) {
        $releaseDir = Join-Path $PSScriptRoot "release"
        New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
        $archivePath = Join-Path $releaseDir "NeedleDefectDemo-Windows-x64.zip"
        if (Test-Path -LiteralPath $archivePath) {
            Remove-Item -LiteralPath $archivePath -Force
        }
        Compress-Archive -Path (Join-Path $distPath "*") -DestinationPath $archivePath -CompressionLevel Optimal
        Write-Host "Archive: $archivePath"
    }
}
finally {
    Pop-Location
}
