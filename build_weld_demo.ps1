param(
    [string]$PythonPath = "$PSScriptRoot\venv\Scripts\python.exe",
    [switch]$SkipArchive
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python not found: $PythonPath"
}

Push-Location $PSScriptRoot
try {
    & $PythonPath -m PyInstaller --noconfirm --clean weld_demo.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    $distPath = Join-Path $PSScriptRoot "dist\WeldDefectDemo"
    $exePath = Join-Path $distPath "WeldDefectDemo.exe"
    if (-not (Test-Path -LiteralPath $exePath)) {
        throw "Build completed without producing $exePath"
    }

    Write-Host "Executable: $exePath"

    if (-not $SkipArchive) {
        $releaseDir = Join-Path $PSScriptRoot "release"
        New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
        $archivePath = Join-Path $releaseDir "WeldDefectDemo-Windows-x64.zip"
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
