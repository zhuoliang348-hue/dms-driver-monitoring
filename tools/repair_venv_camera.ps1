# Run once from an administrator PowerShell after creating/recreating .venv.
# Only the integrity labels of the two project Python executables are changed.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Scripts = Join-Path $Root '.venv\Scripts'
$Report = Join-Path $Root 'data\camera_diagnostics'
New-Item -ItemType Directory -Force -Path $Report | Out-Null
$Log = Join-Path $Report 'repair.log'
try {
    $Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $Principal = [Security.Principal.WindowsPrincipal]::new($Identity)
    if (-not $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Open an administrator PowerShell and run this script again (UAC is required).'
    }
    foreach ($Name in @('python.exe', 'pythonw.exe')) {
        $Target = Join-Path $Scripts $Name
        if (-not (Test-Path -LiteralPath $Target -PathType Leaf)) { throw "Missing: $Target" }
        "Before: $Target" | Out-File -FilePath $Log -Append -Encoding utf8
        & icacls.exe $Target | Out-File -FilePath $Log -Append -Encoding utf8
        & icacls.exe $Target /setintegritylevel M | Out-File -FilePath $Log -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "Cannot set Medium integrity: $Target" }
        & icacls.exe $Target | Out-File -FilePath $Log -Append -Encoding utf8
    }
    'SUCCESS: project Python executables now have Medium integrity.' | Out-File -FilePath $Log -Append -Encoding utf8
} catch {
    "FAILED: $_" | Out-File -FilePath $Log -Append -Encoding utf8
    throw
}
