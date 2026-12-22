# 启动 DMS（或将参数转交给诊断脚本）。
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    Write-Error "找不到项目的虚拟环境解释器。请先运行 setup_env.ps1。"
}

& $VenvPython -E -s (Join-Path $PSScriptRoot 'run.py') @args
exit $LASTEXITCODE
