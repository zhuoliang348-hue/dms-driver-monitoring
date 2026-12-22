# 在项目文件夹内创建独立虚拟环境并安装全部依赖。
# 所有下载与缓存都放在 D:\CV内参和外参标定\dms 下，不占用 C 盘。
#
# 用法：
#     powershell -ExecutionPolicy Bypass -File setup_env.ps1
#     powershell -ExecutionPolicy Bypass -File setup_env.ps1 -CpuOnly    # 强制 CPU 版 torch

param(
    [switch]$CpuOnly,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $Root

$Venv    = Join-Path $Root '.venv'
$Py      = Join-Path $Venv 'Scripts\python.exe'
$Cache   = Join-Path $Root '.pip-cache'
$TmpDir  = Join-Path $Root '.tmp'

# 让 pip 的缓存与临时文件都落在项目内（避免写入 C:\Users\...\AppData）
$env:PIP_CACHE_DIR = $Cache
$env:TMP  = $TmpDir
$env:TEMP = $TmpDir
New-Item -ItemType Directory -Force -Path $Cache, $TmpDir | Out-Null

Write-Host "=== DMS 环境安装 ===" -ForegroundColor Cyan
Write-Host "项目目录 : $Root"
Write-Host "虚拟环境 : $Venv"
Write-Host "pip 缓存 : $Cache"
Write-Host ""

if ((Test-Path $Venv) -and $Force) {
    Write-Host "移除已有 .venv ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $Venv
}

if (-not (Test-Path $Py)) {
    Write-Host "[1/4] 创建虚拟环境 ..." -ForegroundColor Cyan
    python -m venv $Venv
    if (-not (Test-Path $Py)) { throw "虚拟环境创建失败" }
} else {
    Write-Host "[1/4] 复用已有虚拟环境" -ForegroundColor Green
}

Write-Host "[2/4] 升级 pip ..." -ForegroundColor Cyan
& $Py -m pip install --upgrade pip | Out-Null

if ($CpuOnly) {
    Write-Host "[3/4] 安装 CPU 版 PyTorch ..." -ForegroundColor Cyan
    & $Py -m pip install torch==2.5.1 torchvision==0.20.1
} else {
    Write-Host "[3/4] 安装 CUDA 12.1 版 PyTorch（约 2.3GB，请耐心等待）..." -ForegroundColor Cyan
    & $Py -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "CUDA 版安装失败，回落到 CPU 版 ..." -ForegroundColor Yellow
        & $Py -m pip install torch==2.5.1 torchvision==0.20.1
    }
}

Write-Host "[4/4] 安装其余依赖 ..." -ForegroundColor Cyan
& $Py -m pip install -r (Join-Path $Root 'requirements.txt')

Write-Host ""
Write-Host "=== 验证 ===" -ForegroundColor Cyan
& $Py -c @"
import sys
print('python  :', sys.version.split()[0])
import numpy, cv2, mediapipe, PySide6, ultralytics
print('numpy   :', numpy.__version__)
print('opencv  :', cv2.__version__)
print('mediapipe:', mediapipe.__version__)
print('PySide6 :', PySide6.__version__)
print('ultralytics:', ultralytics.__version__)
import torch
print('torch   :', torch.__version__)
print('CUDA    :', torch.cuda.is_available(), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''))
"@

Write-Host ""
Write-Host "安装完成。启动界面（推荐用 run.ps1，见 README）：" -ForegroundColor Green
Write-Host "    .\run.ps1" -ForegroundColor Green
Write-Host "  run.ps1 直接使用项目 .venv 的解释器。" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  也可以直接用：" -ForegroundColor DarkGray
Write-Host "    .\.venv\Scripts\python.exe main.py" -ForegroundColor DarkGray
Write-Host ""
Write-Host "摄像头诊断：" -ForegroundColor Green
Write-Host "    .\run.ps1 tools\diag_camera.py" -ForegroundColor Green
Write-Host "若诊断显示 Low 完整性，在管理员 PowerShell 中执行一次：" -ForegroundColor Yellow
Write-Host "    powershell -ExecutionPolicy Bypass -File tools\repair_venv_camera.ps1" -ForegroundColor Yellow
