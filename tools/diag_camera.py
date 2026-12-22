"""摄像头诊断工具：定位"设备正常但 OpenCV 打不开"的原因。

用法::

    python tools/diag_camera.py
    python tools/diag_camera.py --restart-service   # 需管理员，尝试重启帧服务器

它会依次检查：
1. OpenCV 版本与已编译的摄像头后端
2. 各后端 × 各索引的真实打开结果（含耗时）
3. Windows 设备状态（PnP / DevNodeStatus / 问题码）
4. 相机隐私权限（全局 + 桌面应用）
5. 帧服务器服务状态与进程启动时间
6. 当前占用相机的程序（按 ConsentStore 使用记录）
7. UVC 驱动的 DirectShow 重定向参数
8. 进程完整性级别（Low 级别会被 Windows 直接拒绝访问摄像头）
最后给出按概率排序的处理建议。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def _ps(cmd: str) -> str:
    """执行 PowerShell 片段，返回输出文本（失败返回空串）。"""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); " + cmd],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        return (out.stdout or "") + (out.stderr or "")
    except Exception:  # noqa: BLE001
        return ""


def check_backends(cv2) -> list[str]:
    print("[1] OpenCV 摄像头后端")
    print(f"    版本: {cv2.__version__}")
    names: list[str] = []
    try:
        for b in cv2.videoio_registry.getCameraBackends():
            n = cv2.videoio_registry.getBackendName(b)
            names.append(n)
            print(f"    - {n}")
    except Exception as exc:  # noqa: BLE001
        print(f"    无法读取后端注册表: {exc}")
    if not names:
        print("    !! 这个 OpenCV 构建没有任何摄像头后端")
    return names


def try_open(cv2, indices: range, backends: list[tuple[str, int]]) -> list[dict]:
    print("\n[2] 实际打开测试")
    ok_any: list[dict] = []
    for name, api in backends:
        for idx in indices:
            t0 = time.perf_counter()
            cap = cv2.VideoCapture(idx, api)
            opened = cap.isOpened()
            frame_shape = None
            if opened:
                for _ in range(10):
                    got, frame = cap.read()
                    if got and frame is not None:
                        frame_shape = frame.shape
                        break
                    time.sleep(0.1)
            cap.release()
            ms = (time.perf_counter() - t0) * 1000
            mark = "OK" if frame_shape else ("已打开但无画面" if opened else "失败")
            print(f"    {name:8} idx={idx}  {mark:14} {ms:7.0f} ms  frame={frame_shape}")
            if frame_shape:
                ok_any.append({"index": idx, "backend": name, "size": frame_shape})
    return ok_any


def probe_opencv(max_index: int) -> list[dict] | None:
    try:
        import cv2
    except (ImportError, OSError) as exc:
        print(f"[1] OpenCV 导入失败: {exc}")
        print("[2] 跳过采集测试，继续检查 Windows 设备和权限。")
        return None

    backends = check_backends(cv2)
    api_map = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF, "CAP_ANY": cv2.CAP_ANY}
    tries = [(name, api) for name, api in api_map.items() if name in backends or name == "CAP_ANY"]
    return try_open(cv2, range(max_index), tries)


def check_device() -> None:
    print("\n[3] Windows 设备状态")
    out = _ps(
        "Get-PnpDevice -Class Camera -EA SilentlyContinue | "
        "ForEach-Object { "
        "'  ' + $_.FriendlyName + ' | Status=' + $_.Status + ' | Present=' + $_.Present "
        "+ ' | Problem=' + $_.Problem "
        "}"
    )
    if not out.strip():
        try:
            result = subprocess.run(
                ["pnputil.exe", "/enum-devices", "/connected", "/class", "Camera"],
                capture_output=True, text=True, errors="replace", timeout=10,
            )
            out = result.stdout or result.stderr
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        print(out.strip() or "    (无法查询设备状态)")
        return
    print(out.strip())

    out = _ps(
        "$d = Get-PnpDevice -Class Camera -EA SilentlyContinue | Where-Object Status -eq 'OK'; "
        "foreach ($x in $d) { "
        "$s = Get-PnpDeviceProperty -InstanceId $x.InstanceId -KeyName 'DEVPKEY_Device_DevNodeStatus' -EA SilentlyContinue; "
        "if ($s) { $v = [int]$s.Data; "
        "'  ' + $x.FriendlyName + ' DevNodeStatus=0x' + $v.ToString('X8') "
        "+ ' STARTED=' + (($v -band 0x08) -ne 0) "
        "+ ' DRIVER=' + (($v -band 0x02) -ne 0) "
        "+ ' PROBLEM=' + (($v -band 0x400) -ne 0) } }"
    )
    if out.strip():
        print(out.strip())


def check_privacy() -> None:
    print("\n[4] 相机隐私权限")
    out = _ps(
        "'  当前运行账户        : ' + (whoami.exe); "
        "$m='HKLM:\\Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\webcam'; "
        "if (Test-Path $m) { '  系统级相机访问      : ' + (Get-ItemProperty $m -EA SilentlyContinue).Value } "
        "$b='HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\webcam'; "
        "if (Test-Path $b) { '  当前账户应用权限    : ' + (Get-ItemProperty $b -EA SilentlyContinue).Value } "
        "$n=Join-Path $b 'NonPackaged'; "
        "if (Test-Path $n) { '  桌面应用访问相机    : ' + (Get-ItemProperty $n -EA SilentlyContinue).Value } "
        "else { '  桌面应用访问相机    : (当前账户无此键，权限尚未确认)' }"
    )
    print(out.strip() or "    (无法读取)")


def check_frameserver() -> None:
    print("\n[5] 相机帧服务器 (FrameServer)")
    out = _ps(
        "$s = Get-Service FrameServer -EA SilentlyContinue; "
        "if ($s) { '  服务状态: ' + $s.Status + '  启动类型: ' + $s.StartType } else { '  服务不存在' } "
        "$p = Get-CimInstance Win32_Service -Filter \"Name='FrameServer'\" -EA SilentlyContinue; "
        "if ($p -and $p.ProcessId -gt 0) { "
        "$pr = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p.ProcessId) -EA SilentlyContinue; "
        "if ($pr) { '  进程启动时间: ' + $pr.CreationDate } }"
    )
    print(out.strip() or "    (无法读取)")


def check_holders() -> None:
    print("\n[6] 相机使用记录")
    out = _ps(
        "$n='HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\webcam\\NonPackaged'; "
        "if (Test-Path $n) { "
        "Get-ChildItem $n -EA SilentlyContinue | ForEach-Object { "
        "$p = Get-ItemProperty $_.PSPath -EA SilentlyContinue; "
        "$nm = $_.PSChildName -replace '#','\\'; "
        "$st = if ($p.LastUsedTimeStop -eq 0 -and $p.LastUsedTimeStart -gt 0) { '*** 正在使用 ***' } else { '已释放' }; "
        "'  ' + $nm + ' -> ' + $st } }"
    )
    print(out.strip() or "    (无记录)")


def check_integrity() -> str:
    """检查当前进程的完整性级别，返回级别名称。

    Windows 的摄像头隐私策略要求进程至少为 **Medium** 完整性级别。
    Low 完整性进程会被直接拒绝：表现为 DSHOW/MSMF 全部秒失败，
    且 ConsentStore 中没有任何访问记录（拒绝发生在隐私层之前）。
    本机已确认的成因是虚拟环境解释器继承了目录的 Low 文件完整性标签。
    父进程本身受限也会导致子进程为 Low，应在普通登录账户终端验证。
    """
    print("\n[8] 进程完整性级别 (摄像头要求 Medium 及以上)")
    level = "(未知)"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                         ctypes.POINTER(wintypes.HANDLE)]
        adv.OpenProcessToken.restype = wintypes.BOOL
        adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                            wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        adv.GetTokenInformation.restype = wintypes.BOOL
        adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
        adv.ConvertSidToStringSidW.restype = wintypes.BOOL

        class _SidAndAttr(ctypes.Structure):
            _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

        token = wintypes.HANDLE()
        if adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
            need = wintypes.DWORD(0)
            adv.GetTokenInformation(token, 25, None, 0, ctypes.byref(need))
            buf = ctypes.create_string_buffer(max(need.value, 16))
            if adv.GetTokenInformation(token, 25, buf, need.value, ctypes.byref(need)):
                sa = _SidAndAttr.from_buffer_copy(buf)
                out = wintypes.LPWSTR()
                if adv.ConvertSidToStringSidW(sa.Sid, ctypes.byref(out)):
                    names = {
                        "S-1-16-4096": "Low",
                        "S-1-16-8192": "Medium",
                        "S-1-16-12288": "High",
                        "S-1-16-16384": "System",
                        "S-1-16-0": "Untrusted",
                    }
                    level = names.get(out.value, out.value)
    except Exception as exc:  # noqa: BLE001 - 诊断工具不应因此中断
        print(f"    查询失败: {exc}")
        return level

    print(f"    级别  : {level}")
    print(f"    解释器: {sys.executable}")
    if level == "Low":
        print("    !! Low 完整性进程无法访问摄像头。")
        print("       检查解释器的文件完整性标签及启动它的父进程。")
        print("       本项目修复: 在管理员 PowerShell 中运行 tools\\repair_venv_camera.ps1，")
        print("       然后从普通登录账户的 PowerShell 使用项目 .venv 重试。")
    elif level in ("Medium", "High", "System"):
        print("    OK: 级别满足摄像头访问要求。")
    else:
        print("    注意: 未识别该级别，若摄像头仍打不开请结合上面几节判断。")
    return level


def check_uvc_params() -> None:
    """检查 UVC 驱动的 DirectShow 重定向参数。

    该参数用于记录驱动配置，需结合设备、权限及采集结果判断。
    """
    print("\n[7] UVC 驱动参数 (DirectShow 重定向)")
    out = _ps(
        "$base='HKLM:\\SYSTEM\\CurrentControlSet\\Enum\\USB'; "
        "Get-ChildItem $base -EA SilentlyContinue | ForEach-Object { "
        "$vid=$_.PSChildName; "
        "Get-ChildItem $_.PSPath -EA SilentlyContinue | ForEach-Object { "
        "$p = Join-Path $_.PSPath 'Device Parameters'; "
        "if (Test-Path $p) { "
        "$dp = Get-ItemProperty $p -EA SilentlyContinue; "
        "if ($null -ne $dp.EnableDshowRedirection) { "
        "$dn = (Get-ItemProperty $_.PSPath -EA SilentlyContinue).FriendlyName; "
        "'  ' + ($dn -replace '@.*;','') + ' -> EnableDshowRedirection=' + $dp.EnableDshowRedirection "
        "} } } }"
    )
    if out.strip():
        print(out.strip())
        print("    此值记录驱动配置。需要对照采集结果或相机事件日志来定位故障。")
    else:
        print("    (未查到该参数)")


def restart_frameserver() -> None:
    print("\n[7] 尝试重启帧服务器")
    out = _ps(
        "try { "
        "Restart-Service FrameServer -Force -ErrorAction Stop; "
        "'  已重启 FrameServer' "
        "} catch { '  重启失败: ' + $_.Exception.Message }"
    )
    print(out.strip() or "    (执行失败)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DMS 摄像头诊断")
    ap.add_argument("--max-index", type=int, default=6, help="扫描的最大索引(默认 6)")
    ap.add_argument("--restart-service", action="store_true", help="尝试重启帧服务器(需管理员)")
    args = ap.parse_args(argv)

    print("=" * 66)
    print("摄像头诊断")
    print(f"解释器: {sys.executable}")
    print(f"虚拟环境: {sys.prefix}")
    print("=" * 66)

    found = probe_opencv(args.max_index)

    check_device()
    check_privacy()
    check_frameserver()
    check_holders()
    check_uvc_params()
    level = check_integrity()
    if args.restart_service:
        restart_frameserver()

    print("\n" + "=" * 66)
    print("结论")
    print("=" * 66)
    if found is None:
        print("  未执行摄像头采集：OpenCV 无法加载。若在沙箱内运行，请在 Windows 登录账户的 PowerShell 中复测。")
        return 2
    if found:
        for f in found:
            print(f"  可用: 索引 {f['index']} / {f['backend']} / {f['size']}")
        print("\n  启动命令:")
        print(f"    .\\run.ps1 --camera {found[0]['index']}")
        print(f"    (或) .\\.venv\\Scripts\\python.exe main.py --camera {found[0]['index']}")
        return 0

    if level == "Low":
        print("  本次测试没有读到摄像头画面，原因是**进程完整性级别为 Low**。")
        print("  Windows 摄像头要求 Medium 及以上，Low 进程会被直接拒绝")
        print("  （特征是秒失败，且 ConsentStore 里没有任何访问记录）。")
        print("  请检查解释器文件标签和父进程完整性级别。")
        print("\n  在管理员 PowerShell 中修复项目解释器标签:")
        print("    powershell -ExecutionPolicy Bypass -File tools\\repair_venv_camera.ps1")
        print("  随后从普通登录账户的 PowerShell 运行 .\\run.ps1。")
        return 1

    print("  本次测试没有读到摄像头画面。请按以下顺序排查：")
    print("  1) 用 Windows 自带「相机」应用测试预览，测试后关闭它以释放摄像头。")
    print("  2) 检查「设置 > 隐私和安全性 > 相机」中的相机访问和桌面应用访问权限，")
    print("     然后关闭正在使用相机的浏览器或会议软件，在登录账户的 PowerShell 中复测。")
    print("  3) 若系统相机也无画面，检查遮挡片、相机热键和设备管理器中的驱动状态。")
    print("  4) 若系统相机有画面，依据上面的后端结果继续定位桌面采集链路。")
    print("\n  临时替代方案（功能完整，仅非实时）:")
    print("    .\\run.ps1 --video 某段视频.mp4")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
