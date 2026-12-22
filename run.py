"""用项目的 .venv 执行 GUI 或诊断脚本。"""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / "Scripts" / "python.exe"


def _resolve_script(arg: str) -> Path | None:
    if arg.startswith("-"):
        return None
    path = Path(arg)
    if path.suffix.lower() != ".py":
        return None
    for candidate in (ROOT / path, path):
        if candidate.is_file():
            return candidate.resolve()
    return None


def main(argv: list[str]) -> int:
    if Path(sys.prefix).resolve() != VENV.resolve():
        if not VENV_PYTHON.is_file():
            print(f"找不到项目的虚拟环境解释器：{VENV_PYTHON}\n请先运行 setup_env.ps1。", file=sys.stderr)
            return 1
        return subprocess.run(
            [str(VENV_PYTHON), "-E", "-s", str(Path(__file__).resolve()), *argv],
            check=False,
        ).returncode

    if argv and argv[0] in ("--where", "--describe"):
        print(f"解释器: {sys.executable}\n虚拟环境: {sys.prefix}\n基础 Python: {sys.base_prefix}")
        return 0

    script = _resolve_script(argv[0]) if argv else None
    sys.argv = [str(script or ROOT / "main.py"), *(argv[1:] if script else argv)]
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130)
