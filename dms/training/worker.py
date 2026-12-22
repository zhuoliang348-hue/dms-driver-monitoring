"""后台训练子进程入口。

由 :class:`dms.training.job.TrainingManager` 以
``python -m dms.training.worker --cfg <json> --log <log>`` 启动。

职责
----
1. 读取 JSON 配置 -> :class:`dms.training.train.TrainConfig`；
2. 调用 ``train()``，把每个 epoch 的进度以 ``@@EPOCH n/total`` 写到**管道**；
3. 训练结束写 ``@@RESULT {json}``；异常写 ``@@ERROR 消息``；
4. ultralytics 的大量普通输出**重定向到日志文件**，避免污染管道与内存。

这样主进程只需逐行读管道，就能拿到干净的进度与结果，而完整日志仍可在界面查看。
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def _emit(line: str) -> None:
    """写一行结构化标记到真实 stdout(管道)，并立即刷新。"""
    sys.__stdout__.write(line + "\n")
    sys.__stdout__.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DMS 后台训练 worker")
    ap.add_argument("--cfg", required=True, help="TrainConfig 的 JSON 文件")
    ap.add_argument("--log", required=True, help="完整日志输出文件")
    args = ap.parse_args(argv)

    cfg_path = Path(args.cfg)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # 先准备 ultralytics 配置目录/字体，再导入训练模块（train 内部也会调用，幂等）
        from dms.training.env import prepare_ultralytics_env

        prepare_ultralytics_env()
        from dms.training.train import TrainConfig, train
    except Exception as exc:  # noqa: BLE001
        _emit(f"@@ERROR 导入训练模块失败: {exc}")
        return 2

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        _emit(f"@@ERROR 读取配置失败: {exc}")
        return 2

    # 只保留 TrainConfig 认识的字段，避免旧配置里多余键导致 TypeError
    valid = {f for f in TrainConfig.__dataclass_fields__}
    unknown = sorted(set(raw) - valid)
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in valid})
    total = int(cfg.epochs)

    log_fh = open(log_path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115
    real_stdout, real_stderr = sys.stdout, sys.stderr
    sys.stdout = log_fh
    sys.stderr = log_fh

    if unknown:
        log_fh.write(f"[worker] 忽略未知配置项: {unknown}\n")

    def on_epoch(epoch: int, epochs: int) -> None:
        _emit(f"@@EPOCH {int(epoch)}/{int(epochs)}")

    try:
        result = train(cfg, on_epoch=on_epoch)
    except Exception as exc:  # noqa: BLE001
        log_fh.write(traceback.format_exc())
        log_fh.flush()
        sys.stdout, sys.stderr = real_stdout, real_stderr
        _emit(f"@@ERROR {type(exc).__name__}: {exc}")
        log_fh.close()
        return 1

    log_fh.flush()
    sys.stdout, sys.stderr = real_stdout, real_stderr

    # 结果里可能含不可序列化对象，逐项过滤
    safe: dict = {}
    for k, v in (result or {}).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            safe[k] = v
    safe["epochs"] = total
    _emit("@@RESULT " + json.dumps(safe, ensure_ascii=False))
    log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
