# DMS 驾驶员状态监测系统

## 启动

在项目目录中运行：

```powershell
.\run.ps1
# 或
.\.venv\Scripts\python.exe main.py
```

`run.cmd` 可在 CMD 中启动。启动器使用本项目 `.venv`，不向全局 Python 注入项目依赖。

## 监测与校准

点击「开始监测」打开摄像头。左右方向以驾驶员自身为准，镜像仅用于预览显示。
监控默认显示全部 478 个面部点、眼部放大窗、EAR 测量点编号与阈值；可在系统设置中开关。
姿态优先使用三维面部变换矩阵，回退 PnP 时突出 6 个对应点。
相机标定后，正视前方记录一次「零位校正」，同时更新个人睁眼基线。

设置页和标定页的数值框、下拉框不会被鼠标滚轮改值；滚轮用于滚动设置页面，
参数仍可通过输入、键盘或点击箭头调整。

监控画面与分析结果按原始帧配对，低频检测只在对应推理帧绘制坐标。
检测缓存最多复用 300ms；采集到显示的结果超过 500ms 后失效，界面清除旧画面并显示未知，
恢复供帧后自动恢复监测。有效内参在启动时加载，同视场图像缩放时同步调整像素内参。

当前香烟权重：`models/cigarette_cigdet_yolo26n.pt`，已在默认配置中启用。
手机和香烟 YOLO 在 CUDA 可用时使用 GPU；人脸、手部关键点及姿态、闭眼规则使用 CPU。
日常监测不会自动训练。香烟检测需结合手嘴位置与持续时间判断，现场效果应以实际使用为准。

## 历史记录与回放

历史页按监测会话和日期组织记录，可展开录像分段；日期、异常类型、是否含录像、
会话编号、备注及文件名可组合查询。会话与事件列表分批加载；也可切换到筛选范围内的全部事件。
点击事件会打开所属会话的对应录像分段，并预留最多 3 秒前情；未录制的时段仅显示历史指标。

回放支持 0.25～4 倍速、前后 5 秒、逐帧和全屏。空格播放/暂停，左右方向键前后跳转，
逗号/句号逐帧，F 全屏，Esc 退出全屏。离开历史页会暂停回放。
四组指标曲线通过标签与下拉框按需查看；状态使用原有历史采样，不重新运行模型，
超过 1 秒没有有效采样时显示未知。外部录像仅回放，不附加其他会话的数据。

文件缺失或无法解码时会清除旧画面；可通过「重新定位文件」重新关联帧数、帧率、分辨率匹配的原录像。
支持导出完整筛选事件、当前会话全部事件和当前会话指标 CSV，不受列表分页限制。

新录像按采集时间重采样到设定录像帧率，避免 30 FPS 采集写入 20 FPS 文件造成播放变慢；
短缺帧保留前帧，超过 500ms 的中断另起分段。旧录像保持原样，并提示近似定位。
首次升级会自动为旧 SQLite 数据库创建 `.pre-history-日期时间.bak` 备份，再添加兼容字段；
备份用于恢复原始历史数据，不属于临时测试文件。

## 数据统计

统计页按「监测开始日期」筛选，与历史页一致；跨日会话整体归入开始日期。
概览显示会话时长合计、完整会话数、异常事件数及涉及异常的会话数。
「异常概览」「变化趋势」「眼部观测」按需绘制；无监测的日期以灰色区间区分，
不将缺少观测解释为正常。点击异常条形可筛选下方会话，点击「查看历史」会携带日期、类型与会话定位。

异常覆盖时长在同一会话内合并重叠区间；各类型时长可重叠。
眼部统计仅连接间隔不超过 1 秒、两端均为有效睁眼/闭眼状态的采样，
闭眼时长使用状态比例积分估算，不再相加「当前连续闭眼时长」计数。
PERCLOS 均值按有效时间加权；缺少有效观测显示「—」，有效观测下的 0% 保留为 0%。
历史未保存窗口有效性及当时阈值，PERCLOS 为采样窗口指标摘要，虚线只表示当前参考阈值，不作疲劳评级。

日期更改需点击「统计」才生效；错误时保留上次成功结果。会话表分页，统计与 CSV 导出无 200/2000 条默认截断。
统计摘要和会话导出使用已展示的统计快照；事件导出只包含快照时已有的记录，原始数据被删除时提示重新统计。
后台使用独立只读数据库连接，不修改原始历史数据或实时检测规则；隐藏页面停止重绘图表。

## 参数应用与安全停止

设置页的「应用」会将完整检测阈值快照提交给分析线程，在下一帧开始前统一更新；
界面确认「检测阈值已生效」后，闭眼计时、EAR、PERCLOS、姿态和行为状态机使用新参数。
变更判据的模块重新累计持续时间，避免把不同阈值下的观测拼成一次事件。
个人睁眼基线存在时，EAR 仍优先使用校正后的相对阈值，画面显示实际生效值。
「保存到配置文件」只保存；摄像头、模型路径/设备/输入尺寸/置信度改动在重新开始监测时生效，
模型缓存会检查配置是否一致。录像目录、分段与空间上限在下次开始录像时读取。

手机与香烟分别记录推理状态。运行异常、不可用或结果过期时，相关判断显示「未知」或「未就绪」，
不将异常空结果解释为「无」。失败模块会在后续推理中重试，成功后恢复，另一模块可继续提供有效结果。

停止或退出时显示「正在停止」，界面保持响应，期间禁止重新开始监测、录像或零位采集。
系统确认采集、推理、数据库写入和录像收尾均已结束后，才释放摄像头/模型并结束会话。
如果驱动读取或推理阻塞，会保留线程和资源并继续等待，不会用超时后的强制释放冒充停止成功。
退出时的录像保留提示会在最后一段完成并登记后出现。

## 再次训练

已保留香烟训练数据 `data/dataset`、正式预训练权重和训练入口，可从界面设置页启动训练，或执行：

```powershell
.\.venv\Scripts\python.exe train_cigarette.py doctor
.\.venv\Scripts\python.exe train_cigarette.py train --model models/yolo26n.pt --device 0 --batch 4
```

行为分类器的数据采集与训练入口为 `train_behavior.py`。数据集来源、许可和划分见
`data/dataset/provenance.json`（CigDet v1，Ali Khan，CC BY 4.0）。

## 实时性能与异常验证

在项目根目录使用项目虚拟环境运行。`check_pipeline.py` 验证队列、有效期边界、
观测中断、推理错误和视频结束。加 `--gui` 会启动真实 Qt 窗口，使用合成输入验证清屏、
恢复、关键点与检测框的帧对应关系，以及叠加绘制期间过期的帧。

```powershell
.\.venv\Scripts\python.exe -B tools/check_pipeline.py
.\.venv\Scripts\python.exe -B tools/check_pipeline.py --gui --output benchmark_runs/gui-demo
.\.venv\Scripts\python.exe -B tools/benchmark_pipeline.py --mode all --repeat 3
.\.venv\Scripts\python.exe -B tools/benchmark_pipeline.py --mode split --warmup 0 --exercise
```

替换 `$video` 为获准用于测试的本地固定帧率视频，使用同一个片段做逐帧和分频对照。
`--device` 选择 YOLO 设备，实际设备和模型哈希会写入报告。建议驾驶员视频提供至少 62 秒，
包含正常状态、闭眼或转头、遮挡及恢复。若要评估告警准确率，需要单独标注行为起止时间。

```powershell
$video = 'D:\approved\driver-cfr.mp4'
.\.venv\Scripts\python.exe -B tools/benchmark_pipeline.py --scenario replay --video $video --mode all --device cpu --seconds 60 --repeat 3
.\.venv\Scripts\python.exe -B tools/benchmark_pipeline.py --scenario replay --video $video --mode all --device cuda --seconds 60 --repeat 3
```

基准输出位于 `benchmark_runs`，包含实际配置、输入哈希、按帧对齐的时序 CSV、
资源采样和失败明细。命令默认关闭摄像头与录像，基准只读本地模型和视频。Qt 验证使用独立数据库。
报告的“取数 FPS”统计 `poll_result` 消费的唯一帧，Qt 用例另记录实际处理过的绘制事件。
A 组还记录截止时未读的计划帧，避免把串行落后误判为低延迟。

## 文件用途

- `.venv`：项目运行环境；标准 venv 仍依赖创建它的基础 Python 运行时。
- `dms`、`main.py`、`run.*`：系统源码与启动入口。
- `config/default.yaml`：当前配置。
- `models`：运行与再次训练所需模型。
- `data/calibration.json`、`data/zero_pose.json`：实际校准数据。
- `data/dms.sqlite3`、`data/recordings`、`data/exports`：实际监控历史、录像和导出。
- `data/dataset`：再次训练和评估所用数据。
- `data/ultralytics`：训练组件配置和字体。

旧的临时验证文件、下载缓存和重复训练产物已清理。可复现的专项工具位于 `tools`，其输出位于 `benchmark_runs`。
运行产生的日志、缓存和新训练输出会按需重新生成。

## 环境维护

重新安装依赖：`powershell -ExecutionPolicy Bypass -File setup_env.ps1`。
相机诊断：`.\run.ps1 tools\diag_camera.py --max-index 1`。
若重建环境后解释器继承 Low 完整性标签，在管理员 PowerShell 运行一次：
`powershell -ExecutionPolicy Bypass -File tools\repair_venv_camera.ps1`，之后以普通用户启动。

业务数据清理工具：`tools/cleanup_data.py`，先加 `--dry-run` 预览，避免删除需要保留的记录。
