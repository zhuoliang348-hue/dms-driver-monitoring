"""DMS —— 驾驶员状态监测系统(实验性原型)。

模块划分
--------
core        数据类型、时间戳、有界队列、通用工具
capture     摄像头/视频文件采集
calib       相机内参标定与零位校正
perception  视觉感知: 人脸/手部关键点、头部姿态、眼部指标、目标检测
behavior    行为识别与时序决策(FSM)
storage     SQLite、录像、CSV 导出
ui          PySide6 界面
app         线程编排与控制器
training    香烟自定义模型训练工具链
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
