"""界面主题：深色专业风格 + 统一颜色常量。"""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase

# ---- 颜色 ----
BG = "#0d1117"
BG_ALT = "#11161d"
PANEL = "#161b22"
PANEL_ALT = "#1b222c"
BORDER = "#242c38"
TEXT = "#e6edf3"
TEXT_DIM = "#8b949e"
ACCENT = "#2f81f7"
ACCENT_DIM = "#1f4d8f"
OK = "#3fb950"
WARN = "#d29922"
BAD = "#f85149"
INFO = "#58a6ff"
PURPLE = "#bc8cff"
CYAN = "#39d3d3"
PINK = "#f778ba"

# 曲线配色
C_YAW = "#58a6ff"
C_PITCH = "#3fb950"
C_ROLL = "#d29922"
C_EAR = "#39d3d3"
C_PERCLOS = "#f85149"
C_STATE = "#bc8cff"
C_SCORE = "#f778ba"

QSS = f"""
* {{ outline: none; }}
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog {{ background-color: {BG}; }}

/* ---------- 侧边导航 ---------- */
#Sidebar {{
    background-color: {BG_ALT};
    border-right: 1px solid {BORDER};
}}
#BrandTitle {{
    color: {TEXT};
    font-size: 17px;
    font-weight: 600;
    padding: 18px 16px 2px 16px;
}}
#BrandSub {{
    color: {TEXT_DIM};
    font-size: 11px;
    padding: 0 16px 14px 16px;
}}
QPushButton#NavButton {{
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    color: {TEXT_DIM};
    text-align: left;
    padding: 11px 16px;
    font-size: 13.5px;
    border-radius: 0;
}}
QPushButton#NavButton:hover {{
    background-color: {PANEL};
    color: {TEXT};
}}
QPushButton#NavButton:checked {{
    background-color: {PANEL};
    border-left: 3px solid {ACCENT};
    color: {TEXT};
    font-weight: 600;
}}

/* ---------- 卡片 ---------- */
#Card {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
#CardTitle {{
    color: {TEXT_DIM};
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}
#CardValue {{
    color: {TEXT};
    font-size: 21px;
    font-weight: 600;
}}
#CardSub {{
    color: {TEXT_DIM};
    font-size: 11px;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background-color: {PANEL_ALT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 7px 14px;
    color: {TEXT};
}}
QPushButton:hover {{ background-color: #232c38; border-color: #33404f; }}
QPushButton:pressed {{ background-color: #1a222c; }}
QPushButton:disabled {{ color: #5a6472; background-color: #141a22; border-color: #1e252f; }}
QPushButton#Primary {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#Primary:hover {{ background-color: #4a92f8; }}
QPushButton#Primary:disabled {{ background-color: {ACCENT_DIM}; border-color: {ACCENT_DIM}; color: #9fb4cc; }}
QPushButton#Danger {{
    background-color: #b62324;
    border: 1px solid #d33;
    color: #fff;
    font-weight: 600;
}}
QPushButton#Danger:hover {{ background-color: #cf2f30; }}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid {BORDER};
}}

/* ---------- 输入控件 ---------- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QDateEdit, QTimeEdit {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: {ACCENT};
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{ border-color: #33404f; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_DIM};
    color: {TEXT};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background-color: {PANEL_ALT}; border: none; width: 14px;
}}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px;
    border: 1px solid #3a4553; border-radius: 4px;
    background-color: {PANEL};
}}
QCheckBox::indicator:checked {{ background-color: {ACCENT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{
    height: 4px; background: {BORDER}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT}; width: 13px; margin: -5px 0; border-radius: 6px;
}}
QSlider::sub-page:horizontal {{ background: {ACCENT_DIM}; border-radius: 2px; }}

/* ---------- 表格 ---------- */
QTableWidget, QTreeWidget, QListWidget {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    gridline-color: {BORDER};
    selection-background-color: {ACCENT_DIM};
    alternate-background-color: {BG_ALT};
}}
QTableWidget::item, QListWidget::item {{ padding: 5px 6px; }}
QHeaderView::section {{
    background-color: {PANEL_ALT};
    color: {TEXT_DIM};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 6px;
    font-weight: 600;
    font-size: 11.5px;
}}
QTableCornerButton::section {{ background-color: {PANEL_ALT}; border: none; }}

/* ---------- 分组框 ---------- */
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 10px;
    font-weight: 600;
    color: {TEXT};
    background-color: {PANEL};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {TEXT_DIM};
    font-size: 12px;
}}

/* ---------- 滚动条 ---------- */
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #2c3542; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #3a4553; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; }}
QScrollBar::handle:horizontal {{ background: #2c3542; border-radius: 4px; min-width: 28px; }}

/* ---------- 其他 ---------- */
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 8px; background: {PANEL}; }}
QTabBar::tab {{
    background: transparent; color: {TEXT_DIM};
    padding: 7px 16px; border: none; margin-right: 2px;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QToolTip {{
    background-color: {PANEL_ALT}; color: {TEXT};
    border: 1px solid {BORDER}; padding: 4px;
}}
QSplitter::handle {{ background-color: {BORDER}; }}
QLabel#SectionTitle {{ color: {TEXT}; font-size: 15px; font-weight: 600; }}
QLabel#Hint {{ color: {TEXT_DIM}; font-size: 11.5px; }}
QLabel#Badge {{
    background-color: {PANEL_ALT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 2px 9px; color: {TEXT_DIM}; font-size: 11px;
}}
QProgressBar {{
    background-color: {PANEL_ALT}; border: 1px solid {BORDER};
    border-radius: 4px; text-align: center; color: {TEXT_DIM}; font-size: 10px;
}}
QProgressBar::chunk {{ background-color: {ACCENT}; border-radius: 3px; }}
"""


def apply_theme(app) -> None:
    """应用全局样式与字体。"""
    app.setStyleSheet(QSS)
    # 优先使用系统中文字体，保证中文不出现方块
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"):
        if name in QFontDatabase.families():
            f = QFont(name, 9)
            app.setFont(f)
            break


def color_for_level(level: str) -> str:
    return {"ok": OK, "warn": WARN, "bad": BAD, "info": INFO, "dim": TEXT_DIM}.get(level, TEXT)


__all__ = ["apply_theme", "QSS", "color_for_level"]
