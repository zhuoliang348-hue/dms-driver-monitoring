"""画面叠加绘制：检测框、关键点、头部坐标轴、状态文字。

在 GUI 线程里用 OpenCV 画(几十个图元，开销可忽略)，再转成 QImage 显示。
录制时保存的是**原始画面**，叠加层只用于实时预览与回放。
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import replace

from ..core.types import Box, EyeState, FaceInfo, FrameAnalysis, HeadPose, PhoneState, SmokingState
from ..perception.face import RIGHT_EYE, LEFT_EYE
from ..perception.headpose import LANDMARK_IDS

# BGR 颜色
C_BOX = (247, 129, 47)        # 手机/目标框 (BGR)
C_CIG = (85, 85, 240)
C_FACE = (80, 200, 120)
C_EYE = (211, 211, 57)
C_AXIS_LEN = 0.13

# MediaPipe 人脸轮廓(稀疏采样，避免画 478 个点太乱)
_CONTOUR = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
_EYE_L = [362, 385, 387, 263, 373, 380]
_EYE_R = [33, 160, 158, 133, 153, 144]
_BROW_L = [276, 283, 282, 295, 285]
_BROW_R = [46, 53, 52, 65, 55]
_MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

# 轮廓点集合(画全量关键点时用不同颜色区分)
_CONTOUR_SET = frozenset(_CONTOUR) | frozenset(_MOUTH)


def _pt(lm: np.ndarray, i: int, w: int, h: int) -> tuple[int, int]:
    return int(lm[i][0] * w), int(lm[i][1] * h)


def draw_face(img: np.ndarray, face: FaceInfo, show_landmarks: bool = True, show_eyes: bool = True) -> None:
    h, w = img.shape[:2]
    lm = face.landmarks
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    # 人脸框用圆角细线
    cv2.rectangle(img, (x1, y1), (x2, y2), C_FACE, 1, cv2.LINE_AA)

    if show_landmarks:
        for i in range(0, len(_CONTOUR) - 1):
            cv2.line(img, _pt(lm, _CONTOUR[i], w, h), _pt(lm, _CONTOUR[i + 1], w, h), C_FACE, 1, cv2.LINE_AA)
        for i in range(0, len(_MOUTH) - 1):
            cv2.line(img, _pt(lm, _MOUTH[i], w, h), _pt(lm, _MOUTH[i + 1], w, h), (200, 160, 120), 1, cv2.LINE_AA)
        for brow in (_BROW_L, _BROW_R):
            for i in range(len(brow) - 1):
                cv2.line(img, _pt(lm, brow[i], w, h), _pt(lm, brow[i + 1], w, h), C_FACE, 1, cv2.LINE_AA)

    if show_eyes:
        color = (60, 60, 240) if face.eye_state is EyeState.CLOSED else C_EYE
        for idx in (_EYE_L, _EYE_R):
            pts = np.array([_pt(lm, i, w, h) for i in idx], np.int32)
            cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)


def draw_boxes(img: np.ndarray, boxes: list[Box]) -> None:
    h, w = img.shape[:2]
    for b in boxes:
        is_cig = b.label in ("cigarette", "smoke")
        color = C_CIG if is_cig else C_BOX
        p1 = (int(b.x1), int(b.y1))
        p2 = (int(b.x2), int(b.y2))
        cv2.rectangle(img, p1, p2, color, 2, cv2.LINE_AA)
        text = f"{b.label} {b.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, p1[1] - 4)
        cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty + 2), color, -1)
        cv2.putText(img, text, (p1[0] + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def draw_hands(img: np.ndarray, hands: list) -> None:
    h, w = img.shape[:2]
    for hd in hands:
        pts = [(int(x * w), int(y * h)) for x, y in hd.landmarks]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                     (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                     (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)):
            cv2.line(img, pts[a], pts[b], (200, 120, 255), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 2, (255, 180, 220), -1, cv2.LINE_AA)


def draw_axis(img: np.ndarray, pose: HeadPose, K: np.ndarray, dist: np.ndarray, length: float = 0.12) -> None:
    """画头部坐标系。"""
    if pose is None or pose.rvec is None or pose.tvec is None:
        return
    try:
        cv2.drawFrameAxes(img, K, dist, pose.rvec, pose.tvec, length, 2)
    except cv2.error:
        pass


def draw_status_strip(img: np.ndarray, fa: FrameAnalysis, warnings: list[str] | None = None) -> None:
    """左上角状态条：一眼看到当前判定。"""
    h, w = img.shape[:2]
    lines: list[tuple[str, tuple[int, int, int]]] = []

    if fa.pose is not None and fa.pose.valid:
        lines.append(
            (f"Yaw {fa.pose.yaw:+.0f}  Pitch {fa.pose.pitch:+.0f}  Roll {fa.pose.roll:+.0f}", (235, 235, 235))
        )
    else:
        lines.append(("Pose unavailable", (120, 120, 240)))

    eye_txt = {"open": "OPEN", "closed": "CLOSED", "unknown": "UNKNOWN"}.get(fa.eye_state.value, "-")
    eye_col = {"open": (140, 220, 140), "closed": (90, 90, 250), "unknown": (150, 150, 150)}.get(
        fa.eye_state.value, (200, 200, 200)
    )
    lines.append((f"Eyes {eye_txt}  EAR {fa.ear:.2f}  PERCLOS {fa.perclos * 100:.0f}%", eye_col))

    if warnings:
        lines.extend([(t, (120, 180, 250)) for t in warnings])

    pad = 8
    y = pad + 16
    for text, color in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(img, (pad - 4, y - th - 4), (pad + tw + 6, y + 4), (25, 28, 33), -1)
        cv2.putText(img, text, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        y += th + 12


def draw_all_landmarks(img: np.ndarray, landmarks, radius: int = 1) -> None:
    """把全部 478 个关键点画成小圆点。

    用途：直观确认人脸关键点是否稳定、是否跟得住。点很小(半径 1px)，
    不会盖住画面内容；如需更清楚可调 ``radius``。
    """
    if landmarks is None:
        return
    h, w = img.shape[:2]
    lm = np.asarray(landmarks)
    if lm.ndim != 2 or lm.shape[1] < 2:
        return
    n = min(len(lm), 478)
    for i in range(n):
        if not np.isfinite(lm[i, :2]).all():
            continue
        x, y = int(lm[i, 0] * w), int(lm[i, 1] * h)
        if 0 <= x < w and 0 <= y < h:
            # 轮廓点用青色，其余用浅绿，便于区分
            color = C_FACE if i in _CONTOUR_SET else (170, 235, 170)
            cv2.circle(img, (x, y), radius, color, -1, cv2.LINE_AA)


def prepare_preview(img: np.ndarray, fa: FrameAnalysis, mirror: bool = False) -> tuple[np.ndarray, FrameAnalysis]:
    """Mirror only the preview geometry. Never change inference, states or stored data."""
    if not mirror:
        return img.copy(), fa
    w = img.shape[1]
    def points(lm):
        mirrored = np.array(lm, copy=True)
        mirrored[:, 0] = (w - 1) / w - mirrored[:, 0]
        return mirrored
    def bbox(b):
        x1, y1, x2, y2 = b
        return (w - 1 - x2, y1, w - 1 - x1, y2)
    face = replace(fa.face, landmarks=points(fa.face.landmarks), bbox=bbox(fa.face.bbox)) if fa.face else None
    hands = [replace(hand, landmarks=points(hand.landmarks)) for hand in fa.hands]
    objects = replace(fa.objects, boxes=[replace(b, x1=w-1-b.x2, x2=w-1-b.x1) for b in fa.objects.boxes]) if fa.objects else None
    # OpenCV rvec/tvec are in the original camera coordinates, not mirrored coordinates.
    pose = replace(fa.pose, rvec=None, tvec=None) if fa.pose else None
    return cv2.flip(img, 1), replace(fa, face=face, hands=hands, objects=objects, pose=pose)


def draw_decision_points(img: np.ndarray, fa: FrameAnalysis, eye_thresholds=None, reference_img=None) -> None:
    """Show exactly the 12 EAR points and the actual pose method; no invented 6-point attribution."""
    if fa.face is None:
        return
    face = fa.face
    lm = face.landmarks
    h, w = img.shape[:2]
    if len(lm) <= max(*RIGHT_EYE, *LEFT_EYE, *LANDMARK_IDS):
        return
    color = (65, 65, 255) if fa.eye_state is EyeState.CLOSED else C_EYE
    eye_crops = []
    for eye in (LEFT_EYE, RIGHT_EYE):
        pts = np.array([_pt(lm, i, w, h) for i in eye])
        x1, y1 = np.maximum(pts.min(axis=0) - (12, 12), (0, 0))
        x2, y2 = np.minimum(pts.max(axis=0) + (13, 13), (w, h))
        if x2 > x1 and y2 > y1:
            reference = reference_img if reference_img is not None else img
            eye_crops.append((eye, reference[y1:y2, x1:x2].copy(), pts - (x1, y1)))
    for eye in (RIGHT_EYE, LEFT_EYE):
        pts = [_pt(lm, i, w, h) for i in eye]
        # EAR = (distance(1,5) + distance(2,4)) / (2 * distance(0,3)).
        for a, b in ((0, 3), (1, 5), (2, 4)):
            cv2.line(img, pts[a], pts[b], color, 1, cv2.LINE_AA)
        for idx, pt in zip(eye, pts):
            cv2.circle(img, pt, 3, color, -1, cv2.LINE_AA)
            cv2.putText(img, str(idx), (pt[0] + 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, .32, color, 1, cv2.LINE_AA)
    # Enlarge the eye measurements so IDs remain readable when the full image is scaled down.
    pane_w, pane_h = min(230, w // 3), min(100, h // 5)
    if pane_w >= 120 and pane_h >= 65:
        for j, (eye, crop, pts) in enumerate(eye_crops):
            pane = cv2.resize(crop, (pane_w, pane_h), interpolation=cv2.INTER_LINEAR)
            scaled = np.rint(pts * (pane_w / crop.shape[1], pane_h / crop.shape[0])).astype(int)
            for a, b in ((0, 3), (1, 5), (2, 4)):
                cv2.line(pane, tuple(scaled[a]), tuple(scaled[b]), color, 1, cv2.LINE_AA)
            for idx, p in zip(eye, scaled):
                cv2.drawMarker(pane, tuple(p), color, cv2.MARKER_CROSS, 7, 1)
                # Offset lower-lid labels downward to separate them from the upper lid.
                dy = 15 if idx in (eye[4], eye[5]) else -7
                cv2.putText(pane, str(idx), (int(p[0]) - 8, int(p[1]) + dy), cv2.FONT_HERSHEY_SIMPLEX, .40, color, 1, cv2.LINE_AA)
            cv2.rectangle(pane, (0, 0), (pane_w-1, pane_h-1), color, 1)
            cv2.putText(pane, 'Driver ' + ('LEFT eye' if j == 0 else 'RIGHT eye'), (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
            x, y = w - pane_w - 8, h - 74 - (2-j) * (pane_h+6)
            if y >= 0:
                img[y:y+pane_h, x:x+pane_w] = pane
    pose = fa.raw_pose or fa.pose
    method = pose.method if pose else ""
    if method == "solvepnp":
        for idx in LANDMARK_IDS:
            pt = _pt(lm, idx, w, h)
            cv2.circle(img, pt, 4, (0, 170, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f'P{idx}', (pt[0] + 5, pt[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 170, 255), 1, cv2.LINE_AA)
    pose_label = {'mediapipe_transform': 'MediaPipe 3D transform', 'solvepnp': '6-point solvePnP'}.get(method, 'unavailable')
    lines = [f'Face: {len(lm)} points | Pose: ' + pose_label,
             f'EAR L={face.ear_left:.3f} R={face.ear_right:.3f} mean={fa.ear:.3f}']
    if eye_thresholds:
        lines.append(f'EAR close < {eye_thresholds[0]:.3f} | open >= {eye_thresholds[1]:.3f}')
    for j, text in enumerate(lines):
        y = h - 12 - (len(lines) - j - 1) * 20
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (220, 245, 245), 1, cv2.LINE_AA)


def draw_fps(img: np.ndarray, capture_fps: float, analyze_fps: float) -> None:
    """在画面右上角显示采集/分析帧率。"""
    text = f"Capture {capture_fps:4.1f} fps | Analyze {analyze_fps:4.1f} fps"
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x2, y1 = w - 8, 8
    x1, y2 = x2 - tw - 12, y1 + th + 12
    cv2.rectangle(img, (x1, y1), (x2, y2), (25, 28, 33), -1)
    cv2.putText(img, text, (x1 + 6, y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (120, 220, 120), 1, cv2.LINE_AA)


def annotate(
    img: np.ndarray,
    fa: FrameAnalysis,
    K: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    show_landmarks: bool = True,
    show_boxes: bool = True,
    show_axis: bool = True,
    show_hands: bool = True,
    warnings: list[str] | None = None,
    all_landmarks: bool = True,
    fps: tuple[float, float] | None = None,
    show_decision_points: bool = True,
    eye_thresholds: tuple[float, float] | None = None,
) -> np.ndarray:
    """把一帧的所有叠加信息画上去(返回同一数组，原地修改)。"""
    reference = img.copy() if show_decision_points and fa.face is not None else None
    if show_landmarks and fa.face is not None:
        draw_face(img, fa.face, show_landmarks=not all_landmarks, show_eyes=not all_landmarks)
    if all_landmarks and fa.face is not None:
        draw_all_landmarks(img, fa.face.landmarks, radius=2 if img.shape[1] >= 1000 else 1)
    if show_decision_points:
        draw_decision_points(img, fa, eye_thresholds, reference)
    if show_boxes and fa.objects is not None and fa.objects.boxes:
        draw_boxes(img, fa.objects.boxes)
    if show_hands:
        hands = getattr(fa, "hands", None)
        if hands:
            draw_hands(img, hands)
    if show_axis and fa.pose is not None and K is not None and dist is not None:
        draw_axis(img, fa.pose, K, dist)
    draw_status_strip(img, fa, warnings)
    if fps is not None:
        draw_fps(img, fps[0], fps[1])
    return img


__all__ = [
    "annotate",
    "draw_all_landmarks",
    "draw_axis",
    "draw_boxes",
    "draw_face",
    "draw_fps",
    "draw_hands",
    "draw_status_strip",
]
