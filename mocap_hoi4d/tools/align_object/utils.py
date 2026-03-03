from __future__ import annotations

import cv2
import numpy as np


def draw_text_on_image(
    image: np.ndarray,
    text: str | list[str],
    org: tuple[int, int] = (12, 28),
    font_scale: float = 0.7,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    line_spacing: int = 6,
    with_bg: bool = True,
    bg_color: tuple[int, int, int] = (0, 0, 0),
    bg_alpha: float = 0.5,
) -> np.ndarray:
    """在图像上绘制文本并返回新图像（不修改输入）。

    Args:
        image: HxWx3 uint8 图像。
        text: 单行字符串或多行字符串列表。
        org: 第一行文本基线起点 (x, y)。
        font_scale: OpenCV 字体大小。
        color: 文本颜色 (B, G, R)。
        thickness: 文本线宽。
        line_spacing: 行间距（像素）。
        with_bg: 是否绘制半透明背景框。
        bg_color: 背景框颜色 (B, G, R)。
        bg_alpha: 背景框透明度，范围 [0, 1]。
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image 需为 HxWx3，实际: {tuple(image.shape)}")

    lines = [text] if isinstance(text, str) else list(text)
    if len(lines) == 0:
        return image.copy()

    out = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_w = max((s[0] for s in sizes), default=0)
    line_h = max((s[1] for s in sizes), default=0)
    block_h = len(lines) * line_h + (len(lines) - 1) * line_spacing

    x0, y0 = int(org[0]), int(org[1])

    if with_bg and max_w > 0 and block_h > 0:
        pad = 8
        top = max(0, y0 - line_h - pad)
        left = max(0, x0 - pad)
        bottom = min(out.shape[0], y0 - line_h + block_h + pad)
        right = min(out.shape[1], x0 + max_w + pad)

        if bottom > top and right > left:
            overlay = out.copy()
            cv2.rectangle(overlay, (left, top), (right, bottom), bg_color, thickness=-1)
            out = cv2.addWeighted(overlay, float(np.clip(bg_alpha, 0.0, 1.0)), out, 1.0 - float(np.clip(bg_alpha, 0.0, 1.0)), 0)

    y = y0
    for line in lines:
        cv2.putText(out, line, (x0, y), font, font_scale, color, thickness, lineType=cv2.LINE_AA)
        y += line_h + line_spacing

    return out
