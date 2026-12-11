"""
weapon_overlap.py — Thuật toán giao thoa mặt nạ Người–Vũ Khí (tối ưu vùng crop).

Quy trình 4 bước:
  1) Tách danh sách detection thành tập Person (P) và Weapon (W).
  2) Lọc nhanh: BBox(P_i) có giao BBox(W_j) không? (tránh tính mask nặng).
  3) Cắt riêng vùng ROI quanh BBox vũ khí (+ đệm kernel_size) từ mask cỡ nhỏ (160×160),
     resize đúng miếng crop đó về tọa độ ảnh gốc → dilate mask người → bitwise_and + countNonZero.
     Giữ nguyên 100% đơn vị pixel ảnh gốc nhưng nhẹ hơn 20–40 lần so với resize cả khung hình.
  4) Nếu overlap đạt ngưỡng → xác nhận vũ khí đang được cầm → kích hoạt alarm.

Đầu ra: CHỈ trả về danh sách vũ khí (bỏ người), đảm bảo UI chỉ nhận được
đối tượng vũ khí cần cảnh báo.
"""
import logging
import math
import threading
import time

import cv2
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)

_KERNEL_CACHE = {}


def _get_kernel(kernel_size: int) -> np.ndarray:
    k = max(1, int(kernel_size))
    kern = _KERNEL_CACHE.get(k)
    if kern is None:
        kern = np.ones((k, k), np.uint8)
        _KERNEL_CACHE[k] = kern
    return kern


def _to_binary_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "f":
        return (arr > 0.5).astype(np.uint8)
    return (arr > 0).astype(np.uint8)


def _bbox_intersects(a, b) -> bool:
    """Kiểm tra nhanh 2 bounding box có giao nhau không (toạ độ x1,y1,x2,y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if ax1 >= bx2 or bx1 >= ax2:
        return False
    if ay1 >= by2 or by1 >= ay2:
        return False
    return True


def _compute_mask_overlap(person_mask, weapon_mask, kernel_size: int,
                          w_bbox=None, frame_shape=None) -> tuple:
    """
    Tính diện tích giao thoa giữa mask người (đã dilate) và mask vũ khí.

    Hỗ trợ cả 2 chế độ:
      - Mask cỡ nhỏ (vd 160×160) kèm w_bbox + frame_shape=(orig_h, orig_w):
        chỉ resize & dilate trên vùng crop quanh vũ khí (+ lề kernel_size).
      - Mask full-res (tương thích ngược): cắt vùng crop trực tiếp nếu có w_bbox,
        hoặc tính toàn khung nếu gọi không truyền w_bbox.

    Returns: (overlap_pixels, overlap_ratio)
    """
    if person_mask is None or weapon_mask is None:
        return 0, 0.0

    # Đảm bảo 2 mask cùng kích thước đầu vào
    if person_mask.shape != weapon_mask.shape:
        weapon_mask = cv2.resize(
            weapon_mask, (person_mask.shape[1], person_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    mh, mw = person_mask.shape[:2]
    kernel = _get_kernel(kernel_size)

    if w_bbox is not None and frame_shape is not None:
        orig_h, orig_w = int(frame_shape[0]), int(frame_shape[1])
        if orig_h > 0 and orig_w > 0:
            wx1, wy1, wx2, wy2 = w_bbox
            pad = max(int(kernel_size), 4)
            rx1 = max(0, int(wx1) - pad)
            ry1 = max(0, int(wy1) - pad)
            rx2 = min(orig_w, int(wx2) + pad)
            ry2 = min(orig_h, int(wy2) + pad)
            if rx2 <= rx1 or ry2 <= ry1:
                return 0, 0.0

            if (mh, mw) == (orig_h, orig_w):
                p_bin = _to_binary_uint8(person_mask[ry1:ry2, rx1:rx2])
                w_bin = _to_binary_uint8(weapon_mask[ry1:ry2, rx1:rx2])
            else:
                # Ánh xạ vùng crop sang tọa độ mask cỡ nhỏ (160×160) rồi chỉ resize miếng crop này
                sx = mw / float(orig_w)
                sy = mh / float(orig_h)
                mx1 = max(0, int(math.floor(rx1 * sx)))
                my1 = max(0, int(math.floor(ry1 * sy)))
                mx2 = min(mw, max(mx1 + 1, int(math.ceil(rx2 * sx))))
                my2 = min(mh, max(my1 + 1, int(math.ceil(ry2 * sy))))

                tx1 = int(round(mx1 / sx))
                ty1 = int(round(my1 / sy))
                tx2 = min(orig_w, max(tx1 + 1, int(round(mx2 / sx))))
                ty2 = min(orig_h, max(ty1 + 1, int(round(my2 / sy))))
                tw = max(1, tx2 - tx1)
                th = max(1, ty2 - ty1)

                p_sub = cv2.resize(
                    np.asarray(person_mask[my1:my2, mx1:mx2], dtype=np.float32),
                    (tw, th), interpolation=cv2.INTER_LINEAR,
                )
                w_sub = cv2.resize(
                    np.asarray(weapon_mask[my1:my2, mx1:mx2], dtype=np.float32),
                    (tw, th), interpolation=cv2.INTER_LINEAR,
                )
                p_bin = (p_sub > 0.5).astype(np.uint8)
                w_bin = (w_sub > 0.5).astype(np.uint8)

            weapon_area = int(cv2.countNonZero(w_bin))
            if weapon_area <= 0:
                return 0, 0.0

            person_dilated = cv2.dilate(p_bin, kernel, iterations=1)
            overlap_pixels = int(cv2.countNonZero(cv2.bitwise_and(person_dilated, w_bin)))
            return overlap_pixels, overlap_pixels / weapon_area

    # Fallback tương thích ngược (khi không truyền w_bbox / frame_shape)
    p_bin = _to_binary_uint8(person_mask)
    w_bin = _to_binary_uint8(weapon_mask)
    weapon_area = int(cv2.countNonZero(w_bin))
    if weapon_area <= 0:
        return 0, 0.0
    person_dilated = cv2.dilate(p_bin, kernel, iterations=1)
    overlap_pixels = int(cv2.countNonZero(cv2.bitwise_and(person_dilated, w_bin)))
    return overlap_pixels, overlap_pixels / weapon_area


class WeaponOverlapDetector:
    """
    Phát hiện vũ khí đang được người cầm dựa trên giao thoa segmentation mask.

    Đầu ra chỉ chứa danh sách VŨ KHÍ — class Người chỉ dùng nội bộ.
    """

    def __init__(self):
        self._cooldowns = {}          # stream_id → last_alarm_monotonic
        self._cooldown_lock = threading.Lock()

    def evaluate(self, detections: list, stream_id: str) -> tuple:
        """
        Đánh giá danh sách detections (bbox + mask) của một frame.

        Returns:
            (confirmed_weapons, should_alarm)
        """
        person_ids = set(settings.PERSON_CLASS_IDS)
        weapon_ids = set(settings.WEAPON_CLASS_IDS)

        persons = [d for d in detections if d["class_id"] in person_ids]
        weapons = [d for d in detections if d["class_id"] in weapon_ids]

        if not persons or not weapons:
            return [], False

        kernel_size = settings.DILATION_KERNEL_SIZE
        min_pixels = settings.MIN_OVERLAP_PIXELS
        min_ratio = settings.MIN_OVERLAP_RATIO

        confirmed = []
        for w in weapons:
            w_bbox = (w["x1"], w["y1"], w["x2"], w["y2"])
            frame_shape = w.get("frame_shape")
            for p in persons:
                p_bbox = (p["x1"], p["y1"], p["x2"], p["y2"])

                # Bước 2: Lọc nhanh BBox
                if not _bbox_intersects(p_bbox, w_bbox):
                    continue

                # Bước 3: Mask overlap trên vùng crop quanh vũ khí
                overlap_px, overlap_ratio = _compute_mask_overlap(
                    p["mask"], w["mask"], kernel_size,
                    w_bbox=w_bbox, frame_shape=frame_shape,
                )

                if overlap_px >= min_pixels and overlap_ratio >= min_ratio:
                    confirmed.append({
                        **w,
                        "held_by_person": True,
                        "overlap_pixels": overlap_px,
                        "overlap_ratio": round(overlap_ratio, 4),
                    })
                    logger.info(
                        "[%s] 🔫 Vũ khí xác nhận: class=%s conf=%.2f "
                        "overlap=%dpx (%.1f%%)",
                        stream_id, w["class_name"], w["confidence"],
                        overlap_px, overlap_ratio * 100)
                    break  # 1 vũ khí chỉ cần match 1 người

        if not confirmed:
            return [], False

        # Bước 4: Kiểm tra cooldown
        should_alarm = self._check_cooldown(stream_id)
        return confirmed, should_alarm

    def _check_cooldown(self, stream_id: str) -> bool:
        now = time.monotonic()
        with self._cooldown_lock:
            last = self._cooldowns.get(stream_id, 0.0)
            if now - last > settings.ALARM_COOLDOWN:
                self._cooldowns[stream_id] = now
                return True
        return False
