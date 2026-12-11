"""
encroach_tracker.py — logic lấn chiếm theo chu kỳ check định kỳ (mặc định 1 phút / lần).

Cơ chế:
  1) ROI do UI/CMS vẽ; mỗi frame cập nhật trạng thái track (nằm trong ROI bao lâu,
     khử rung viền ROI bằng OUT_ROI_GRACE_FRAMES, ổn định nhãn bằng majority vote).
  2) Đúng mỗi CHECK_INTERVAL giây (mặc định 60s) trên mỗi camera, kiểm tra 1 lần:
     gom TẤT CẢ các đối tượng (đã khử trùng) đang còn nằm trong ROI với
     dwell >= DWELL_SECONDS thành 1 danh sách duy nhất để gửi đúng 1 cảnh báo lên UI.
  3) Nếu không có đối tượng nào vi phạm ở mốc check thì không gửi cảnh báo.
"""
from collections import Counter, deque
import logging
import threading
import time

import cv2
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)


def parse_roi(points, frame_w: int, frame_h: int):
    """
    points: list (x, y) hoặc [[x, y], ...] hoặc list dict/protobuf từ UI/CMS.
    Toạ độ chuẩn hoá (<=1.0) hoặc pixel.
    Trả contour int32 cho pointPolygonTest, hoặc None nếu ROI không hợp lệ.
    """
    if not points or len(points) < 3:
        return None

    cleaned = []
    for p in points:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            cleaned.append((float(p[0]), float(p[1])))
        elif isinstance(p, dict) and "x" in p and "y" in p:
            cleaned.append((float(p["x"]), float(p["y"])))
        elif hasattr(p, "x") and hasattr(p, "y"):
            cleaned.append((float(p.x), float(p.y)))
    if len(cleaned) < 3:
        return None

    vals = [c for p in cleaned for c in (p[0], p[1])]
    normalized = all(0.0 <= v <= 1.0 for v in vals)

    pts = []
    for x, y in cleaned:
        if normalized:
            pts.append([int(round(x * frame_w)), int(round(y * frame_h))])
        else:
            pts.append([int(round(x)), int(round(y))])
    return np.array(pts, dtype=np.int32)


def _iou_iom(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    iom = inter / min_area if min_area > 0 else 0.0
    return iou, iom


def _iou(a, b) -> float:
    return _iou_iom(a, b)[0]


def _dedup_detections(detections: list) -> list:
    """Lớp phòng vệ khử trùng bbox ngay tại đầu vào tracker (class-agnostic)."""
    if len(detections) <= 1:
        return list(detections)
    iou_thresh = float(getattr(settings, "NMS_IOU_THRESHOLD", 0.45))
    iom_thresh = float(getattr(settings, "DEDUP_IOM_THRESHOLD", 0.75))
    ordered = sorted(detections, key=lambda d: d.get("confidence", 0.0), reverse=True)
    kept = []
    for cand in ordered:
        dup = False
        for ref in kept:
            iou, iom = _iou_iom(cand["bbox"], ref["bbox"])
            if iou >= iou_thresh or iom >= iom_thresh:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


class _Track:
    __slots__ = ("track_id", "bbox", "class_name", "confidence",
                 "roi_since", "last_seen", "lost", "out_roi_streak",
                 "class_votes")

    def __init__(self, track_id: int, bbox, class_name: str, confidence: float, now: float):
        self.track_id = track_id
        self.bbox = bbox
        self.class_name = class_name
        self.confidence = confidence
        self.roi_since = None      # mốc bắt đầu vào ROI, None = đang ngoài ROI
        self.last_seen = now
        self.lost = 0
        self.out_roi_streak = 0    # số frame liên tiếp bị báo ra khỏi ROI (chống rung viền)
        self.class_votes = deque([class_name], maxlen=10)

    def update_class(self, class_name: str):
        self.class_votes.append(class_name)
        self.class_name = Counter(self.class_votes).most_common(1)[0][0]

    def dwell(self, now: float) -> float:
        return 0.0 if self.roi_since is None else now - self.roi_since


class EncroachTracker:
    """Một instance cho mỗi stream_id. Không chia sẻ state giữa các camera."""

    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self._tracks = {}
        self._next_id = 1
        self._last_check_at = None
        self._lock = threading.Lock()

    def _match_all(self, detections: list):
        """
        Ghép detection → track_id theo 2 vòng:
          Vòng 1: Ghép ưu tiên cặp (det, track) có IoU lớn nhất >= MATCH_IOU_THRESHOLD.
          Vòng 2: Fallback khoảng cách tâm < 80px cho các detection/track còn lại.
        Tránh trường hợp 1 vật che tạm làm 2 vật kế nhau hoán đổi track_id.
        """
        n = len(detections)
        assigned = [None] * n
        used_tracks = set()
        track_ids = list(self._tracks.keys())
        if not track_ids or n == 0:
            return assigned

        # Vòng 1: IoU greedy toàn cục
        iou_pairs = []
        for idx, det in enumerate(detections):
            bbox = det["bbox"]
            for tid in track_ids:
                v = _iou(bbox, self._tracks[tid].bbox)
                if v >= settings.MATCH_IOU_THRESHOLD:
                    iou_pairs.append((v, idx, tid))
        iou_pairs.sort(key=lambda x: x[0], reverse=True)
        for _, idx, tid in iou_pairs:
            if assigned[idx] is None and tid not in used_tracks:
                assigned[idx] = tid
                used_tracks.add(tid)

        # Vòng 2: Center-distance fallback cho phần còn lại
        dist_pairs = []
        for idx, det in enumerate(detections):
            if assigned[idx] is not None:
                continue
            bx1, by1, bx2, by2 = det["bbox"]
            cx1, cy1 = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            for tid in track_ids:
                if tid in used_tracks:
                    continue
                tx1, ty1, tx2, ty2 = self._tracks[tid].bbox
                tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
                dist = ((cx1 - tcx) ** 2 + (cy1 - tcy) ** 2) ** 0.5
                if dist < 80.0:
                    dist_pairs.append((dist, idx, tid))
        dist_pairs.sort(key=lambda x: x[0])
        for _, idx, tid in dist_pairs:
            if assigned[idx] is None and tid not in used_tracks:
                assigned[idx] = tid
                used_tracks.add(tid)

        return assigned

    def update(self, detections, roi_contour, now: float = None):
        """
        detections: list dict {bbox:(x1,y1,x2,y2), class_name, confidence}
        roi_contour: contour từ parse_roi, None nghĩa là camera chưa vẽ ROI.

        Trả (results, alarm_ids):
          results   - mỗi detection (đã khử trùng) kèm track_id / in_roi / dwell_seconds
          alarm_ids - chỉ khác rỗng ở mốc kiểm tra định kỳ CHECK_INTERVAL (60s),
                      gom TẤT CẢ track đang còn trong ROI và có dwell >= DWELL_SECONDS.
        """
        now = now if now is not None else time.monotonic()
        clean_dets = _dedup_detections(detections)
        results, alarm_ids, used = [], [], set()
        grace_frames = int(getattr(settings, "OUT_ROI_GRACE_FRAMES", 4))
        check_interval = float(getattr(settings, "CHECK_INTERVAL", 60.0))

        with self._lock:
            if self._last_check_at is None:
                self._last_check_at = now

            assigned = self._match_all(clean_dets)

            for det, tid in zip(clean_dets, assigned):
                bbox = det["bbox"]
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                    tr = _Track(tid, bbox, det["class_name"], det["confidence"], now)
                    self._tracks[tid] = tr
                else:
                    tr = self._tracks[tid]
                    tr.bbox = bbox
                    tr.update_class(det["class_name"])
                    tr.confidence = det["confidence"]
                used.add(tid)

                tr.last_seen = now
                tr.lost = 0

                in_roi = self._in_roi(bbox, roi_contour)
                if in_roi:
                    tr.out_roi_streak = 0
                    if tr.roi_since is None:
                        tr.roi_since = now
                else:
                    if tr.roi_since is not None:
                        tr.out_roi_streak += 1
                        if tr.out_roi_streak > grace_frames:
                            tr.roi_since = None
                            tr.out_roi_streak = 0

                dwell = tr.dwell(now)
                results.append({
                    "bbox": bbox,
                    "class_name": tr.class_name,
                    "confidence": tr.confidence,
                    "track_id": tid,
                    "in_roi": in_roi,
                    "dwell_seconds": dwell,
                })

            self._prune(used, now)

            # Kiểm tra định kỳ đúng mỗi CHECK_INTERVAL giây (mặc định 60s) cho cả camera
            if now - self._last_check_at >= check_interval:
                self._last_check_at = now
                violating = [
                    r for r in results
                    if r["in_roi"] and r["dwell_seconds"] >= settings.DWELL_SECONDS
                ]
                if violating:
                    alarm_ids = [r["track_id"] for r in violating]
                    summary = ", ".join(
                        f"track={r['track_id']}({r['class_name']}, {r['dwell_seconds']:.0f}s)"
                        for r in violating
                    )
                    logger.info(
                        "[%s] ⏱️ Check định kỳ (%.0fs): %d đối tượng lấn chiếm trong ROI → %s",
                        self.stream_id, check_interval, len(violating), summary,
                    )
                else:
                    in_roi_now = sum(1 for r in results if r["in_roi"])
                    logger.info(
                        "[%s] ⏱️ Check định kỳ (%.0fs): 0 đối tượng lấn chiếm (detected=%d, in_roi=%d, roi=%s)",
                        self.stream_id, check_interval, len(results), in_roi_now,
                        "ok" if roi_contour is not None else "none",
                    )

        return results, alarm_ids

    @staticmethod
    def _in_roi(bbox, roi_contour) -> bool:
        """
        Kiểm tra vật thể có nằm trong ROI hay không.
        Kiểm tra cả tâm (cx, cy), điểm chân tiếp đất (cx, y2),
        và điểm đáy 90% (y1 + 0.9 * h) để nhận diện chính xác các vật thể cao (xe, quầy, bạt, dù).
        """
        if roi_contour is None:
            return False
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        # 1. Tâm bounding box
        if cv2.pointPolygonTest(roi_contour, (float(cx), float(cy)), False) >= 0:
            return True
        # 2. Đáy bounding box (chân tiếp xúc vỉa hè / mặt đất)
        if cv2.pointPolygonTest(roi_contour, (float(cx), float(y2)), False) >= 0:
            return True
        # 3. Điểm gần đáy (90% chiều cao) tránh lệch viền bounding box
        y_near_bottom = y1 + (y2 - y1) * 0.9
        if cv2.pointPolygonTest(roi_contour, (float(cx), float(y_near_bottom)), False) >= 0:
            return True
        return False

    def _prune(self, used: set, now: float):
        for tid in list(self._tracks):
            if tid in used:
                continue
            tr = self._tracks[tid]
            tr.lost += 1
            if tr.lost > settings.MAX_LOST_ROUNDS or now - tr.last_seen > settings.TRACK_TTL:
                del self._tracks[tid]

    def get(self, track_id: int):
        return self._tracks.get(track_id)


_registry = {}
_registry_lock = threading.Lock()


def get_tracker(stream_id: str) -> EncroachTracker:
    with _registry_lock:
        tr = _registry.get(stream_id)
        if tr is None:
            tr = EncroachTracker(stream_id)
            _registry[stream_id] = tr
        return tr
