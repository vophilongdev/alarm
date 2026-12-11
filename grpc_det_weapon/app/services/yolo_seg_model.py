"""
yolo_seg_model.py — Unified YOLO-seg inference module for weapon detector.

Tối ưu:
  - TensorRT segmentation engine với task="segment" + warmup verify + fallback an toàn về .pt GPU/CPU.
  - Lazy mask extraction: chỉ kéo mask GPU→CPU cho các đối tượng thuộc cặp (Person, Weapon)
    có bounding box giao nhau; giữ nguyên kích thước mask nhỏ (160×160) để weapon_overlap.py
    xử lý trên vùng crop thay vì resize toàn khung hình lên Full-HD/2K trên CPU.
"""
import os

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["CHECK_REQUIREMENTS"] = "false"

import shutil

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from core.settings import settings


def init_yolo():
    """
    Init YOLO-seg model with 3-layer resilient strategy:
      1) GPU + USE_TENSORRT: load TRT engine (task='segment') & verify with warmup pass,
         else export from .pt, load & verify.
      2) Export/load/warmup failure → fall back safely to PyTorch .pt on GPU (verified).
      3) GPU OOM or device="cpu" → fall back safely to PyTorch .pt on CPU.
    Returns: (model, device, model_is_pt)
    """
    engine_path = settings.MODEL_ENGINE
    pt_path = settings.MODEL_PT
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)

    device_setting = str(getattr(settings, "DEVICE", "auto")).lower()
    if device_setting == "cpu":
        device = "cpu"
    else:
        device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[YOLO-SEG] device: {device} | USE_TENSORRT: {settings.USE_TENSORRT} | "
          f"engine: {engine_path}")

    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    net = None
    model_is_pt = False

    if device != "cpu" and settings.USE_TENSORRT:
        if os.path.isfile(engine_path):
            try:
                print("[YOLO-SEG] Loading TensorRT engine (task='segment')...")
                trt_model = YOLO(engine_path, task="segment")
                trt_model.predict(source=dummy, device=device, verbose=False)
                net = trt_model
                print("✅ Loaded and verified TensorRT segmentation engine.")
            except Exception as e:
                print(f"⚠️  Failed to load/warmup TRT engine ({e}). Will try re-exporting or PyTorch fallback...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            print("⚠️  No TensorRT engine file found.")

        if net is None and os.path.isfile(pt_path):
            # TensorRT 10.8 trên YOLOv8-seg lỗi shapeContext với dynamic spatial dims (-1,-1);
            # thử fixed-shape FP16 (batch=1, 640x640) an toàn, hoặc dynamic nếu được bật tường minh.
            export_attempts = []
            if bool(getattr(settings, "EXPORT_DYNAMIC_BATCH", False)):
                export_attempts.append({"dynamic": True, "batch": 8, "half": False, "workspace": 1})
            export_attempts.append({"dynamic": False, "batch": 1, "imgsz": 640, "half": True, "workspace": 1})

            for cfg in export_attempts:
                tmp = None
                try:
                    print(f"[YOLO-SEG] Exporting .pt → TensorRT engine ({cfg})...")
                    tmp = YOLO(pt_path)
                    exported_path = tmp.export(format="engine", **cfg)
                    print(f"[YOLO-SEG] Engine exported to: {exported_path}")

                    if os.path.isfile(exported_path):
                        shutil.move(exported_path, engine_path)
                        print(f"[YOLO-SEG] Moved engine to: {engine_path}")

                    del tmp
                    tmp = None
                    torch.cuda.empty_cache()

                    trt_model = YOLO(engine_path, task="segment")
                    trt_model.predict(source=dummy, device=device, verbose=False)
                    net = trt_model
                    print("✅ Exported, loaded & verified new TensorRT segmentation engine.")
                    break
                except Exception as e:
                    print(f"⚠️  Export/load/warmup TRT engine failed ({cfg}): {e}")
                finally:
                    if tmp is not None:
                        del tmp
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if net is None:
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(f"Không tìm thấy {pt_path}")
        if device != "cpu":
            try:
                print(f"[YOLO-SEG] Loading PyTorch .pt model on GPU ({device}) from {pt_path}...")
                torch.cuda.empty_cache()
                pt_model = YOLO(pt_path)
                pt_model.to(device)
                pt_model(dummy, device=device, verbose=False)
                net = pt_model
                model_is_pt = True
                print("✅ Loaded and verified PyTorch .pt model on GPU.")
            except Exception as oom_err:
                print(f"⚠️ PyTorch on GPU failed ({oom_err}), falling back to CPU...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                device = "cpu"

        if net is None or device == "cpu":
            print(f"[YOLO-SEG] Loading PyTorch .pt model on CPU from {pt_path}...")
            net = YOLO(pt_path)
            model_is_pt = True
            device = "cpu"
            net(dummy, device="cpu", verbose=False)
            print("✅ Loaded PyTorch .pt model on CPU.")

    return net, device, model_is_pt


def _bbox_intersects(a, b) -> bool:
    return not (a[0] >= b[2] or b[0] >= a[2] or a[1] >= b[3] or b[1] >= a[3])


def _parse_seg_results(results, item, conf_thresh):
    """
    Extract filtered + rescaled boxes AND lazily extract native-resolution masks ONLY
    for objects belonging to an intersecting (person, weapon) bounding-box pair.

    Returns list of dicts:
      {x1, y1, x2, y2, class_name, class_id, confidence, mask, frame_shape}
      mask: np.ndarray float32 (mask_h, mask_w) at native model resolution (~160x160), or None.
    """
    orig_w, orig_h = item["orig_w"], item["orig_h"]
    allowed_classes = item.get("allowed_classes")
    h_rs, w_rs = item["img"].shape[:2]
    scale_x = orig_w / w_rs
    scale_y = orig_h / h_rs

    class_names = getattr(settings, "CLASS_NAMES", {})
    person_ids = set(getattr(settings, "PERSON_CLASS_IDS", [0]))
    weapon_ids = set(getattr(settings, "WEAPON_CLASS_IDS", [1, 2, 3, 4, 5, 6]))

    has_masks = (results.masks is not None and results.masks.data is not None
                 and len(results.masks.data) > 0)

    # Bước 1: Chỉ parse boxes (rất nhẹ, chưa kéo mask GPU→CPU)
    parsed = []
    persons = []
    weapons = []

    for idx, box in enumerate(results.boxes):
        conf = float(box.conf[0].item() if isinstance(box.conf, torch.Tensor)
                     and box.conf.numel() > 0 else box.conf)
        cls = int(box.cls[0].item() if isinstance(box.cls, torch.Tensor)
                  and box.cls.numel() > 0 else box.cls)
        if conf < conf_thresh:
            continue
        if allowed_classes is not None and cls not in allowed_classes:
            continue

        xy = box.xyxy[0].tolist() if isinstance(box.xyxy, torch.Tensor) else box.xyxy[0]
        x1g = max(0, min(int(xy[0] * scale_x), orig_w - 1))
        y1g = max(0, min(int(xy[1] * scale_y), orig_h - 1))
        x2g = max(0, min(int(xy[2] * scale_x), orig_w - 1))
        y2g = max(0, min(int(xy[3] * scale_y), orig_h - 1))

        entry = {
            "_raw_idx": idx,
            "x1": x1g, "y1": y1g, "x2": x2g, "y2": y2g,
            "class_name": class_names.get(cls, "other"),
            "class_id": cls,
            "confidence": conf,
            "mask": None,
            "frame_shape": (orig_h, orig_w),
        }
        parsed.append(entry)
        if cls in person_ids:
            persons.append(entry)
        elif cls in weapon_ids:
            weapons.append(entry)

    # Bước 2: Lazy mask — chỉ kéo mask cỡ nhỏ (160x160) cho các cặp (person, weapon) giao bbox
    if has_masks and persons and weapons:
        needed_indices = set()
        for w in weapons:
            wb = (w["x1"], w["y1"], w["x2"], w["y2"])
            for p in persons:
                pb = (p["x1"], p["y1"], p["x2"], p["y2"])
                if _bbox_intersects(pb, wb):
                    needed_indices.add(w["_raw_idx"])
                    needed_indices.add(p["_raw_idx"])

        if needed_indices:
            masks_data = results.masks.data
            n_masks = len(masks_data)
            for entry in parsed:
                ridx = entry["_raw_idx"]
                if ridx in needed_indices and ridx < n_masks:
                    raw_mask = masks_data[ridx]
                    if isinstance(raw_mask, torch.Tensor):
                        raw_mask = raw_mask.detach().cpu().numpy()
                    entry["mask"] = np.asarray(raw_mask, dtype=np.float32)

    for entry in parsed:
        entry.pop("_raw_idx", None)

    return parsed


def detect_frame_seg(model, device, model_is_pt, img_resized, orig_w, orig_h,
                     allowed_classes=None) -> list:
    """Detect + Segment on a single frame → list of box+mask dicts."""
    conf_thresh = float(settings.CONF_THRESHOLD)
    item = {"img": img_resized, "orig_w": orig_w, "orig_h": orig_h,
            "allowed_classes": allowed_classes}

    try:
        if model_is_pt:
            results = model(img_resized, device=device, conf=conf_thresh, verbose=False)[0]
        else:
            results = model.predict(source=img_resized, device=device, conf=conf_thresh, verbose=False)[0]
    except Exception as exc:
        if device != "cpu" and model_is_pt:
            print(f"⚠️ [YOLO-SEG FALLBACK CPU] GPU inference failed ({exc}). Retrying on CPU...")
            results = model(img_resized, device="cpu", conf=conf_thresh, verbose=False)[0]
        else:
            raise

    return _parse_seg_results(results, item, conf_thresh)


def detect_batch_seg(model, device, model_is_pt, batch_items: list) -> list:
    """
    Batched segmentation for N frames in one GPU forward pass.
    Falls back to sequential per-frame if the TRT engine doesn't support batch>1.
    """
    if not batch_items:
        return []

    conf_thresh = float(settings.CONF_THRESHOLD)

    if len(batch_items) == 1:
        item = batch_items[0]
        return [detect_frame_seg(model, device, model_is_pt, item["img"],
                                 item["orig_w"], item["orig_h"], item["allowed_classes"])]

    imgs_list = [item["img"] for item in batch_items]

    try:
        if model_is_pt:
            results_list = model(imgs_list, device=device, conf=conf_thresh, verbose=False)
        else:
            results_list = model.predict(source=imgs_list, device=device, conf=conf_thresh, verbose=False)
    except Exception as exc:
        print(f"⚠️ [YOLO-SEG BATCH FALLBACK] Engine không hỗ trợ batch>{len(batch_items)} "
              f"({exc}). Chuyển sang xử lý tuần tự...")
        return [detect_frame_seg(model, device, model_is_pt, item["img"],
                                 item["orig_w"], item["orig_h"], item["allowed_classes"])
                for item in batch_items]

    return [_parse_seg_results(results, batch_items[idx], conf_thresh)
            for idx, results in enumerate(results_list)]
