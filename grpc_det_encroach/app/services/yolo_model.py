"""
yolo_model.py — Unified YOLO inference module for ALL gRPC detector services.
(identical bytes in every detector; behaviour driven by core/settings.py)

settings.py must define:
    MODEL_PT          path to .pt weights (fallback + export source)
    MODEL_ENGINE      path to TensorRT engine (auto-built on the running GPU)
    CLASS_NAMES       {class_id: name}
    CONF_THRESHOLD    float confidence threshold
    EXPORT_DYNAMIC_BATCH  True → TRT engine exported with dynamic batch (multi-request batching)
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
    Init YOLO model with 3-layer resilient strategy:
      1) GPU + USE_TENSORRT: load TRT engine and verify with dummy forward pass.
      2) Export/load/warmup failure → fall back to PyTorch .pt on GPU (verified with forward pass).
      3) GPU OOM or device="cpu" → fall back safely to PyTorch .pt on CPU.
    Returns: (model, device, model_is_pt)
    """
    engine_path = settings.MODEL_ENGINE
    pt_path = settings.MODEL_PT
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)

    requested_device = str(getattr(settings, "DEVICE", "auto")).lower()
    if requested_device == "cpu":
        device = "cpu"
    else:
        device = 0 if torch.cuda.is_available() else "cpu"

    print(f"[YOLO] requested_device: {requested_device} | resolved device: {device} | "
          f"USE_TENSORRT: {settings.USE_TENSORRT} | engine: {engine_path}")

    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    net = None
    model_is_pt = False

    if device != "cpu" and settings.USE_TENSORRT:
        if os.path.isfile(engine_path):
            try:
                print("[YOLO] Loading TensorRT engine...")
                trt_model = YOLO(engine_path)
                # Warmup test to ensure GPU memory allocation succeeds
                trt_model.predict(source=dummy, device=device, verbose=False)
                net = trt_model
                print("✅ Loaded and verified TensorRT engine.")
            except Exception as e:
                print(f"⚠️ Failed to load/warmup engine ({e}). Will try exporting or PyTorch fallback...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if net is None and os.path.isfile(pt_path):
            try:
                dynamic = bool(getattr(settings, "EXPORT_DYNAMIC_BATCH", True))
                print(f"[YOLO] Exporting .pt → TensorRT engine "
                      f"(dynamic={dynamic}, batch=8)...")
                tmp = YOLO(pt_path)
                exported_path = tmp.export(format="engine", dynamic=dynamic, batch=8)
                print(f"[YOLO] Engine exported to: {exported_path}")

                if os.path.isfile(exported_path):
                    shutil.move(exported_path, engine_path)
                    print(f"[YOLO] Moved engine to: {engine_path}")

                trt_model = YOLO(engine_path)
                trt_model.predict(source=dummy, device=device, verbose=False)
                net = trt_model
                print("✅ Exported, loaded & verified new TensorRT engine.")
            except Exception as e:
                print(f"⚠️ Export/warmup engine failed: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if net is None:
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(f"Không tìm thấy {pt_path}")

        if device != "cpu":
            try:
                print(f"[YOLO] Trying PyTorch .pt model on GPU ({device})...")
                pt_model = YOLO(pt_path)
                pt_model.to(device)
                pt_model(dummy, device=device, verbose=False)
                net = pt_model
                model_is_pt = True
                print("✅ Loaded and verified PyTorch .pt model on GPU.")
            except Exception as e:
                print(f"⚠️ PyTorch on GPU failed ({e}). Falling back to CPU...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                device = "cpu"

        if net is None or device == "cpu":
            print(f"[YOLO] Loading PyTorch .pt model on CPU from {pt_path}...")
            net = YOLO(pt_path)
            model_is_pt = True
            device = "cpu"
            net(dummy, device="cpu", verbose=False)
            print("✅ Loaded PyTorch .pt model on CPU.")

    return net, device, model_is_pt


def _box_overlap(a: dict, b: dict):
    """Trả về (iou, iom) giữa 2 box dict."""
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    iom = inter / min_area if min_area > 0 else 0.0
    return iou, iom


def _dedup_boxes(boxes: list, iou_thresh: float, iom_thresh: float) -> list:
    """
    Khử trùng class-agnostic sau YOLO: 1 vật thể chỉ giữ duy nhất 1 box
    có confidence cao nhất (tránh cùng 1 vật bị bắt trùng 2 class như obj_2 & obj_7
    hoặc 1 box nhỏ lồng bên trong box lớn).
    """
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b["confidence"], reverse=True)
    kept = []
    for cand in ordered:
        dup = False
        for ref in kept:
            iou, iom = _box_overlap(cand, ref)
            if iou >= iou_thresh or iom >= iom_thresh:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def _parse_boxes(results, item, conf_thresh):
    """Extract filtered + rescaled + class-agnostic deduplicated boxes from one ultralytics result."""
    orig_w, orig_h = item["orig_w"], item["orig_h"]
    allowed_classes = item.get("allowed_classes")
    h_rs, w_rs = item["img"].shape[:2]
    scale_x = orig_w / w_rs
    scale_y = orig_h / h_rs

    class_names = getattr(settings, "CLASS_NAMES", {})

    output = []
    for box in results.boxes:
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

        output.append({
            "x1": x1g, "y1": y1g, "x2": x2g, "y2": y2g,
            "class_name": class_names.get(cls, "other"),
            "class_id": cls,
            "confidence": conf,
        })
    iou_thresh = float(getattr(settings, "NMS_IOU_THRESHOLD", 0.45))
    iom_thresh = float(getattr(settings, "DEDUP_IOM_THRESHOLD", 0.75))
    return _dedup_boxes(output, iou_thresh, iom_thresh)


def detect_frame(model, device, model_is_pt, img_resized, orig_w, orig_h,
                 allowed_classes=None) -> list:
    """Detect on a single frame → list of deduplicated box dicts."""
    conf_thresh = float(settings.CONF_THRESHOLD)
    nms_iou = float(getattr(settings, "NMS_IOU_THRESHOLD", 0.45))
    item = {"img": img_resized, "orig_w": orig_w, "orig_h": orig_h,
            "allowed_classes": allowed_classes}

    try:
        if model_is_pt:
            results = model(img_resized, device=device, conf=conf_thresh,
                            iou=nms_iou, agnostic_nms=True, verbose=False)[0]
        else:
            results = model.predict(source=img_resized, device=device, conf=conf_thresh,
                                    iou=nms_iou, agnostic_nms=True, verbose=False)[0]
    except Exception as exc:
        if device != "cpu":
            print(f"⚠️ [YOLO FALLBACK CPU] GPU inference failed ({exc}). Retrying on CPU...")
            results = model(img_resized, device="cpu", conf=conf_thresh,
                            iou=nms_iou, agnostic_nms=True, verbose=False)[0]
        else:
            raise exc

    return _parse_boxes(results, item, conf_thresh)


def detect_batch(model, device, model_is_pt, batch_items: list) -> list:
    """
    Batched detection for N frames in one GPU forward pass.
    Falls back to sequential per-frame if the TRT engine doesn't support batch>1.
    """
    if not batch_items:
        return []

    conf_thresh = float(settings.CONF_THRESHOLD)
    nms_iou = float(getattr(settings, "NMS_IOU_THRESHOLD", 0.45))

    if len(batch_items) == 1:
        item = batch_items[0]
        return [detect_frame(model, device, model_is_pt, item["img"],
                             item["orig_w"], item["orig_h"], item["allowed_classes"])]

    imgs_list = [item["img"] for item in batch_items]

    try:
        if model_is_pt:
            results_list = model(imgs_list, device=device, conf=conf_thresh,
                                 iou=nms_iou, agnostic_nms=True, verbose=False)
        else:
            results_list = model.predict(source=imgs_list, device=device, conf=conf_thresh,
                                         iou=nms_iou, agnostic_nms=True, verbose=False)
    except Exception as exc:
        print(f"⚠️ [YOLO BATCH FALLBACK] Engine không hỗ trợ batch>{len(batch_items)} "
              f"({exc}). Chuyển sang xử lý tuần tự...")
        return [detect_frame(model, device, model_is_pt, item["img"],
                             item["orig_w"], item["orig_h"], item["allowed_classes"])
                for item in batch_items]

    return [_parse_boxes(results, batch_items[idx], conf_thresh)
            for idx, results in enumerate(results_list)]
