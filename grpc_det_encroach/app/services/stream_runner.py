"""
stream_runner.py — Luồng đọc RTSP / SDK camera và chạy YOLO detect lấn chiếm tự động.

Cơ chế 2 tầng (Primary GPU NVDEC → Fallback CPU tối ưu):
  - Dahua SDK: ưu tiên DahuaGPUCameraViewer (NVDEC, lọc TARGET_FPS ngay trên VRAM),
    tự fallback sang DahuaCameraViewer (FFmpeg -vf fps + check frame_count + sleep).
  - RTSP / HLS: ưu tiên PyAV demux + PyNvVideoCodec (NVDEC, lọc TARGET_FPS trên VRAM),
    tự fallback sang PyAV CPU (skip trước to_ndarray) hoặc OpenCV cap.grab().
  - Toàn bộ frame đi qua servicer.infer_frame() (dynamic batching, thread-safe).
  - Exponential backoff (5s → 60s, sau 10 lỗi liên tiếp giãn lên 300s) cho camera lỗi.
"""
import json
import logging
import os
import threading
import time

import cv2
import torch

from core.settings import settings
from services.alarm_client import create_alarm, patch_camera, _normalize_codec
from services.camera_registry import registry
from services.encroach_tracker import get_tracker, parse_roi

logger = logging.getLogger(__name__)

_decoder_creation_lock = threading.Lock()


class NVDECNotSupportedError(Exception):
    """NVDEC hardware decoder không khả dụng hoặc không hỗ trợ codec của luồng."""
    pass


def _is_nvdec_fatal(err_str: str) -> bool:
    return (
        "Decoder not initialized" in err_str
        or "Error code : 3" in err_str
        or "NvDecoder" in err_str
        or "No capable devices" in err_str
    )


def _backoff_delay(failures: int, base: float = 5.0, cap: float = 60.0,
                   dead_after: int = 10, dead_cap: float = 300.0) -> float:
    effective_cap = dead_cap if failures >= dead_after else cap
    return min(effective_cap, base * (2 ** max(0, min(failures, 20) - 1)))


def get_rtsp_url(cam: dict) -> str:
    storage_url = cam.get("storage_url")
    if storage_url and str(storage_url).strip() and str(storage_url).strip() != "null":
        username = cam.get("storage_username") or "admin"
        password = cam.get("storage_password") or ""
        channel = cam.get("storage_channel") or 1
        port = cam.get("storage_port") or 554
        try:
            port = int(port)
            if port not in (554, 5544, 8554):
                port = 554
        except Exception:
            port = 554
        return f"rtsp://{username}:{password}@{storage_url}:{port}/cam/realmonitor?channel={channel}&subtype=0"

    raw_url = cam.get("url") or ""
    if raw_url.startswith("rtsp://") or raw_url.startswith("http://") or raw_url.startswith("https://"):
        return raw_url

    return ""


def get_zone_from_param(param) -> list:
    if isinstance(param, str):
        try:
            param = json.loads(param)
        except Exception:
            return []
    if not isinstance(param, dict):
        return []
    for k in ("encroach", "sidewalk_occupation", "region"):
        sub = param.get(k)
        if isinstance(sub, dict):
            zone = sub.get("zone") or sub.get("condition")
            if zone and isinstance(zone, list):
                return zone
    return param.get("zone") or []


class CameraWorkerThread(threading.Thread):
    def __init__(self, cam_id: str, servicer):
        super().__init__(name=f"cam-worker-{cam_id}", daemon=True)
        self.cam_id = cam_id
        self.servicer = servicer
        self.stopped = threading.Event()
        self.frame_idx = 0
        self._nvdec_disabled = False
        self._connect_failures = 0

    def stop(self):
        self.stopped.set()

    def _target_fps(self) -> float:
        return max(0.1, float(getattr(settings, "TARGET_FPS", 2.0)))

    def _max_dim(self) -> int:
        return int(getattr(settings, "DECODE_MAX_DIM", 1280))

    def _gpuid(self) -> int:
        dev = getattr(self.servicer, "device", 0)
        return dev if isinstance(dev, int) else 0

    def _can_use_gpu_decode(self) -> bool:
        if getattr(settings, "FORCE_CPU_DECODE", False) or self._nvdec_disabled:
            return False
        try:
            return torch.cuda.is_available()
        except Exception:
            return False

    def _sleep_backoff(self, label: str = ""):
        self._connect_failures += 1
        delay = _backoff_delay(self._connect_failures)
        if self._connect_failures == 10:
            logger.warning(
                "[%s] %d lần kết nối lỗi liên tiếp (%s), giãn chu kỳ thử lại tối đa 300s",
                self.cam_id, self._connect_failures, label,
            )
        self.stopped.wait(delay)

    def _reset_backoff(self):
        self._connect_failures = 0

    def _process_frame(self, frame, cam, source_label: str = ""):
        orig_h, orig_w = frame.shape[:2]
        img_resized = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_AREA)

        try:
            detections = self.servicer.infer_frame(img_resized, orig_w, orig_h)
        except Exception as e:
            logger.error("[%s] Lỗi YOLO detect: %s", self.cam_id, e)
            return

        cam_latest = registry.get(self.cam_id) or cam
        zone = get_zone_from_param(cam_latest.get("parameter"))
        roi_contour = parse_roi(zone, orig_w, orig_h)

        formatted_dets = [{
            "bbox": (b["x1"], b["y1"], b["x2"], b["y2"]),
            "class_name": b["class_name"],
            "confidence": b["confidence"],
        } for b in detections]

        tracker = get_tracker(self.cam_id)
        results, alarm_ids = tracker.update(formatted_dets, roi_contour)

        self.frame_idx += 1
        if self.frame_idx % 30 == 0:
            in_roi_count = sum(1 for r in results if r["in_roi"])
            logger.info(
                "[%s] [HEARTBEAT] mode=%s frames=%d res=%dx%d detected=%d tracked=%d in_roi=%d",
                self.cam_id, source_label, self.frame_idx, orig_w, orig_h,
                len(formatted_dets), len(results), in_roi_count,
            )

        if alarm_ids:
            logger.info("🚨 [%s] KÍCH HOẠT CẢNH BÁO LẤN CHIẾM (%s)! (tracks=%s)",
                        self.cam_id, source_label or "STREAM", alarm_ids)
            evidence = self.servicer._draw_evidence(frame, results, roi_contour, orig_w, orig_h, alarm_ids)
            alarm_set = set(alarm_ids)
            tracks = [r for r in results if r["track_id"] in alarm_set]
            self.servicer.alarm_pool.submit(self.servicer._post_alarm, self.cam_id, tracks, evidence)

    def run(self):
        logger.info("[%s] Bắt đầu luồng tự động đọc camera (target_fps=%.1f, force_cpu=%s)",
                    self.cam_id, self._target_fps(), getattr(settings, "FORCE_CPU_DECODE", False))
        while not self.stopped.is_set():
            cam = registry.get(self.cam_id)
            if not cam:
                self.stopped.wait(2.0)
                continue

            use_sdk = cam.get("use_sdk", 0)
            manufacturer = str(cam.get("manufacturer") or "dahua").lower()

            if use_sdk == 1:
                self._run_sdk(cam, manufacturer)
            else:
                self._run_rtsp(cam)

    # ------------------------------------------------------------------
    # SDK (Dahua GPU NVDEC → Dahua CPU FFmpeg | Hikvision CPU)
    # ------------------------------------------------------------------
    def _run_sdk(self, cam, manufacturer: str):
        storage_url = cam.get("storage_url")
        storage_port = cam.get("storage_port") or 8000
        storage_username = cam.get("storage_username") or "admin"
        storage_password = cam.get("storage_password") or ""
        storage_channel = cam.get("storage_channel") or 1
        raw_codec = cam.get("video_codec") or cam.get("codec") or getattr(settings, "VIDEO_CODEC", "auto")
        codec = _normalize_codec(raw_codec)

        if not storage_url:
            logger.warning("[%s] use_sdk=1 nhưng không có storage_url hợp lệ", self.cam_id)
            self._sleep_backoff("sdk-no-url")
            return

        if manufacturer in ("hik", "hikvision"):
            self._run_hik_sdk(cam, storage_url, int(storage_port),
                              storage_username, storage_password, int(storage_channel))
            return

        ch = int(storage_channel) - 1 if int(storage_channel) > 0 else 0

        # Primary (Mức 2): Dahua GPU NVDEC
        if self._can_use_gpu_decode():
            fallback_cpu = self._run_dahua_gpu(
                cam, storage_url, int(storage_port), storage_username, storage_password, ch, codec
            )
            if not fallback_cpu or self.stopped.is_set():
                return

        # Fallback (Mức 1): Dahua CPU FFmpeg (-vf fps + check frame_count + sleep)
        self._run_dahua_cpu(
            cam, storage_url, int(storage_port), storage_username, storage_password, ch, codec
        )

    def _run_dahua_gpu(self, cam, host: str, port: int, user: str, pwd: str, ch: int, codec: str) -> bool:
        """Trả về True nếu cần fallback ngay sang CPU; False nếu lỗi mạng/đã chạy bình thường."""
        logger.info("[%s] 🎥 Bắt đầu luồng SDK Dahua GPU NVDEC (codec=%s, fps=%.1f): %s:%s (ch=%d)",
                    self.cam_id, codec, self._target_fps(), host, port, ch)
        viewer = None
        was_connected = False
        got_frame = False
        try:
            from services.sdk.dha_sdk_realplay import DahuaGPUCameraViewer
            viewer = DahuaGPUCameraViewer(
                codec=codec,
                gpuid=self._gpuid(),
                motion_detect=False,
                target_fps=self._target_fps(),
                max_dim=self._max_dim(),
            )
            if not viewer.connect(host, port, user, pwd) or not viewer.is_connected:
                logger.warning("[%s] Thất bại kết nối SDK Dahua GPU: %s:%s", self.cam_id, host, port)
                self._sleep_backoff("dahua-gpu-login")
                return False
            if not viewer.start_stream(ch, 0) or not viewer.is_playing:
                logger.warning("[%s] Thất bại start_stream SDK Dahua GPU: %s:%s", self.cam_id, host, port)
                self._sleep_backoff("dahua-gpu-stream")
                return False

            was_connected = True
            logger.info("[%s] ✅ Đã kết nối SDK Dahua GPU thành công: %s:%s", self.cam_id, host, port)
            patch_camera(self.cam_id, 1)

            start_t = time.monotonic()
            last_progress_t = start_t
            last_decoded = viewer.decoded_count

            while not self.stopped.is_set() and viewer.is_connected and viewer.is_playing:
                frame, _ = viewer.decode_next_packet()
                now = time.monotonic()

                cur_decoded = viewer.decoded_count
                if cur_decoded != last_decoded:
                    last_decoded = cur_decoded
                    last_progress_t = now
                    if not got_frame:
                        got_frame = True
                        self._reset_backoff()

                if frame is not None:
                    self._process_frame(frame, cam, source_label="SDK-GPU")
                else:
                    if not got_frame and (now - start_t) > 20.0:
                        raise NVDECNotSupportedError("Dahua GPU watchdog: không decode được frame sau 20s")
                    if got_frame and (now - last_progress_t) > 25.0:
                        logger.warning("[%s] ⚠️ Không nhận được frame SDK GPU trong 25s, kết nối lại...", self.cam_id)
                        break
                    if viewer.packet_queue.empty():
                        self.stopped.wait(0.005)

            return False
        except (NVDECNotSupportedError, ImportError, ModuleNotFoundError) as e:
            logger.warning("[%s] ⚠️ Dahua GPU NVDEC không khả dụng (%s) → chuyển sang CPU fallback", self.cam_id, e)
            self._nvdec_disabled = True
            return True
        except Exception as e:
            err_str = str(e)
            if _is_nvdec_fatal(err_str) or not got_frame:
                logger.warning("[%s] ⚠️ Lỗi Dahua GPU NVDEC (%s) → chuyển sang CPU fallback", self.cam_id, e)
                if _is_nvdec_fatal(err_str):
                    self._nvdec_disabled = True
                return True
            logger.error("[%s] Lỗi luồng SDK Dahua GPU: %s", self.cam_id, e)
            return False
        finally:
            if viewer is not None:
                try:
                    viewer.cleanup()
                except Exception as e:
                    logger.error("[%s] Lỗi cleanup SDK GPU: %s", self.cam_id, e)
            if was_connected:
                patch_camera(self.cam_id, 0)
                if not self.stopped.is_set():
                    self.stopped.wait(2.0)

    def _run_dahua_cpu(self, cam, host: str, port: int, user: str, pwd: str, ch: int, codec: str):
        target_fps = self._target_fps()
        frame_interval = 1.0 / target_fps
        logger.info("[%s] 🎥 Bắt đầu luồng SDK Dahua CPU (codec=%s, fps=%.1f): %s:%s (ch=%d)",
                    self.cam_id, codec, target_fps, host, port, ch)
        viewer = None
        was_connected = False
        try:
            from services.sdk.dha_sdk_realplay import DahuaCameraViewer
            viewer = DahuaCameraViewer(codec=codec, target_fps=target_fps)
            if not viewer.connect(host, port, user, pwd) or not viewer.is_connected:
                logger.warning("[%s] Thất bại kết nối SDK Dahua CPU: %s:%s", self.cam_id, host, port)
                self._sleep_backoff("dahua-cpu-login")
                return
            if not viewer.start_stream(ch, 0) or not viewer.is_playing:
                logger.warning("[%s] Thất bại start_stream SDK Dahua CPU: %s:%s", self.cam_id, host, port)
                self._sleep_backoff("dahua-cpu-stream")
                return

            was_connected = True
            self._reset_backoff()
            logger.info("[%s] ✅ Đã kết nối SDK Dahua CPU thành công: %s:%s", self.cam_id, host, port)
            patch_camera(self.cam_id, 1)

            last_frame_time = 0.0
            last_seq = viewer.get_frame_count()
            last_progress_t = time.monotonic()

            while not self.stopped.is_set() and viewer.is_connected and viewer.is_playing:
                seq = viewer.get_frame_count()
                now = time.monotonic()

                if seq != last_seq:
                    last_progress_t = now
                elif (now - last_progress_t) > 25.0:
                    logger.warning("[%s] ⚠️ Không nhận được frame SDK CPU trong 25s, kết nối lại...", self.cam_id)
                    break

                # Không copy frame cũ và ngủ 50ms để tránh spin-loop 100% CPU
                if seq == last_seq or (now - last_frame_time) < frame_interval:
                    self.stopped.wait(0.05)
                    continue

                frame = viewer.get_frame()
                if frame is None:
                    self.stopped.wait(0.05)
                    continue

                last_seq = seq
                last_frame_time = now
                self._process_frame(frame, cam, source_label="SDK-CPU")
        except Exception as e:
            logger.error("[%s] Lỗi luồng SDK Dahua CPU: %s", self.cam_id, e)
            self._sleep_backoff("dahua-cpu-err")
        finally:
            if viewer is not None:
                try:
                    viewer.cleanup()
                except Exception as e:
                    logger.error("[%s] Lỗi cleanup SDK CPU: %s", self.cam_id, e)
            if was_connected:
                patch_camera(self.cam_id, 0)
                if not self.stopped.is_set():
                    self.stopped.wait(2.0)

    def _run_hik_sdk(self, cam, host: str, port: int, user: str, pwd: str, channel: int):
        frame_interval = 1.0 / self._target_fps()
        logger.info("[%s] 🎥 Bắt đầu luồng SDK Hikvision: %s:%s (ch=%d)", self.cam_id, host, port, channel)
        viewer = None
        was_connected = False
        try:
            from services.sdk.hik_sdk_realplay import HIKCameraViewer
            viewer = HIKCameraViewer()
            if not viewer.connect(host, port, user, pwd) or not getattr(viewer, "is_connected", False):
                logger.warning("[%s] Thất bại kết nối SDK Hikvision: %s:%s", self.cam_id, host, port)
                self._sleep_backoff("hik-login")
                return
            viewer.start_stream(channel, 0)

            was_connected = True
            self._reset_backoff()
            logger.info("[%s] ✅ Đã kết nối SDK Hikvision thành công: %s:%s", self.cam_id, host, port)
            patch_camera(self.cam_id, 1)

            last_frame_time = 0.0
            last_seq = viewer.get_frame_count()
            last_progress_t = time.monotonic()

            while not self.stopped.is_set() and getattr(viewer, "is_connected", True):
                seq = viewer.get_frame_count()
                now = time.monotonic()

                if seq != last_seq:
                    last_progress_t = now
                elif (now - last_progress_t) > 25.0:
                    logger.warning("[%s] ⚠️ Không nhận được frame SDK Hikvision trong 25s, kết nối lại...", self.cam_id)
                    break

                if seq == last_seq or (now - last_frame_time) < frame_interval:
                    self.stopped.wait(0.05)
                    continue

                frame = viewer.get_frame()
                if frame is None:
                    self.stopped.wait(0.05)
                    continue

                last_seq = seq
                last_frame_time = now
                self._process_frame(frame, cam, source_label="HIK-SDK")
        except Exception as e:
            logger.error("[%s] Lỗi luồng SDK Hikvision: %s", self.cam_id, e)
            self._sleep_backoff("hik-err")
        finally:
            if viewer is not None:
                try:
                    viewer.cleanup()
                except Exception as e:
                    logger.error("[%s] Lỗi cleanup SDK Hikvision: %s", self.cam_id, e)
            if was_connected:
                patch_camera(self.cam_id, 0)
                if not self.stopped.is_set():
                    self.stopped.wait(2.0)

    # ------------------------------------------------------------------
    # RTSP / HLS (PyAV + NVDEC GPU Primary → PyAV CPU / OpenCV cap.grab Fallback)
    # ------------------------------------------------------------------
    def _run_rtsp(self, cam):
        rtsp_url = get_rtsp_url(cam)
        if not rtsp_url:
            logger.warning("[%s] Không tìm thấy RTSP URL hợp lệ", self.cam_id)
            self._sleep_backoff("rtsp-no-url")
            return

        if self._can_use_gpu_decode():
            fallback_cpu = self._run_rtsp_gpu(cam, rtsp_url)
            if not fallback_cpu or self.stopped.is_set():
                return

        self._run_rtsp_cpu(cam, rtsp_url)

    @torch.no_grad()
    def _run_rtsp_gpu(self, cam, rtsp_url: str) -> bool:
        """Trả về True nếu NVDEC không hỗ trợ cần fallback CPU; False nếu lỗi mạng/chạy xong."""
        container = None
        gpu_decoder = None
        was_connected = False
        try:
            import av
            import PyNvVideoCodec as nvc
            from services.sdk.dha_sdk_realplay import nv12_to_bgr_torch
        except ImportError as e:
            logger.warning("[%s] Thiếu PyAV/PyNvVideoCodec (%s) → chuyển sang RTSP CPU", self.cam_id, e)
            self._nvdec_disabled = True
            return True

        gpuid = self._gpuid()
        frame_interval = 1.0 / self._target_fps()
        max_dim = self._max_dim()

        av_opts = {
            "fflags": "nobuffer+discardcorrupt",
            "flags": "low_delay",
            "err_detect": "ignore_err",
            "rw_timeout": "15000000",
        }
        if rtsp_url.startswith("rtsp://"):
            av_opts["rtsp_transport"] = "tcp"
            av_opts["max_delay"] = "500000"
            av_opts["reorder_queue_size"] = "1"
            av_opts["stimeout"] = "15000000"

        try:
            container = av.open(rtsp_url, options=av_opts, timeout=15)
            vstream = container.streams.video[0]
            codec_name = (vstream.name or "").lower()
            if codec_name in ("hevc", "h265"):
                codec_id = nvc.cudaVideoCodec.HEVC
                filt = "hevc_mp4toannexb"
            elif codec_name == "h264":
                codec_id = nvc.cudaVideoCodec.H264
                filt = "h264_mp4toannexb"
            else:
                raise NVDECNotSupportedError(f"Codec không hỗ trợ NVDEC: {codec_name}")

            bsf = av.BitStreamFilterContext(filt, vstream)
            torch.cuda.set_device(gpuid)
            with _decoder_creation_lock:
                try:
                    gpu_decoder = nvc.CreateDecoder(
                        gpuid=gpuid, codec=codec_id, usedevicememory=True
                    )
                except Exception as exc:
                    if _is_nvdec_fatal(str(exc)):
                        raise NVDECNotSupportedError(str(exc))
                    raise

            was_connected = True
            self._reset_backoff()
            logger.info("[%s] ✅ Đã kết nối RTSP GPU NVDEC (%s %dx%d, fps=%.1f): %s",
                        self.cam_id, codec_name, vstream.width, vstream.height,
                        self._target_fps(), rtsp_url)
            patch_camera(self.cam_id, 1)

            last_decode_t = time.monotonic()
            next_frame_t = 0.0

            for packet in container.demux(vstream):
                if self.stopped.is_set():
                    break
                if time.monotonic() - last_decode_t > 25.0:
                    logger.warning("[%s] ⚠️ RTSP GPU không decode được frame trong 25s, kết nối lại...", self.cam_id)
                    break
                if packet.size == 0 or packet.dts is None:
                    continue
                try:
                    filtered = bsf.filter(packet)
                except Exception:
                    continue

                for fp in filtered:
                    if fp.size == 0:
                        continue
                    p = nvc.PacketData()
                    p.bsl_data = fp.buffer_ptr
                    p.bsl = fp.buffer_size
                    p.pts = fp.pts or 0
                    p.dts = fp.dts or 0
                    p.key = fp.is_keyframe

                    try:
                        frames = gpu_decoder.Decode(p)
                    except Exception as de:
                        if _is_nvdec_fatal(str(de)):
                            raise NVDECNotSupportedError(str(de))
                        logger.warning("[%s] RTSP GPU decode packet lỗi: %s", self.cam_id, de)
                        continue

                    if len(frames) > 0:
                        now = time.monotonic()
                        last_decode_t = now
                        if now < next_frame_t:
                            del frames
                            continue
                        next_frame_t = max(next_frame_t + frame_interval, now)

                        raw = torch.from_dlpack(frames[-1])
                        stream_h = raw.shape[0] * 2 // 3
                        stream_w = raw.shape[1]
                        gpu_bgr = nv12_to_bgr_torch(raw, stream_h, stream_w, max_dim=max_dim)
                        cpu_bgr = gpu_bgr.cpu().numpy()
                        del raw, gpu_bgr, frames

                        self._process_frame(cpu_bgr, cam, source_label="RTSP-GPU")
                    else:
                        del frames

            return False
        except NVDECNotSupportedError as e:
            logger.warning("[%s] ⚠️ NVDEC không khả dụng (%s) → chuyển sang RTSP CPU fallback", self.cam_id, e)
            self._nvdec_disabled = True
            return True
        except Exception as e:
            if not was_connected:
                logger.warning("[%s] Thất bại kết nối RTSP (%s): %s", self.cam_id, rtsp_url, e)
                self._sleep_backoff("rtsp-gpu-open")
            else:
                logger.warning("[%s] Mất tín hiệu RTSP GPU (%s), kết nối lại...", self.cam_id, e)
            return False
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            gpu_decoder = None
            if was_connected:
                patch_camera(self.cam_id, 0)
                if not self.stopped.is_set():
                    self.stopped.wait(2.0)

    def _run_rtsp_cpu(self, cam, rtsp_url: str):
        """Fallback CPU tối ưu: ưu tiên PyAV (skip trước to_ndarray), dự phòng OpenCV cap.grab()."""
        frame_interval = 1.0 / self._target_fps()
        try:
            import av
        except ImportError:
            self._run_rtsp_opencv_fallback(cam, rtsp_url, frame_interval)
            return

        av_opts = {
            "fflags": "nobuffer+discardcorrupt",
            "err_detect": "ignore_err",
            "rw_timeout": "15000000",
        }
        if rtsp_url.startswith("rtsp://"):
            av_opts["rtsp_transport"] = "tcp"
            av_opts["max_delay"] = "500000"
            av_opts["reorder_queue_size"] = "1"
            av_opts["stimeout"] = "15000000"

        container = None
        was_connected = False
        try:
            container = av.open(rtsp_url, options=av_opts, timeout=15)
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            vstream.thread_count = 2  # Tránh FFmpeg spawn 8 thread cho 1 cam 2 FPS

            was_connected = True
            self._reset_backoff()
            logger.info("[%s] ✅ Đã kết nối RTSP CPU PyAV (%s %dx%d, fps=%.1f): %s",
                        self.cam_id, vstream.name, vstream.width, vstream.height,
                        self._target_fps(), rtsp_url)
            patch_camera(self.cam_id, 1)

            next_frame_t = 0.0
            for packet in container.demux(vstream):
                if self.stopped.is_set():
                    break
                for frame in packet.decode():
                    if self.stopped.is_set():
                        break
                    now = time.monotonic()
                    if now < next_frame_t:
                        continue  # Bỏ qua TRƯỚC khi convert YUV→BGR24
                    next_frame_t = max(next_frame_t + frame_interval, now)
                    img = frame.to_ndarray(format="bgr24")
                    self._process_frame(img, cam, source_label="RTSP-CPU")
        except Exception as e:
            if not was_connected:
                logger.warning("[%s] Thất bại kết nối RTSP CPU (%s): %s", self.cam_id, rtsp_url, e)
                self._sleep_backoff("rtsp-cpu-open")
            else:
                logger.warning("[%s] Mất tín hiệu RTSP CPU (%s), kết nối lại...", self.cam_id, e)
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            if was_connected:
                patch_camera(self.cam_id, 0)
                if not self.stopped.is_set():
                    self.stopped.wait(2.0)

    def _run_rtsp_opencv_fallback(self, cam, rtsp_url: str, frame_interval: float):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            logger.warning("[%s] Thất bại kết nối RTSP OpenCV: %s", self.cam_id, rtsp_url)
            self._sleep_backoff("rtsp-cv-open")
            return

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._reset_backoff()
        logger.info("[%s] ✅ Đã kết nối RTSP OpenCV (cap.grab): %s", self.cam_id, rtsp_url)
        patch_camera(self.cam_id, 1)
        last_frame_time = 0.0

        try:
            while not self.stopped.is_set():
                if not cap.grab():
                    logger.warning("[%s] Mất tín hiệu RTSP frame, kết nối lại...", self.cam_id)
                    break
                now = time.monotonic()
                if (now - last_frame_time) < frame_interval:
                    continue  # Bỏ bước retrieve/convert màu cho frame thừa
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                last_frame_time = now
                self._process_frame(frame, cam, source_label="RTSP-CV")
        finally:
            cap.release()
            patch_camera(self.cam_id, 0)
            if not self.stopped.is_set():
                self.stopped.wait(2.0)


class StreamRunnerManager:
    def __init__(self, servicer):
        self.servicer = servicer
        self.workers = {}  # cam_id -> CameraWorkerThread
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._monitor_loop, name="stream-runner-mgr", daemon=True)
        self._thread.start()

    def _monitor_loop(self):
        while not self._stop.wait(5):
            current_cams = set(registry._cameras.keys())
            with self._lock:
                for cam_id in current_cams:
                    if cam_id not in self.workers or not self.workers[cam_id].is_alive():
                        w = CameraWorkerThread(cam_id, self.servicer)
                        self.workers[cam_id] = w
                        w.start()

                for cam_id in list(self.workers.keys()):
                    if cam_id not in current_cams:
                        self.workers[cam_id].stop()
                        del self.workers[cam_id]

    def stop(self):
        self._stop.set()
        with self._lock:
            for w in self.workers.values():
                w.stop()
            self.workers.clear()
