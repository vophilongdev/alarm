# coding=utf-8
import queue
import cv2
import numpy as np
import threading
import time
import subprocess
import os
import re
import atexit
import weakref
from ctypes import *
import torch
from NetSDK.NetSDK import NetClient
from NetSDK.SDK_Callback import fDisConnect, fRealDataCallBackEx2
from NetSDK.SDK_Enum import SDK_RealPlayType, EM_LOGIN_SPAC_CAP_TYPE, EM_REALDATA_FLAG
from NetSDK.SDK_Struct import (C_LLONG, NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY,
                              NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY, LOG_SET_PRINT_INFO)

decoding_lock = threading.Lock()
sdk_login_lock = threading.Lock()


# ---------------------------------------------------------------------------
# NetSDK process lifecycle
# ---------------------------------------------------------------------------
# CLIENT_InitEx / CLIENT_Cleanup act on the WHOLE process: init once, clean up once at
# exit. Viewers used to call InitEx in every constructor (one per reconnect, thousands
# per day: native memory the GC never sees) and the GPU viewer called Cleanup on every
# reconnect, which tore down the SDK under every other Dahua camera in the process.
# The disconnect callback is process-wide too, so it lives here and finds the viewer by
# its login handle. SDK auto-reconnect stays OFF: the readers in camera_reader.py run
# their own reconnect loop with backoff, and two reconnect mechanisms fight each other.
_sdk_lock = threading.Lock()
_sdk_ready = False
_viewers_by_login = {}  # login handle (int) -> weakref(viewer)
_viewers_lock = threading.Lock()


def _handle_value(handle) -> int:
    return int(getattr(handle, 'value', handle) or 0)


def _on_sdk_disconnect(lLoginID, pchDVRIP, nDVRPort, dwUser):
    with _viewers_lock:
        ref = _viewers_by_login.get(_handle_value(lLoginID))
    viewer = ref() if ref else None
    if viewer is not None:
        print(f"[Dahua SDK] Device disconnected (login={_handle_value(lLoginID)})")
        viewer.is_connected = False


# Module-level references: the C library keeps this pointer for the life of the process.
_DISCONNECT_CB = fDisConnect(_on_sdk_disconnect)


def ensure_sdk() -> NetClient:
    """Initialise Dahua NetSDK exactly once per process (thread-safe)."""
    global _sdk_ready
    with _sdk_lock:
        sdk = NetClient()
        if not _sdk_ready:
            if sdk.InitEx(_DISCONNECT_CB) != 1:
                raise RuntimeError(f"Dahua CLIENT_InitEx failed: {sdk.GetLastErrorMessage()}")
            _sdk_ready = True
            atexit.register(shutdown_sdk)
        return sdk


def register_login(login_id, viewer):
    with _viewers_lock:
        _viewers_by_login[_handle_value(login_id)] = weakref.ref(viewer)


def unregister_login(login_id):
    with _viewers_lock:
        _viewers_by_login.pop(_handle_value(login_id), None)


def shutdown_sdk():
    """CLIENT_Cleanup for the whole process. Call once, after every reader has stopped."""
    global _sdk_ready
    with _sdk_lock:
        if _sdk_ready:
            _sdk_ready = False
            NetClient().Cleanup()

def nv12_to_bgr_torch(nv12_tensor, H, W, max_dim=1280):
    """
    Optimized NV12 to BGR conversion running entirely on GPU using PyTorch FP16.
    Downscales on GPU to max_dim if higher resolution to minimize PCIe GPU->CPU memory transfers.
    """
    import torch
    import torch.nn.functional as F

    dt = torch.float16 if nv12_tensor.is_cuda else torch.float32
    Y = nv12_tensor[:H, :].to(dt)
    UV = nv12_tensor[H:, :]
    U = UV[:, 0::2].to(dt)
    V = UV[:, 1::2].to(dt)

    if max_dim is not None and (W > max_dim or H > max_dim):
        scale = float(max_dim) / float(max(H, W))
        new_H = max(2, int(H * scale) & ~1)
        new_W = max(2, int(W * scale) & ~1)
        Y = F.interpolate(Y[None, None], size=(new_H, new_W),
                          mode='bilinear', align_corners=False)[0, 0]
        H, W = new_H, new_W

    U_up = F.interpolate(U[None, None], size=(H, W),
                         mode='bilinear', align_corners=False)[0, 0].sub_(128.0)
    V_up = F.interpolate(V[None, None], size=(H, W),
                         mode='bilinear', align_corners=False)[0, 0].sub_(128.0)

    out = torch.empty((3, H, W), dtype=dt, device=Y.device)
    torch.add(Y, U_up, alpha=1.772, out=out[0])                  # B
    torch.add(Y, V_up, alpha=1.402, out=out[2])                  # R
    g = out[1]
    torch.mul(U_up, -0.344136, out=g)
    g.add_(V_up, alpha=-0.714136).add_(Y)                        # G

    return out.clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).contiguous()


def detect_nal_codec(raw_bytes: bytes):
    """Detect the codec (H.264 or H.265 / HEVC) from the NAL unit headers of a packet.

    Rules from ISO/IEC 14496-10 (AVC) and ISO/IEC 23008-2 (HEVC):
    1. H.265 parameter sets (nuh_layer_id = 0, TemporalId = 0, so byte1 == 0x01):
       - VPS (nal_type=32): byte0 = 0x40. VPS exists ONLY in HEVC.
       - SPS (nal_type=33): byte0 = 0x42.
       - PPS (nal_type=34): byte0 = 0x44.
    2. H.264 parameter sets (forbidden_zero_bit = 0):
       - SPS (nal_type=7): (byte0 & 0x1F) == 7 (typically 0x27, 0x47, 0x67).
       - PPS (nal_type=8): (byte0 & 0x1F) == 8 (typically 0x28, 0x48, 0x68).
    3. IDR slices (only used when the packet carries no parameter set):
       - H.265 IDR (nal_type=19, 20): byte0 = 0x26 or 0x28 and byte1 = 0x01.
       - H.264 IDR (nal_type=5): (byte0 & 0x1F) == 5 (0x25, 0x45, 0x65).
    """
    if not raw_bytes or len(raw_bytes) < 6:
        return None

    # Scan EVERY NAL in the packet (up to 64). Dahua cameras often put AUD/SEI at
    # the start of a packet with SPS/PPS/VPS further in, so looking only at the
    # first NAL never finds the parameter sets.
    pos = 4 if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) else 0
    idr_guess = None
    h264_ps = False
    n = len(raw_bytes)
    for _ in range(64):
        idx = raw_bytes.find(b'\x00\x00\x01', pos)
        if idx == -1 or idx + 4 >= n:
            break
        b0 = raw_bytes[idx + 3]
        b1 = raw_bytes[idx + 4]
        pos = idx + 3

        h264_type = b0 & 0x1F
        h265_type = (b0 >> 1) & 0x3F

        # 1. H.265 parameter sets (VPS=32, SPS=33, PPS=34).
        # HEVC parameter sets always have nuh_layer_id=0 and TemporalId=0, i.e. byte0
        # bit0 = 0 and byte1 == 0x01 (nuh_temporal_id_plus1 = 1). The strict check keeps
        # H.264 P-slices (0x41 0x9a ...) from being mistaken for an H.265 VPS.
        if h265_type in (32, 33, 34) and (b0 & 0x81) == 0 and b1 == 0x01:
            return 'h265'

        # 2. H.264 parameter sets (SPS=7, PPS=8) with forbidden_zero_bit = 0. Record
        # and keep scanning: 0x28 0x01 is also H.265 IDR_N_LP and a VPS may follow.
        if (b0 & 0x80) == 0 and h264_type in (7, 8) and not (b0 == 0x28 and b1 == 0x01):
            h264_ps = True

        # 3./4. IDR slice: only used when the packet has no parameter set at all
        if idr_guess is None:
            if h265_type in (19, 20) and (b0 & 0x81) == 0 and b1 == 0x01:
                idr_guess = 'h265'
            elif (b0 & 0x80) == 0 and h264_type == 5:
                idr_guess = 'h264'

    if h264_ps:
        return 'h264'
    return idr_guess


class DahuaCameraViewer:
    def __init__(self, codec='h264', target_fps=None):
        self.loginID = C_LLONG()
        self.playID = C_LLONG()
        self.sdk = ensure_sdk()
        self.codec = (codec or 'h264').lower() if codec else 'h264'
        self.target_fps = float(target_fps) if target_fps else None
        # Per-stream callback (bound to playID): an instance attribute is correct here,
        # as long as StopRealPlayEx runs before the viewer goes away (stop_stream).
        self.m_RealDataCallBack = fRealDataCallBackEx2(self.on_frame_data)
        self.raw_buffer = bytearray()
        self.frame_queue = []
        self.frame_lock = threading.Lock()
        self.is_connected = False
        self.is_playing = False
        self.current_frame = None
        self.frame_count = 0
        self.ffmpeg_process = None
        self.decoder_thread = None
        self.resolution_parser_thread = None
        self.frame_width = None
        self.frame_height = None
        self.resolution_event = threading.Event()
        self.pending_packets = []
        self.decoder_ready = False
        self.device_info = None

    def connect(self, ip, port, username, password):
        print(f"Connecting to {ip}:{port}...")
        if self.loginID:
            print("Already connected!")
            return True
        stuInParam = NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY()
        stuInParam.dwSize = sizeof(NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY)
        stuInParam.szIP = ip.encode()
        stuInParam.nPort = int(port) if port else 37777
        stuInParam.szUserName = username.encode()
        stuInParam.szPassword = password.encode()
        stuInParam.emSpecCap = EM_LOGIN_SPAC_CAP_TYPE.TCP
        stuOutParam = NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY()
        stuOutParam.dwSize = sizeof(NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY)
        with sdk_login_lock:
            self.loginID, device_info, error_msg = self.sdk.LoginWithHighLevelSecurity(stuInParam, stuOutParam)
        if self.loginID != 0:
            self.device_info = device_info
            self.is_connected = True
            register_login(self.loginID, self)
            print(f"Connected successfully! Channels: {device_info.nChanNum}")
            return True
        else:
            print(f"Connection failed: {error_msg}")
            return False

    def start_stream(self, channel=0, stream_type=0):
        if not self.is_connected:
            print("Not connected to camera!")
            return False
        if self.playID:
            print("Stream already started!")
            return True

        # Clamp the channel to 0 for single-channel cameras or when it exceeds nChanNum
        if hasattr(self, 'device_info') and self.device_info and self.device_info.nChanNum > 0:
            if channel >= self.device_info.nChanNum:
                print(f"[Dahua CPU] Channel {channel} exceeds device channel count {self.device_info.nChanNum}. Clamping channel to 0.")
                channel = 0

        print(f"Starting stream on channel {channel}...")
        play_type = SDK_RealPlayType.Realplay if stream_type == 0 else SDK_RealPlayType.Realplay_1
        # The viewer is reused across reconnects: start from a clean decoder state.
        self.pending_packets = []
        self.decoder_ready = False
        self.raw_buffer = bytearray()
        with self.frame_lock:
            self.current_frame = None
        self.playID = self.sdk.RealPlayEx(self.loginID, channel, 0, play_type)
        if self.playID != 0:
            self.sdk.SetRealDataCallBackEx2(self.playID, self.m_RealDataCallBack, None, EM_REALDATA_FLAG.RAW_DATA)
            self.is_playing = True
            print("Stream started successfully!")
            if self.codec != 'auto':
                self.setup_decoder(codec_hint=self.codec)
                self.decoder_ready = True
            else:
                self.decoder_ready = False
                print("Waiting for first video packet to auto-detect codec for FFmpeg...")
            return True
        else:
            print(f"Failed to start stream: {self.sdk.GetLastErrorMessage()}")
            return False

    def setup_decoder(self, codec_hint='h264'):
        try:
            self.resolution_event.clear()
            self.frame_width = None
            self.frame_height = None
            codec_lower = (codec_hint or 'h264').lower()
            if codec_lower in ('hevc', 'h265'):
                input_opts = ['-f', 'hevc',
                              '-fflags', 'nobuffer', '-flags', 'low_delay',
                              '-probesize', '1000000', '-analyzeduration', '1000000']
            else:
                input_opts = ['-f', 'h264',
                              '-fflags', 'nobuffer', '-flags', 'low_delay',
                              '-probesize', '1000000', '-analyzeduration', '1000000']
            vf_opts = ['-vf', f'fps={self.target_fps:g}'] if (self.target_fps and self.target_fps > 0) else []
            cmd = ['ffmpeg', '-hwaccel', 'none'] + input_opts + [
                '-i', 'pipe:0'
            ] + vf_opts + [
                '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                '-an', '-loglevel', 'info', 'pipe:1'
            ]
            self.current_codec = codec_lower
            fps_note = f", fps={self.target_fps:g}" if vf_opts else ""
            print(f"Setting up FFmpeg decoder for stream (format={input_opts[1]}{fps_note})...")
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            self.ffmpeg_process = proc
            # Each thread is tied to ITS ffmpeg process, so a thread left over from a
            # previous connection never reads from the next one.
            self.resolution_parser_thread = threading.Thread(
                target=self._parse_ffmpeg_resolution, args=(proc,), daemon=True)
            self.resolution_parser_thread.start()
            self.decoder_thread = threading.Thread(
                target=self.decode_frames, args=(proc,), daemon=True)
            self.decoder_thread.start()
            print("Decoder setup completed. Waiting for resolution...")
        except FileNotFoundError:
            print("❌ FATAL ERROR: 'ffmpeg' command not found.")
            print("Please install FFmpeg and ensure it is in your system's PATH.")
            self.is_playing = False
        except Exception as e:
            print(f"Failed to setup decoder: {e}")
            self.is_playing = False

    def _parse_ffmpeg_resolution(self, proc):
        res_pattern = re.compile(r'Stream #.*: Video:.*, (\d{2,})x(\d{2,})')
        resolution_found = False

        try:
            lines = iter(proc.stderr.readline, b'')
        except (AttributeError, ValueError):
            return
        for line in lines:
            if not self.is_playing or self.ffmpeg_process is not proc:
                break
                
            line_str = line.decode('utf-8', errors='ignore')

            if not resolution_found:
                match = res_pattern.search(line_str)
                if match:
                    self.frame_width = int(match.group(1))
                    self.frame_height = int(match.group(2))
                    print(f"✅ Resolution detected: {self.frame_width}x{self.frame_height}")
                    self.resolution_event.set()
                    resolution_found = True

        print("FFmpeg stderr reader thread finished.")
        if self.ffmpeg_process is not proc:
            return
        if not resolution_found and not self.resolution_event.is_set():
            print("⚠️ FFmpeg process exited before resolution could be determined.")
            self.resolution_event.set()
            
    def decode_frames(self, proc):
        print("⏳ Decoder thread started, waiting for resolution signal...")
        if not self.resolution_event.wait(timeout=20):
            if self.ffmpeg_process is proc:
                print("❌ Timed out waiting for resolution. Decoder thread will exit.")
                self.is_playing = False
            return
        if self.ffmpeg_process is not proc:
            return
        if not self.frame_width or not self.frame_height:
            print("⚠️ Resolution could not be determined. Decoder thread will exit.")
            self.is_playing = False
            return
        width, height = self.frame_width, self.frame_height
        bytes_per_frame = width * height * 3
        while self.is_playing and self.ffmpeg_process is proc:
            try:
                frame_data = proc.stdout.read(bytes_per_frame)
                if len(frame_data) == bytes_per_frame:
                    # frombuffer over a fresh bytes object: no extra copy needed.
                    frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((height, width, 3))
                    with self.frame_lock:
                        self.current_frame = frame
                        self.frame_count += 1
                elif len(frame_data) == 0 and proc.poll() is not None:
                    print("FFmpeg process has terminated. Stopping decoder.")
                    break
                else:
                    time.sleep(0.001)
            except Exception as e:
                print(f"Decode error: {e}")
                break
        print("Decoder thread finished.")

    def _stop_ffmpeg(self):
        """Stop ffmpeg for real: kill it when terminate is ignored, close every pipe and
        join the reader threads (they hold `self` and the last frame)."""
        p = self.ffmpeg_process
        self.ffmpeg_process = None
        if p is not None:
            try:
                if p.stdin and not p.stdin.closed:
                    p.stdin.close()
            except Exception:
                pass
            try:
                p.terminate()
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=2)
                except Exception:
                    pass
            except Exception as e:
                print(f"Error closing ffmpeg process: {e}")
            for s in (p.stdout, p.stderr):
                try:
                    if s:
                        s.close()
                except Exception:
                    pass
        current = threading.current_thread()
        for t in (self.decoder_thread, self.resolution_parser_thread):
            if t is not None and t.is_alive() and t is not current:
                t.join(timeout=2)
        self.decoder_thread = None
        self.resolution_parser_thread = None
        with self.frame_lock:
            self.current_frame = None

    def stop_stream(self):
        if self.playID:
            self.sdk.StopRealPlayEx(self.playID)
            self.playID = 0
        self.is_playing = False
        self.decoder_ready = False
        self.pending_packets.clear()
        self.raw_buffer = bytearray()
        self._stop_ffmpeg()
        print("Stream stopped")

    def disconnect(self):
        self.stop_stream()
        if self.loginID:
            unregister_login(self.loginID)
            self.sdk.Logout(self.loginID)
            self.loginID = 0
            print("Disconnected")
        self.is_connected = False

    def cleanup(self):
        # Never CLIENT_Cleanup here: it is process-wide (see shutdown_sdk).
        self.disconnect()

    def on_frame_data(self, lRealHandle, dwDataType, pBuffer, dwBufSize, param, dwUser):
        if lRealHandle == self.playID and dwDataType == 0:
            data = cast(pBuffer, POINTER(c_ubyte * dwBufSize)).contents
            raw_bytes = bytes(data)

            # Drop every non-video packet (0xf0: audio, 0xf1: metadata/IVS)
            if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) and len(raw_bytes) > 4:
                if raw_bytes[4] not in (0xfc, 0xfd):
                    return

            start_search = 4 if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) else 0
            idx = raw_bytes.find(b'\x00\x00\x00\x01', start_search)
            if idx == -1:
                idx = raw_bytes.find(b'\x00\x00\x01', start_search)
            if idx != -1:
                raw_bytes = raw_bytes[idx:]
                
                # Decoder not created yet (auto mode) -> detect the codec from the NAL parameter sets
                if not self.decoder_ready:
                    detected = detect_nal_codec(raw_bytes)
                    if detected is not None:
                        detected_codec = 'hevc' if detected == 'h265' else 'h264'
                        print(f"[Dahua CPU] Auto-detected stream codec for FFmpeg: {detected.upper()}")
                    else:
                        self.pending_packets.append(raw_bytes)
                        if len(self.pending_packets) > 50:
                            detected_codec = 'h264'
                            print("[Dahua CPU] Inconclusive NALs after 50 packets, defaulting to H.264 for FFmpeg...")
                        else:
                            return
                    
                    self.setup_decoder(codec_hint=detected_codec)
                    self.decoder_ready = True
                    for p in self.pending_packets:
                        if self.ffmpeg_process and self.ffmpeg_process.stdin and not self.ffmpeg_process.stdin.closed:
                            try:
                                self.ffmpeg_process.stdin.write(p)
                            except Exception:
                                pass
                    self.pending_packets.clear()

                proc = self.ffmpeg_process
                if proc and proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.write(raw_bytes)
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        # ValueError: stdin closed by stop_stream in the meantime
                        pass
                    except Exception as e:
                        print(f"Error writing to ffmpeg stdin: {e}")

    def get_frame(self):
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None

    def get_frame_count(self):
        with self.frame_lock:
            return self.frame_count


class DahuaGPUCameraViewer:
    def __init__(self, codec='h264', gpuid=0, motion_detect=False,
                 motion_threshold=25, motion_alpha=0.05, min_motion_pixels=1000,
                 target_fps=0.0, max_dim=1280):
        self.loginID = C_LLONG()
        self.playID = C_LLONG()
        self.sdk = ensure_sdk()
        self.gpuid = gpuid
        self.target_fps = float(target_fps) if target_fps else 0.0
        self.max_dim = max_dim
        
        raw_c = (codec or 'auto').lower()
        if raw_c in ('hevc', 'h265', 'h.265'):
            self.configured_codec = 'h265'
        elif raw_c in ('h264', 'avc', 'h.264'):
            self.configured_codec = 'h264'
        else:
            self.configured_codec = 'auto'
        self.codec = self.configured_codec
        
        self.motion_detect = motion_detect
        self.motion_threshold = motion_threshold
        self.motion_alpha = motion_alpha
        self.min_motion_pixels = min_motion_pixels
        self.motion_detected = False
        self.detector = None
        
        # Per-stream callback (bound to playID); StopRealPlayEx runs before the viewer goes away.
        self.m_RealDataCallBack = fRealDataCallBackEx2(self.on_frame_data)

        self.packet_queue = queue.Queue(maxsize=150)
        self.frame_lock = threading.Lock()
        self.decode_lock = threading.Lock()
        self.latest_frame_bgr = None
        self.frame_count = 0
        self.fps = 0.0
        
        self.is_connected = False
        self.is_playing = False
        self.decoder = None
        self.waiting_for_keyframe = True
        
        self.last_frame_decoded_time = 0.0
        self.t_last_fps = 0.0
        self.frames_fps = 0
        self.decoded_count = 0
        self._next_emit_t = 0.0

    def connect(self, ip, port, username, password):
        print(f"[Dahua GPU] Connecting to {ip}:{port}...")
        if self.loginID:
            print("[Dahua GPU] Already connected!")
            return True
            
        stuInParam = NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY()
        stuInParam.dwSize = sizeof(NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY)
        stuInParam.szIP = ip.encode()
        stuInParam.nPort = int(port) if port else 37777
        stuInParam.szUserName = username.encode()
        stuInParam.szPassword = password.encode()
        stuInParam.emSpecCap = EM_LOGIN_SPAC_CAP_TYPE.TCP
        
        stuOutParam = NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY()
        stuOutParam.dwSize = sizeof(NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY)
        
        with sdk_login_lock:
            self.loginID, device_info, error_msg = self.sdk.LoginWithHighLevelSecurity(stuInParam, stuOutParam)
        if self.loginID != 0:
            self.device_info = device_info
            self.is_connected = True
            register_login(self.loginID, self)
            print(f"[Dahua GPU] Connected successfully! Channels: {device_info.nChanNum}")
            return True
        else:
            print(f"[Dahua GPU] Connection failed: {error_msg}")
            return False

    def start_stream(self, channel=0, stream_type=0):
        if not self.is_connected:
            print("[Dahua GPU] Not connected to camera!")
            return False
        if self.playID:
            print("[Dahua GPU] Stream already started!")
            return True

        # Clamp the channel to 0 for single-channel cameras or when it exceeds nChanNum
        if hasattr(self, 'device_info') and self.device_info and self.device_info.nChanNum > 0:
            if channel >= self.device_info.nChanNum:
                print(f"[Dahua GPU] Channel {channel} exceeds device channel count {self.device_info.nChanNum}. Clamping channel to 0.")
                channel = 0
            
        print(f"[Dahua GPU] Starting stream on channel {channel}...")
        play_type = SDK_RealPlayType.Realplay if stream_type == 0 else SDK_RealPlayType.Realplay_1

        # The viewer is reused across reconnects: start from a clean decoder state.
        self._drain_packets()
        self.waiting_for_keyframe = True
        self.codec = self.configured_codec
        self._codec_probe_packets = 0
        self._next_emit_t = 0.0
        with self.frame_lock:
            self.latest_frame_bgr = None
            self._stream_start_count = self.frame_count
            self._stream_start_decoded = self.decoded_count

        self.playID = self.sdk.RealPlayEx(self.loginID, channel, 0, play_type)
        if self.playID != 0:
            self.sdk.SetRealDataCallBackEx2(self.playID, self.m_RealDataCallBack, None, EM_REALDATA_FLAG.RAW_DATA)
            self.is_playing = True
            
            self.last_frame_decoded_time = time.time()
            self.t_last_fps = time.time()
            self.frames_fps = 0
            
            print("[Dahua GPU] Stream started successfully!")
            return True
        else:
            self.is_playing = False
            print(f"[Dahua GPU] Failed to start stream: {self.sdk.GetLastErrorMessage()}")
            return False

    def _drain_packets(self):
        while True:
            try:
                self.packet_queue.get_nowait()
            except queue.Empty:
                break

    def on_frame_data(self, lRealHandle, dwDataType, pBuffer, dwBufSize, param, dwUser):
        if lRealHandle == self.playID and dwDataType == 0:
            data = cast(pBuffer, POINTER(c_ubyte * dwBufSize)).contents
            raw_bytes = bytes(data)

            # Drop every non-video packet (0xf0: audio, 0xf1: metadata/IVS)
            if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) and len(raw_bytes) > 4:
                if raw_bytes[4] not in (0xfc, 0xfd):
                    return

            try:
                self.packet_queue.put_nowait(raw_bytes)
            except queue.Full:
                try:
                    self.packet_queue.get_nowait()
                    self.packet_queue.put_nowait(raw_bytes)
                except Exception:
                    pass

    @torch.no_grad()
    def decode_next_packet(self):
        import queue
        import PyNvVideoCodec as nvc
        import torch
        import torch.nn.functional as F
        import cv2
        
        try:
            raw_bytes = self.packet_queue.get(timeout=0.01)
        except queue.Empty:
            return None, False
            
        if not raw_bytes or len(raw_bytes) < 5:
            return None, False
            
        start_search = 4 if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) else 0
        is_dhav_key = (len(raw_bytes) > 4 and raw_bytes[4] == 0xfd) if start_search == 4 else False
        idx = raw_bytes.find(b'\x00\x00\x00\x01', start_search)
        prefix_len = 4
        if idx == -1:
            idx = raw_bytes.find(b'\x00\x00\x01', start_search)
            prefix_len = 3
            
        # Drop packets without a NAL start code (audio, metadata, heartbeat)
        if idx == -1 or idx + prefix_len >= len(raw_bytes):
            return None, False
            
        raw_bytes = raw_bytes[idx:]
        nal_byte = raw_bytes[prefix_len]
        h264_type = nal_byte & 0x1F
        h265_type = (nal_byte >> 1) & 0x3F
        
        # A real IDR/IRAP keyframe carries a complete intra-coded picture:
        # H.264: nal_type 5, or DHAV header type 0xfd
        # H.265: IDR/IRAP (16..21), or DHAV header type 0xfd
        is_idr_h265 = (16 <= h265_type <= 21) or is_dhav_key
        is_idr_h264 = (h264_type == 5) or is_dhav_key
        
        # Create the decoder
        if self.decoder is None:
            if self.configured_codec == 'auto':
                # AUTO mode: detect the codec from the NAL parameter sets
                detected = detect_nal_codec(raw_bytes)
                if detected is not None:
                    self.codec = detected
                    print(f"[Dahua GPU] Auto-detected stream codec: {self.codec.upper()}")
                else:
                    # No parameter set (VPS/SPS) seen yet; wait to identify the codec reliably
                    return None, False
            else:
                # CMS specifies H264/H265: use it, but if this packet carries parameter sets of
                # the OTHER codec, trust the stream (CMS misconfigured / camera changed codec);
                # a decoder with the wrong codec never produces frames.
                # Wait up to 50 packets for a parameter set (sent with every keyframe) to
                # cross-check; only then trust CMS outright.
                detected = detect_nal_codec(raw_bytes)
                if detected is None:
                    self._codec_probe_packets = getattr(self, '_codec_probe_packets', 0) + 1
                    if self._codec_probe_packets < 50:
                        return None, False
                if detected is not None and detected != self.configured_codec:
                    print(f"[Dahua GPU] WARNING: CMS video_codec={self.configured_codec.upper()} "
                          f"nhưng luồng thực tế là {detected.upper()} — dùng {detected.upper()}")
                    self.codec = detected
                else:
                    self.codec = self.configured_codec
                self._codec_probe_packets = 0

            print("[Dahua GPU] Lazy init: Setting CUDA device...")
            torch.cuda.set_device(self.gpuid)
            print("[Dahua GPU] Lazy init: CUDA device set.")
            print(f"[Dahua GPU] Lazy init: Creating PyNvVideoCodec Decoder ({self.codec.upper()})...")
            codec_id = nvc.cudaVideoCodec.HEVC if self.codec.upper() in ('HEVC', 'H265') else nvc.cudaVideoCodec.H264
            with decoding_lock:
                self.decoder = nvc.CreateDecoder(
                    gpuid=self.gpuid,
                    codec=codec_id,
                    usedevicememory=True
                )
            print("[Dahua GPU] Lazy init: Decoder created.")
            self.waiting_for_keyframe = True
            
            if self.motion_detect and self.detector is None:
                print("[Dahua GPU] Lazy init: Creating GPUMotionDetector instance...")
                from services.motion_detector import GPUMotionDetector
                self.detector = GPUMotionDetector(
                    width=640,
                    height=360,
                    threshold=self.motion_threshold,
                    alpha=self.motion_alpha,
                    min_motion_pixels=self.min_motion_pixels,
                    dtype=torch.float16
                )
                print("[Dahua GPU] Lazy init: GPUMotionDetector created.")

        # Wait for the first keyframe before decoding to avoid ghosting / corrupted pictures
        if self.waiting_for_keyframe:
            is_key = is_idr_h265 if self.codec in ('h265', 'hevc') else is_idr_h264
            if not is_key:
                # Skip this P-frame until a reference keyframe has been decoded
                return None, False
            self.waiting_for_keyframe = False
            print(f"[Dahua GPU] Keyframe acquired for {self.codec.upper()}, starting clean decode!")
        
        c_data = (c_ubyte * len(raw_bytes)).from_buffer_copy(raw_bytes)
        p_data = nvc.PacketData()
        p_data.bsl_data = cast(c_data, c_void_p).value
        p_data.bsl = len(raw_bytes)
        p_data.pts = 0
        p_data.dts = 0
        
        cpu_bgr = None
        motion_detected_flag = True
        
        try:
            with self.decode_lock:
                if self.decoder is None:
                    return None, False
                decoded_frames = self.decoder.Decode(p_data)
                if len(decoded_frames) > 0:
                    self.last_frame_decoded_time = time.time()
                    self.decoded_count += len(decoded_frames)

                    emit_frame = True
                    if self.target_fps > 0.0:
                        now_m = time.monotonic()
                        if now_m < self._next_emit_t:
                            emit_frame = False
                        else:
                            interval = 1.0 / self.target_fps
                            self._next_emit_t = max(self._next_emit_t + interval, now_m)

                    if emit_frame:
                        decoded_frame = decoded_frames[-1]
                        gpu_tensor_raw = torch.from_dlpack(decoded_frame)
                        
                        raw_height, raw_width = gpu_tensor_raw.shape[:2]
                        
                        if self.motion_detect and self.detector is not None:
                            stream_height = raw_height * 2 // 3
                            y_channel = gpu_tensor_raw[:stream_height, :]
                            
                            y_channel_4d = y_channel.float().unsqueeze(0).unsqueeze(0)
                            resized_gpu = F.interpolate(
                                y_channel_4d,
                                size=(360, 640),
                                mode='bilinear',
                                align_corners=False
                            ).squeeze()
                            
                            motion_detected_flag, _ = self.detector.detect(resized_gpu)
                        
                        if motion_detected_flag:
                            gpu_bgr = nv12_to_bgr_torch(
                                gpu_tensor_raw, raw_height * 2 // 3, raw_width,
                                max_dim=self.max_dim
                            )
                            cpu_bgr = gpu_bgr.cpu().numpy()
                        else:
                            cpu_bgr = None
                        
                        del gpu_tensor_raw
                        del decoded_frame
                del decoded_frames
            
            with self.frame_lock:
                self.motion_detected = motion_detected_flag
                if cpu_bgr is not None:
                    self.latest_frame_bgr = cpu_bgr
                    self.frame_count += 1
            
            if motion_detected_flag and cpu_bgr is not None:
                self.frames_fps += 1
                t_now = time.time()
                if t_now - self.t_last_fps >= 2.0:
                    self.fps = self.frames_fps / (t_now - self.t_last_fps)
                    self.frames_fps = 0
                    self.t_last_fps = t_now
            
            if (self.decoded_count > getattr(self, '_stream_start_decoded', 0)
                    and time.time() - self.last_frame_decoded_time > 10.0):
                raise RuntimeError("No frames decoded for 10 seconds (decoder out-of-sync)")
                
            if cpu_bgr is not None:
                # cpu_bgr was just created above and only the caller holds a reference; no second full-frame copy.
                return cpu_bgr, motion_detected_flag
            else:
                return None, motion_detected_flag
                
        except Exception as dec_err:
            err_str = str(dec_err)
            if "Decoder not initialized" in err_str or "Error code : 3" in err_str or "NvDecoder" in err_str:
                raise
            print(f"[Dahua GPU] GPU Decode error: {dec_err}. Re-creating decoder for self-recovery...")
            try:
                while not self.packet_queue.empty():
                    try:
                        self.packet_queue.get_nowait()
                    except Exception:
                        pass
                        
                with decoding_lock:
                    self.decoder = None
                    codec_id = nvc.cudaVideoCodec.HEVC if self.codec.upper() in ('HEVC', 'H265') else nvc.cudaVideoCodec.H264
                    self.decoder = nvc.CreateDecoder(
                        gpuid=self.gpuid,
                        codec=codec_id,
                        usedevicememory=True
                    )
                if self.detector is not None:
                    self.detector.reset()
                self.waiting_for_keyframe = True
                self.last_frame_decoded_time = time.time()
                print("[Dahua GPU] Decoder successfully re-created and packet queue cleared (waiting for Keyframe).")
            except Exception as rec_err:
                print(f"[Dahua GPU] Failed to re-create decoder: {rec_err}")
            return None, False

    def get_frame(self):
        with self.frame_lock:
            return self.latest_frame_bgr.copy() if self.latest_frame_bgr is not None else None

    def get_frame_with_motion(self):
        with self.frame_lock:
            frame = self.latest_frame_bgr.copy() if self.latest_frame_bgr is not None else None
            return frame, self.motion_detected

    def stop_stream(self):
        self.is_playing = False
        if self.playID:
            self.sdk.StopRealPlayEx(self.playID)
            self.playID = 0
        with decoding_lock:
            self.decoder = None
        self.detector = None
        self._drain_packets()
        with self.frame_lock:
            self.latest_frame_bgr = None
        print("[Dahua GPU] Stream stopped")

    def disconnect(self):
        self.stop_stream()
        if self.loginID:
            unregister_login(self.loginID)
            self.sdk.Logout(self.loginID)
            self.loginID = 0
            print("[Dahua GPU] Disconnected")
        self.is_connected = False

    def cleanup(self):
        # Never CLIENT_Cleanup here: it is process-wide and used to drop the stream of
        # every other Dahua camera in the process (see shutdown_sdk).
        self.disconnect()
        print("[Dahua GPU] Cleanup completed")