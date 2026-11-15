# coding=utf-8
import cv2
import numpy as np
import threading
import time
import subprocess
import os
import re
import logging
from ctypes import *
from NetSDK.NetSDK import NetClient
from NetSDK.SDK_Callback import fDisConnect, fHaveReConnect, fRealDataCallBackEx2
from NetSDK.SDK_Enum import SDK_RealPlayType, EM_LOGIN_SPAC_CAP_TYPE, EM_REALDATA_FLAG
from NetSDK.SDK_Struct import (C_LLONG, NET_IN_LOGIN_WITH_HIGHLEVEL_SECURITY,
                              NET_OUT_LOGIN_WITH_HIGHLEVEL_SECURITY, LOG_SET_PRINT_INFO)

logger = logging.getLogger(__name__)
sdk_login_lock = threading.Lock()


def detect_nal_codec(raw_bytes: bytes):
    """
    Phát hiện chuẩn xác định dạng codec (H.264 hoặc H.265 / HEVC) từ NAL bitstream header.
    Quy tắc phân định chuẩn ISO/IEC 14496-10 (AVC) và ISO/IEC 23008-2 (HEVC):
    1. H.265 (HEVC) Parameter Sets:
       - VPS (Video Parameter Set, nal_type=32): byte0 = 0x40/0x41, byte1 có temporal_id != 0.
       - SPS (nal_type=33): byte0 = 0x42/0x43, byte1 có temporal_id != 0.
       - PPS (nal_type=34): byte0 = 0x44/0x45, byte1 có temporal_id != 0.
    2. H.264 (AVC) Parameter Sets:
       - SPS (nal_type=7): (byte0 & 0x1F) == 7.
       - PPS (nal_type=8): (byte0 & 0x1F) == 8.
    3. IDR frames fallback:
       - H.265 IDR (nal_type=19, 20): byte0 chẵn (0x26 hoặc 0x28) và byte1 == 0x01.
       - H.264 IDR (nal_type=5): (byte0 & 0x1F) == 5.
    """
    if not raw_bytes or len(raw_bytes) < 6:
        return None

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

        # 1. H.265 Parameter Sets (VPS=32, SPS=33, PPS=34)
        if h265_type in (32, 33, 34) and (b0 & 0x81) == 0 and b1 == 0x01:
            return 'h265'

        # 2. H.264 Parameter Sets (SPS=7, PPS=8)
        if (b0 & 0x80) == 0 and h264_type in (7, 8) and not (b0 == 0x28 and b1 == 0x01):
            h264_ps = True

        # 3./4. IDR slice
        if idr_guess is None:
            if h265_type in (19, 20) and (b0 & 0x81) == 0 and b1 == 0x01:
                idr_guess = 'h265'
            elif (b0 & 0x80) == 0 and h264_type == 5:
                idr_guess = 'h264'

    if h264_ps:
        return 'h264'
    return idr_guess


class DahuaCameraViewer:
    def __init__(self, codec='auto'):
        self.loginID = C_LLONG()
        self.playID = C_LLONG()
        self.sdk = NetClient()
        self.codec = (codec or 'auto').lower() if codec else 'auto'
        self.m_DisConnectCallBack = fDisConnect(self.on_disconnect)
        self.m_ReConnectCallBack = fHaveReConnect(self.on_reconnect)
        self.m_RealDataCallBack = fRealDataCallBackEx2(self.on_frame_data)
        self.frame_lock = threading.Lock()
        self.is_connected = False
        self.is_playing = False
        self.current_frame = None
        self.frame_count = 0
        self.ffmpeg_process = None
        self.frame_width = None
        self.frame_height = None
        self.resolution_event = threading.Event()
        self.pending_packets = []
        self.decoder_ready = threading.Event()
        self.device_info = None
        self.current_codec = None

        self.sdk.InitEx(self.m_DisConnectCallBack)
        self.sdk.SetAutoReconnect(self.m_ReConnectCallBack)

    def connect(self, ip, port, username, password):
        logger.info("[dha_sdk] Connecting to %s:%s (codec=%s)...", ip, port, self.codec)
        if self.loginID:
            logger.info("[dha_sdk] Already connected!")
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
            logger.info("[dha_sdk] Connected successfully! Channels: %s", device_info.nChanNum)
            return True
        else:
            logger.error("[dha_sdk] Connection failed: %s", error_msg)
            return False

    def start_stream(self, channel=0, stream_type=0):
        if not self.is_connected:
            logger.warning("[dha_sdk] Not connected to camera!")
            return False
        if self.playID:
            logger.info("[dha_sdk] Stream already started!")
            return True

        # Tự động clamp channel về 0 nếu camera đơn kênh hoặc channel vượt quá nChanNum
        if hasattr(self, 'device_info') and self.device_info and self.device_info.nChanNum > 0:
            if channel >= self.device_info.nChanNum:
                logger.info("[dha_sdk] Channel %d exceeds device channel count %d. Clamping to 0.",
                            channel, self.device_info.nChanNum)
                channel = 0

        logger.info("[dha_sdk] Starting stream on channel %d (codec=%s)...", channel, self.codec)
        play_type = SDK_RealPlayType.Realplay if stream_type == 0 else SDK_RealPlayType.Realplay_1
        self.playID = self.sdk.RealPlayEx(self.loginID, channel, 0, play_type)

        if self.playID != 0:
            self.sdk.SetRealDataCallBackEx2(self.playID, self.m_RealDataCallBack, None, EM_REALDATA_FLAG.RAW_DATA)
            self.is_playing = True
            self.pending_packets = []

            if self.codec != 'auto':
                self.setup_decoder(codec_hint=self.codec)
                self.decoder_ready.set()
            else:
                self.decoder_ready.clear()
                logger.info("[dha_sdk] Waiting for first video packet to auto-detect codec for FFmpeg...")
            return True
        else:
            self.is_playing = False
            logger.error("[dha_sdk] Failed to start stream: %s", self.sdk.GetLastErrorMessage())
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

            cmd = ['ffmpeg', '-hwaccel', 'none'] + input_opts + [
                '-i', 'pipe:0', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                '-an', '-loglevel', 'info', 'pipe:1'
            ]
            self.current_codec = codec_lower
            logger.info("[dha_sdk] Setting up FFmpeg decoder for stream (format=%s)...", input_opts[1])

            self.ffmpeg_process = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            self.resolution_parser_thread = threading.Thread(target=self._parse_ffmpeg_resolution, daemon=True)
            self.resolution_parser_thread.start()
            self.decoder_thread = threading.Thread(target=self.decode_frames, daemon=True)
            self.decoder_thread.start()
        except FileNotFoundError:
            logger.error("❌ FATAL ERROR: 'ffmpeg' command not found.")
            self.is_playing = False
        except Exception as e:
            logger.error("Failed to setup decoder: %s", e)
            self.is_playing = False

    def _parse_ffmpeg_resolution(self):
        res_pattern = re.compile(r'Video:.*, (\d{2,})x(\d{2,})')
        resolution_found = False

        for line in iter(self.ffmpeg_process.stderr.readline, b''):
            if not self.is_playing:
                break
            line_str = line.decode('utf-8', errors='ignore')

            if not resolution_found:
                match = res_pattern.search(line_str)
                if match:
                    self.frame_width = int(match.group(1))
                    self.frame_height = int(match.group(2))
                    logger.info("✅ [dha_sdk] Resolution detected: %dx%d (%s)",
                                self.frame_width, self.frame_height, self.current_codec)
                    self.resolution_event.set()
                    resolution_found = True

        if not resolution_found and not self.resolution_event.is_set():
            logger.warning("[dha_sdk] FFmpeg process exited before resolution could be determined.")
            self.resolution_event.set()

    def decode_frames(self):
        if not self.resolution_event.wait(timeout=20):
            logger.error("❌ Timed out waiting for resolution với codec '%s'.", self.current_codec)
            self.is_playing = False
            return

        if not self.frame_width or not self.frame_height:
            logger.error("❌ Không xác định được kích thước khung hình (%sx%s).",
                         self.frame_width, self.frame_height)
            self.is_playing = False
            return

        bytes_per_frame = self.frame_width * self.frame_height * 3
        while self.is_playing and self.ffmpeg_process:
            try:
                frame_data = self.ffmpeg_process.stdout.read(bytes_per_frame)
                if len(frame_data) == bytes_per_frame:
                    frame = np.frombuffer(frame_data, dtype=np.uint8)
                    frame = frame.reshape((self.frame_height, self.frame_width, 3))
                    with self.frame_lock:
                        self.current_frame = frame.copy()
                        self.frame_count += 1
                elif len(frame_data) == 0 and self.ffmpeg_process.poll() is not None:
                    logger.warning("[dha_sdk] FFmpeg process has terminated. Stopping decoder.")
                    break
                else:
                    time.sleep(0.001)
            except Exception as e:
                logger.error("[dha_sdk] Decode error: %s", e)
                break

    def stop_stream(self):
        if self.playID:
            self.sdk.StopRealPlayEx(self.playID)
            self.playID = 0
        self.is_playing = False
        self.decoder_ready.clear()
        self.pending_packets.clear()
        if self.ffmpeg_process:
            try:
                if self.ffmpeg_process.stdin:
                    self.ffmpeg_process.stdin.close()
                self.ffmpeg_process.terminate()
                self.ffmpeg_process.wait(timeout=2)
            except Exception as e:
                logger.warning("Error closing ffmpeg process: %s", e)
            self.ffmpeg_process = None
        logger.info("[dha_sdk] Stream stopped")

    def disconnect(self):
        self.stop_stream()
        if self.loginID:
            self.sdk.Logout(self.loginID)
            self.loginID = 0
            self.is_connected = False
            logger.info("[dha_sdk] Disconnected")

    def cleanup(self):
        self.disconnect()

    def on_disconnect(self, lLoginID, pchDVRIP, nDVRPort, dwUser):
        logger.warning("[dha_sdk] Camera disconnected!")
        self.is_connected = False

    def on_reconnect(self, lLoginID, pchDVRIP, nDVRPort, dwUser):
        logger.info("[dha_sdk] Camera reconnected!")
        self.is_connected = True

    def on_frame_data(self, lRealHandle, dwDataType, pBuffer, dwBufSize, param, dwUser):
        if lRealHandle == self.playID and dwDataType == 0 and self.is_playing:
            data = cast(pBuffer, POINTER(c_ubyte * dwBufSize)).contents
            raw_bytes = bytes(data)

            # Lọc bỏ hoàn toàn các gói không phải video (0xf0: audio, 0xf1: metadata/IVS)
            if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) and len(raw_bytes) > 4:
                if raw_bytes[4] not in (0xfc, 0xfd):
                    return

            start_search = 4 if (raw_bytes.startswith(b'DHAV') or raw_bytes.startswith(b'dhav')) else 0
            idx = raw_bytes.find(b'\x00\x00\x00\x01', start_search)
            if idx == -1:
                idx = raw_bytes.find(b'\x00\x00\x01', start_search)
            if idx != -1:
                raw_bytes = raw_bytes[idx:]

            # Tự động nhận diện codec nếu đang ở chế độ auto
            if not self.decoder_ready.is_set():
                detected = detect_nal_codec(raw_bytes)
                if detected is not None:
                    detected_codec = 'hevc' if detected == 'h265' else 'h264'
                    logger.info("✅ [dha_sdk] Auto-detected stream codec for FFmpeg: %s", detected.upper())
                else:
                    self.pending_packets.append(raw_bytes)
                    if len(self.pending_packets) > 50:
                        detected_codec = 'h264'
                        logger.info("[dha_sdk] Inconclusive NALs after 50 packets, defaulting to H.264 for FFmpeg...")
                    else:
                        return

                self.setup_decoder(codec_hint=detected_codec)
                self.decoder_ready.set()
                for p in self.pending_packets:
                    if self.ffmpeg_process and self.ffmpeg_process.stdin and not self.ffmpeg_process.stdin.closed:
                        try:
                            self.ffmpeg_process.stdin.write(p)
                        except Exception:
                            pass
                self.pending_packets.clear()

            if self.ffmpeg_process and self.ffmpeg_process.stdin and not self.ffmpeg_process.stdin.closed:
                try:
                    self.ffmpeg_process.stdin.write(raw_bytes)
                    self.ffmpeg_process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                except Exception as e:
                    logger.warning("Error writing to ffmpeg stdin: %s", e)

    def get_frame(self):
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
