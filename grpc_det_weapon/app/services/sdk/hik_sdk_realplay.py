# coding=utf-8

import os
import sys
import ctypes
from ctypes import *
import cv2
import numpy as np
from services.sdk.dist.HCNetSDK import *
from services.sdk.dist.PlayCtrl import *
import threading
import gc
import atexit
from collections import deque


# ---------------------------------------------------------------------------
# HCNetSDK process lifecycle
# ---------------------------------------------------------------------------
# NET_DVR_Init / NET_DVR_Cleanup act on the WHOLE process. Viewers used to call Init in
# every constructor (one per reconnect) and Cleanup in cleanup(), which tore down the SDK
# under every other Hikvision camera in the process. Init once here, clean up once at
# exit (shutdown_sdk). PlayM4 ports stay per viewer.
_sdk_lock = threading.Lock()
_sdk_libs = None  # (Objdll, Playctrldll) once NET_DVR_Init succeeded


def ensure_sdk(dll_path):
    """Load the libraries and call NET_DVR_Init exactly once per process (thread-safe)."""
    global _sdk_libs
    with _sdk_lock:
        if _sdk_libs is not None:
            return _sdk_libs
        if 'linux' not in sys.platform:
            raise Exception(f"Unsupported platform: {sys.platform}")
        cwd = os.getcwd()
        try:
            # The SDK resolves its own dependencies relative to the working directory.
            os.chdir(dll_path)
            objdll = ctypes.cdll.LoadLibrary("./libhcnetsdk.so")
            playctrldll = ctypes.cdll.LoadLibrary("./libPlayCtrl.so")
        except Exception as e:
            raise Exception(f"Failed to load SDK libraries: {e}")
        finally:
            os.chdir(cwd)
        if not objdll.NET_DVR_Init():
            raise Exception("Failed to initialize SDK")
        sdk_path = NET_DVR_LOCAL_SDK_PATH()
        sdk_path.sPath = dll_path.encode('utf-8')
        objdll.NET_DVR_SetSDKInitCfg(2, byref(sdk_path))
        _sdk_libs = (objdll, playctrldll)
        atexit.register(shutdown_sdk)
        print("✓ HCNetSDK initialized (once per process)")
        return _sdk_libs


def shutdown_sdk():
    """NET_DVR_Cleanup for the whole process. Call once, after every reader has stopped."""
    global _sdk_libs
    with _sdk_lock:
        if _sdk_libs is not None:
            objdll = _sdk_libs[0]
            _sdk_libs = None
            objdll.NET_DVR_Cleanup()


class HIKCameraViewer:
    """
    Hikvision Camera Viewer - Cross Platform (Windows & Linux)
    """
    
    def __init__(self, dll_path='services/sdk/dist', max_frame_buffer=3):
        """Args:
            dll_path: directory containing the SDK libraries.
            max_frame_buffer: maximum number of frames kept in the buffer.
        """
        if not os.path.isabs(dll_path):
            curr_dir = os.path.dirname(os.path.abspath(__file__))
            dll_path = os.path.abspath(os.path.join(curr_dir, 'dist'))
        self.dll_path = dll_path
        self.platform = sys.platform
        self.Objdll = None
        self.Playctrldll = None
        self.PlayCtrl_Port = c_long(-1)
        self.FuncDecCB = None
        self.funcRealDataCallBack = None
        
        self.lUserId = -1
        self.lRealPlayHandle = -1
        
        self.frame_buffer = deque(maxlen=max_frame_buffer)
        self.frame_lock = threading.Lock()
        self.frame_count = 0
        self.is_connected = False
        self.is_streaming = False
        
        self.gc_counter = 0
        self.gc_interval = 100
        
        self.Objdll, self.Playctrldll = ensure_sdk(self.dll_path)
        self._init_sdk()
    
    def _load_linux_dependencies(self):
        """Load the dependent shared libraries on Linux."""
        try:
            dep_libs = [
                'libanalyzedata.so',
                'libAudioRender.so',
                'libHCCore.so',
                'libhpr.so',
                'libHCPreview.so',
                'libSuperRender.so'
            ]
            
            for lib in dep_libs:
                lib_path = os.path.join(self.dll_path, lib)
                if os.path.exists(lib_path):
                    try:
                        ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                        print(f"Loaded dependency: {lib}")
                    except Exception as e:
                        print(f"Failed to load dependency {lib}: {e}")
                        pass
        except Exception as e:
            print(f"Warning: Some dependencies may not be loaded: {e}")
    
    def _init_sdk(self):
        """Per-viewer setup: a PlayM4 decode port. The SDK itself is initialised once in ensure_sdk()."""
        if not self.Playctrldll.PlayM4_GetPort(byref(self.PlayCtrl_Port)):
            raise Exception("Failed to get playback port")
        
        print("✓ SDK initialized")
    
    def _dec_callback(self, nPort, pBuf, nSize, pFrameInfo, nUser, nReserved2):
        """Decode callback: handles a decoded frame."""
        if pFrameInfo.contents.nType == 3:  # YUV frame data
            try:
                nWidth = pFrameInfo.contents.nWidth
                nHeight = pFrameInfo.contents.nHeight
                yuv_size = nWidth * nHeight * 3 // 2
                
                yuv_buffer = string_at(pBuf, yuv_size)
                yuv_array = np.frombuffer(yuv_buffer, dtype=np.uint8)
                yuv_frame = yuv_array.reshape((nHeight * 3 // 2, nWidth))
                bgr_frame = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2BGR_YV12)
                
                with self.frame_lock:
                    self.frame_buffer.append(bgr_frame)
                    self.frame_count += 1
                    
                    self.gc_counter += 1
                    if self.gc_counter >= self.gc_interval:
                        gc.collect()
                        self.gc_counter = 0
                    
            except Exception as e:
                print(f"Error in decode callback: {e}")
    
    def _realdata_callback(self, lPlayHandle, dwDataType, pBuffer, dwBufSize, pUser):
        """Callback receiving stream data."""
        if dwDataType == NET_DVR_SYSHEAD:
            self.Playctrldll.PlayM4_SetStreamOpenMode(self.PlayCtrl_Port, 0)
            
            if self.Playctrldll.PlayM4_OpenStream(
                self.PlayCtrl_Port, pBuffer, dwBufSize, 1024*1024
            ):
                self.FuncDecCB = DECCBFUNWIN(self._dec_callback)
                self.Playctrldll.PlayM4_SetDecCallBackExMend(
                    self.PlayCtrl_Port, self.FuncDecCB, None, 0, None
                )
                
                if self.Playctrldll.PlayM4_Play(self.PlayCtrl_Port, 0):
                    print('✓ Stream playback started')
                else:
                    print('✗ Failed to start playback')
            else:
                print('✗ Failed to open stream')
                
        elif dwDataType == NET_DVR_STREAMDATA:
            self.Playctrldll.PlayM4_InputData(self.PlayCtrl_Port, pBuffer, dwBufSize)
    
    def connect(self, ip, port, username, password):
        """Connect to the camera."""
        if self.is_connected:
            print("⚠ Already connected. Disconnect first.")
            return False
        
        print(f"\n[Connect] Connecting to {ip}:{port}...")
        
        struLoginInfo = NET_DVR_USER_LOGIN_INFO()
        struLoginInfo.bUseAsynLogin = 0
        struLoginInfo.sDeviceAddress = bytes(ip, "ascii")
        struLoginInfo.wPort = port
        struLoginInfo.sUserName = bytes(username, "ascii")
        struLoginInfo.sPassword = bytes(password, "ascii")
        struLoginInfo.byLoginMode = 0
        
        struDeviceInfoV40 = NET_DVR_DEVICEINFO_V40()
        self.lUserId = self.Objdll.NET_DVR_Login_V40(
            byref(struLoginInfo), byref(struDeviceInfoV40)
        )
        
        if self.lUserId < 0:
            error_code = self.Objdll.NET_DVR_GetLastError()
            print(f"✗ Connection failed (error code: {error_code})")
            return False
        
        self.is_connected = True
        print(f"✓ Connected successfully (UserID: {self.lUserId})")
        return True
    
    def disconnect(self):
        """Disconnect."""
        if not self.is_connected:
            print("⚠ Not connected")
            return
        
        if self.is_streaming:
            self.stop_stream()
        
        if self.lUserId >= 0:
            self.Objdll.NET_DVR_Logout(self.lUserId)
            print("✓ Disconnected")
        
        self.lUserId = -1
        self.is_connected = False
    
    def start_stream(self, channel=1, stream_type=0):
        """Start streaming."""
        if not self.is_connected:
            print("✗ Not connected. Call connect() first.")
            return False
        
        if self.is_streaming:
            print("⚠ Already streaming. Stop current stream first.")
            return False
        
        print(f"\n[Stream] Starting stream (Channel: {channel}, Type: {stream_type})...")
        
        preview_info = NET_DVR_PREVIEWINFO()
        preview_info.hPlayWnd = 0
        preview_info.lChannel = channel
        preview_info.dwStreamType = stream_type
        preview_info.dwLinkMode = 0
        preview_info.bBlocked = 1
        preview_info.dwDisplayBufNum = 15
        
        self.funcRealDataCallBack = REALDATACALLBACK(self._realdata_callback)
        
        self.lRealPlayHandle = self.Objdll.NET_DVR_RealPlay_V40(
            self.lUserId, byref(preview_info), self.funcRealDataCallBack, None
        )
        
        if self.lRealPlayHandle < 0:
            error_code = self.Objdll.NET_DVR_GetLastError()
            print(f"✗ Failed to start stream (error code: {error_code})")
            return False
        
        self.is_streaming = True
        print("✓ Stream started")
        return True
    
    def stop_stream(self):
        """Stop streaming."""
        if not self.is_streaming:
            print("⚠ Not streaming")
            return
        
        print("\n[Stop] Stopping stream...")
        
        if self.lRealPlayHandle >= 0:
            self.Objdll.NET_DVR_StopRealPlay(self.lRealPlayHandle)
        
        if self.PlayCtrl_Port.value > -1:
            self.Playctrldll.PlayM4_Stop(self.PlayCtrl_Port)
            self.Playctrldll.PlayM4_CloseStream(self.PlayCtrl_Port)
        
        self.lRealPlayHandle = -1
        self.is_streaming = False
        
        with self.frame_lock:
            self.frame_buffer.clear()
        
        gc.collect()
        print("✓ Stream stopped")
    
    def get_frame(self):
        """Return the latest frame."""
        with self.frame_lock:
            if len(self.frame_buffer) > 0:
                return self.frame_buffer[-1].copy()
            return None
    
    def get_frame_seq(self):
        """Return (frame_bgr, seq). ``seq`` is frame_count, so the caller can tell a NEW
        frame from the previous one (get_frame() does not clear the buffer). Analysing
        the same frame repeatedly pulls the background model towards it, shrinks the
        difference image and raises the effective alpha, so motion gets missed.
        """
        with self.frame_lock:
            if len(self.frame_buffer) > 0:
                return self.frame_buffer[-1].copy(), self.frame_count
            return None, self.frame_count

    def is_frame_available(self):
        """Return True if a frame is available."""
        with self.frame_lock:
            return len(self.frame_buffer) > 0
    
    def get_frame_count(self):
        """Return the number of frames received."""
        return self.frame_count
    
    def cleanup(self):
        """Release resources."""
        print("\n[Cleanup] Releasing resources...")
        
        if self.is_streaming:
            self.stop_stream()
        
        if self.is_connected:
            self.disconnect()
        
        if self.PlayCtrl_Port.value > -1:
            self.Playctrldll.PlayM4_FreePort(self.PlayCtrl_Port)
            self.PlayCtrl_Port = c_long(-1)
        
        # Never NET_DVR_Cleanup here: it is process-wide (see shutdown_sdk).

        with self.frame_lock:
            self.frame_buffer.clear()
        
        gc.collect()
        print("✓ Cleanup complete")
    
    def __del__(self):
        """Destructor"""
        try:
            self.cleanup()
        except Exception:
            pass
