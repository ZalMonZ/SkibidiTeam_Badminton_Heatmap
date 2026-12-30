import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from collections import deque
from datetime import datetime
import importlib
import importlib.util
import json
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

# ==============================================================================
# TỰ ĐỘNG KIỂM TRA & HỖ TRỢ CÀI THƯ VIỆN (FAILSAFE TRƯỚC KHI IMPORT)
# ==============================================================================
_REQUIRED_PKGS = [
    ("cv2", "opencv-python>=4.8"),
    ("numpy", "numpy>=1.24"),
    ("matplotlib", "matplotlib>=3.7"),
    ("PIL", "Pillow>=10.0"),
    ("torch", "torch>=2.0"),
    ("torchvision", "torchvision>=0.15"),
]

def _kiem_tra_va_cai_thu_vien():
    """Kiểm tra thư viện cần thiết; nếu thiếu sẽ hỏi xác nhận rồi tự cài bằng đúng sys.executable."""
    if sys.version_info < (3, 10):
        print(f"[CẢNH BÁO] Bạn đang dùng Python {sys.version.split()[0]}. Khuyến nghị Python 3.10+ (tốt nhất 3.11–3.12).")

    missing = [(mod, spec) for mod, spec in _REQUIRED_PKGS if importlib.util.find_spec(mod) is None]
    if not missing:
        return

    print("\n" + "=" * 68)
    print("  PHÁT HIỆN THIẾU THƯ VIỆN CẦN THIẾT — Skibidi Team")
    print("=" * 68)
    print(f"Python đang chạy: {sys.executable}")
    print("Các thư viện còn thiếu:")
    for mod, spec in missing:
        print(f"  - {spec}  (import '{mod}')")

    miss_specs = [spec for _, spec in missing]
    torch_pkgs = [s for s in miss_specs if s.startswith(("torch>=", "torchvision>="))]
    other_pkgs = [s for s in miss_specs if s not in torch_pkgs]
    has_nvidia = shutil.which("nvidia-smi") is not None

    use_cpu_torch = False
    if torch_pkgs and not has_nvidia:
        print("\nKhông phát hiện GPU NVIDIA (nvidia-smi).")
        print("  [1] Cài PyTorch bản CPU nhẹ (~200 MB, khuyên dùng) — mặc định")
        print("  [2] Cài PyTorch bản mặc định từ PyPI (nặng hơn)")

    cmds = []
    if other_pkgs:
        cmds.append([sys.executable, "-m", "pip", "install", *other_pkgs])

    if not sys.stdin or not sys.stdin.isatty():
        if torch_pkgs:
            cmds.append([sys.executable, "-m", "pip", "install", *torch_pkgs])
        print("\n[Không ở chế độ tương tác] Vui lòng tự chạy lệnh sau trong terminal:")
        for c in cmds:
            print("  " + " ".join(f'"{x}"' if " " in x else x for x in c))
        raise SystemExit(1)

    ans = input("\nBạn có muốn tự động cài các thư viện còn thiếu ngay bây giờ? [y/N]: ").strip().lower()
    if ans not in ("y", "yes", "co", "có", "c"):
        print("Đã hủy cài đặt tự động. Bạn có thể tự cài bằng: "
              f'"{sys.executable}" -m pip install -r requirements.txt')
        raise SystemExit(1)

    if torch_pkgs:
        if not has_nvidia:
            ch = input("Chọn bản PyTorch [1 = CPU nhẹ (mặc định) / 2 = PyPI mặc định]: ").strip()
            use_cpu_torch = (ch != "2")
        if use_cpu_torch:
            cmds.append([
                sys.executable, "-m", "pip", "install",
                *torch_pkgs, "--index-url", "https://download.pytorch.org/whl/cpu",
            ])
        else:
            cmds.append([sys.executable, "-m", "pip", "install", *torch_pkgs])

    if importlib.util.find_spec("pip") is None:
        print("\n[LỖI] Python hiện tại chưa có pip. Hãy thử chạy:")
        print(f'  "{sys.executable}" -m ensurepip --upgrade')
        raise SystemExit(1)

    for cmd in cmds:
        print("\n>>> Đang chạy:", " ".join(f'"{x}"' if " " in x else x for x in cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            print("\n[LỖI] Cài đặt thất bại (mã lỗi:", rc, "). Gợi ý khắc phục:")
            print("  1. Kiểm tra kết nối Internet / tắt VPN hoặc proxy công ty.")
            print("  2. Nếu báo lỗi quyền (Permission denied), thêm cờ --user vào lệnh pip ở trên.")
            print(f'  3. Hoặc chạy thủ công: "{sys.executable}" -m pip install -r requirements.txt')
            raise SystemExit(rc)

    importlib.invalidate_caches()
    print("\n[HOÀN TẤT] Đã cài xong thư viện! Đang khởi động chương trình...\n")

_kiem_tra_va_cai_thu_vien()

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError as e:
    print(f"\n[LỖI] Thiếu tkinter ({e}).")
    print("Trên Windows: mở bộ cài Python từ python.org → Modify → tick chọn 'tcl/tk and IDLE'.")
    raise SystemExit(1)

try:
    import cv2
    import matplotlib.cm as cm
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageTk
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:
    print(f"\n[LỖI] Không thể nạp thư viện sau khi kiểm tra ({e}).")
    print(f'Hãy thử cài lại sạch: "{sys.executable}" -m pip install --upgrade --force-reinstall -r requirements.txt')
    raise SystemExit(1)

# ==============================================================================
# CẤU HÌNH CHUNG
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = r""
OUTPUT_DIR = BASE_DIR / "outputs"
THU_MUC_DU_LIEU = BASE_DIR / "du_lieu"
LOP = ["0_nen", "1_vdv"]
FILE_MODEL = BASE_DIR / "weights" / "cnn_vdv.pt"
FILE_FASTER_RCNN_NAME = "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
FILE_FASTER_RCNN_PATHS = (BASE_DIR / "weights" / FILE_FASTER_RCNN_NAME, BASE_DIR / FILE_FASTER_RCNN_NAME)
TEAM_NAME = "Skibidi Team"
LOGO_PATH = BASE_DIR / "assets" / "skibidi_logo.png"
FILE_DIEM_CHAN = BASE_DIR / "diem_chan.npy"
FILE_HEAT = BASE_DIR / "heat.npy"
FILE_HEATMAP = BASE_DIR / "heatmap.png"

# Kích thước nửa sân cầu lông chuẩn BWF (m). Gốc (0, 0): biên đơn trái gặp lưới
RONG_DON, RONG_DOI, DAI_NUA_SAN = 5.18, 6.10, 6.70
GIAO_CAU_NGAN, GIAO_CAU_DAI_DOI = 1.98, DAI_NUA_SAN - 0.76
LE_DOI = (RONG_DOI - RONG_DON) / 2  # 0.46 m

# Thứ tự 4 góc: 1. cột lưới trái → 2. cột lưới phải → 3. đáy phải → 4. đáy trái
GOC_SAN = np.float32([
    [-LE_DOI, 0.0], [RONG_DON + LE_DOI, 0.0],
    [RONG_DON + LE_DOI, DAI_NUA_SAN], [-LE_DOI, DAI_NUA_SAN],
])
# 5 vạch dọc (trục y đổi), 3 vạch ngang (trục x đổi) = 8 vạch trắng nửa sân BWF (không lấy lưới)
VACH_SAN_M = [
    (-LE_DOI, 0.0, -LE_DOI, DAI_NUA_SAN),
    (0.0, 0.0, 0.0, DAI_NUA_SAN),
    (RONG_DON, 0.0, RONG_DON, DAI_NUA_SAN),
    (RONG_DON + LE_DOI, 0.0, RONG_DON + LE_DOI, DAI_NUA_SAN),
    (-LE_DOI, GIAO_CAU_NGAN, RONG_DON + LE_DOI, GIAO_CAU_NGAN),
    (-LE_DOI, GIAO_CAU_DAI_DOI, RONG_DON + LE_DOI, GIAO_CAU_DAI_DOI),
    (-LE_DOI, DAI_NUA_SAN, RONG_DON + LE_DOI, DAI_NUA_SAN),
    (RONG_DON / 2, GIAO_CAU_NGAN, RONG_DON / 2, DAI_NUA_SAN),
]
VACH_DOC_IDX = {0, 1, 2, 3, 7}

# Ma trận heatmap (rows = dọc từ lưới xuống đáy, cols = ngang trái sang phải)
KICH_THUOC_O = 0.1
HEATMAP_SCOPES = {
    "singles": {
        "label": "Chỉ trong sân đơn (67×52 ô)", "x_min": 0.0, "x_max": 5.20, "y_min": 0.0, "y_max": 6.70,
        "clip_x": (0.0, RONG_DON), "clip_y": (0.0, DAI_NUA_SAN), "rows": 67, "cols": 52,
        "pad_x": (-LE_DOI - 0.3, RONG_DON + LE_DOI + 0.3), "pad_y": (-0.35, DAI_NUA_SAN + 0.3),
    },
    "full": {
        "label": "Cả sân + vùng ngoài vạch (72×67 ô)", "x_min": -0.75, "x_max": 5.95, "y_min": 0.0, "y_max": 7.20,
        "clip_x": (-0.75, 5.93), "clip_y": (0.0, 7.20), "rows": 72, "cols": 67,
        "pad_x": (-0.95, 6.15), "pad_y": (-0.35, 7.45),
    },
}
DETECTOR_LABELS = {
    "auto": "auto — Tự chọn (ưu tiên FasterRCNN)",
    "rcnn": "rcnn — FasterRCNN (pretrained COCO)",
    "cnn":  "cnn — CNN2Lop (nhóm tự train)",
}
DEVICE_LABELS = {
    "auto": "auto — Tự chọn GPU / CPU",
    "cuda": "cuda — Card đồ họa NVIDIA GPU",
    "cpu":  "cpu — Bộ xử lý CPU",
}
DEFAULT_HEATMAP_SCOPE = "singles"
DET_CLIP_X = HEATMAP_SCOPES["full"]["clip_x"]
DET_CLIP_Y = HEATMAP_SCOPES["full"]["clip_y"]

MAX_CANH_KHUNG = 1080
SO_GIAY = 600
HEATMAP_UPDATE_EVERY = 15
SO_VDV_TOI_DA = 1
NGUONG_PHAT_HIEN = 0.50
NGUONG_KHAC = 26
DT_MIN = 900
SO_FRAME_LAY = 800
CO_ANH, SO_EPOCH = 64, 20
STRIDE_CPU = 2
MAX_JUMP_M_PER_FRAME = 1.2
RPN_PRE_NMS, RPN_POST_NMS = 60, 30        # Giới hạn số vùng đề xuất (RPN) giữ lại để FasterRCNN chạy nhanh hơn trên sân ít người
RCNN_ROI_SCORE_THR, RCNN_DET_PER_IMG = 0.45, 20  # Lọc sớm box điểm thấp & số box tối đa trả về mỗi ảnh roi_heads
VEL_DAMP, VEL_CAP_M = 0.7, 0.14           # Ngoại suy vận tốc có cản khi CPU stride >= 2
MEDIAN_BG_SAMPLES = 7                     # Số khung lấy mẫu nền trung vị cho Motion+CNN2Lop
CUDA_CO_SAN = torch.cuda.is_available()
CPU_TORCH_THREADS = min(6, max(1, (os.cpu_count() or 4) // 2))
THIET_BI = "cuda" if CUDA_CO_SAN else "cpu"
CHU = cv2.FONT_HERSHEY_SIMPLEX

# Tham số xác minh góc quay (chịu pan/tilt/zoom nhẹ, chặn góc quay khác & replay)
NCC_REF_GIU = 0.46                        # Độ tương đồng độ sáng (NCC) tối thiểu trên toàn khung so với ảnh mẫu
NCC_GRAD_MIN = 0.30                       # Độ tương đồng cấu trúc cạnh/biên (Sobel) tối thiểu bên trong vùng sân
NCC_BG_GIU = 0.46                         # Độ tương đồng NCC tối thiểu ở nền ngoài sân (chặn góc quay đối diện 180°)
AB_BG_MED_GIU = 10.5                      # Sai lệch màu Lab (kênh a, b) trung vị tối đa ngoài sân (chặn đổi màu phông/cảnh mờ)
SO_FRAME_XAC_NHAN = 2                     # Số frame hợp lệ liên tiếp cần có trước khi bật lại tracking sau khi mất sân
# Theme GUI
UI_THEME = {
    "font_title": ("Segoe UI", 14, "bold"), "font_section": ("Segoe UI", 10, "bold"),
    "font_body": ("Segoe UI", 9), "font_small": ("Segoe UI", 8), "font_mono": ("Consolas", 9),
    "warn_fg": "#9a3412", "warn_bg": "#ffedd5", "ok_fg": "#166534", "ok_bg": "#ecfdf5",
    "hint_fg": "#b91c1c", "muted_fg": "#475569", "pad": 10,
}

# Hằng số tạo sẵn 1 lần ngoài vòng lặp để chạy nhanh hơn (không khởi tạo lại mỗi frame)
_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))     # Xóa nhiễu chấm trắng li ti khi tách nền chuyển động (Motion+CNN2Lop)
_K_CLOSE = np.ones((23, 11), np.uint8)                              # Nối các mảnh rời của cùng 1 VĐV (đầu, thân, chân) thành một khối liền
_K_TOPHAT = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))     # Bộ lọc Top-Hat làm nổi vạch sân trắng (mỏng, sáng) trên nền thảm tối hơn
_K_VIEN = np.ones((5, 5), np.uint8)                                 # Co nhẹ mặt nạ biên (erode) khi ghép nền nen_canvas để tránh viền đen/nhiễu
_K_DILATE_SAN = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))   # Nới rộng nhẹ mặt nạ sân khi xác minh góc quay để bao luôn cả đường biên trắng
_TOPHAT_PAD = 48                                                    # Đệm viền (px) quanh 4 góc sân khi cắt vùng Top-Hat (đủ khi vạch dịch <= 38 px)
_OFF_BAM = np.arange(-16, 17, dtype=np.float32)                     # Khoảng pixel quét vuông góc sang trái/phải khi bám vạch trắng (-16..+16 px)
_OFF_KT = np.arange(-12, 13, dtype=np.float32)                      # Khoảng pixel quét vuông góc sang trái/phải khi kiểm tra khớp vạch (-12..+12 px)
_TS_BAM = np.linspace(0.08, 0.92, 12)                               # 12 vị trí lấy mẫu dọc mỗi vạch khi bám vạch (chừa 2 đầu tránh góc giao nhiễu)
_TS_KT = np.linspace(0.06, 0.94, 14)                                # 14 vị trí lấy mẫu dọc mỗi vạch khi đánh giá khớp vạch BWF
_HM_CV_CACHE = {}                                                   # Bộ đệm lưu nền sân tĩnh + thanh màu của OpenCV Live Heatmap (vẽ nhanh ~1.5 ms)

# ==============================================================================
# PHẦN 1: TIỆN ÍCH FILE, THIẾT BỊ, THỜI LƯỢNG & PREFETCH VIDEO
# ==============================================================================
def _giai_quyet_thiet_bi(chon="auto"):
    chon = (chon or "auto").strip().lower()
    if chon == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if chon == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise ValueError("Máy này không có CUDA khả dụng. Hãy chọn 'cpu' hoặc 'auto'.")
    if chon == "cpu":
        return "cpu"
    raise ValueError(f"Thiết bị không hợp lệ: {chon}")

def _trong_vung_phat_hien(sx, sy):
    return (DET_CLIP_X[0] <= sx <= DET_CLIP_X[1]) and (DET_CLIP_Y[0] <= sy <= DET_CLIP_Y[1])

def _doc_anh(duong_dan):
    try:
        data = np.fromfile(str(duong_dan), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except Exception:
        return cv2.imread(str(duong_dan))

def _luu_anh(duong_dan, anh):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(duong_dan.suffix or ".jpg", anh)
    if ok:
        buf.tofile(str(duong_dan))
    return ok

def _atomic_write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

def _atomic_torch_save(state_dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(state_dict, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

def _dinh_dang_thoi_gian(giay):
    gio, rem = divmod(max(0, int(round(giay))), 3600)
    phut, s = divmod(rem, 60)
    return f"{gio:d}:{phut:02d}:{s:02d}" if gio > 0 else f"{phut:02d}:{s:02d}"

def _parse_thoi_gian(chuoi):
    """Chấp nhận số giây hoặc 'mm:ss' / 'h:mm:ss', chặn NaN/inf/âm/giây>=60."""
    s = str(chuoi or "").strip()
    if not s:
        return 0.0
    if ":" not in s:
        val = float(s)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"Thời gian bắt đầu không hợp lệ: '{s}'")
        return val
    parts = s.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Định dạng thời gian không hợp lệ: '{s}'")
    nums = [float(p) for p in parts]
    if any(not math.isfinite(n) or n < 0 for n in nums):
        raise ValueError(f"Thời gian không hợp lệ: '{s}'")
    if (len(nums) == 2 and nums[1] >= 60) or (len(nums) == 3 and (nums[1] >= 60 or nums[2] >= 60)):
        raise ValueError(f"Phút/giây trong '{s}' phải < 60.")
    return (nums[0] * 60.0 + nums[1]) if len(nums) == 2 else (nums[0] * 3600.0 + nums[1] * 60.0 + nums[2])

def _rut_gon_ten_file(stem, max_len=40):
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(stem)).strip("_") or "match"
    return clean[:max_len].rstrip("_-") if len(clean) > max_len else clean

def _tao_duong_dan_xuat(video_path, start_frame, end_frame, scope=DEFAULT_HEATMAP_SCOPE, output_dir=OUTPUT_DIR, det_tag="det", device="cpu", stride=1):
    stem, dt = _rut_gon_ten_file(Path(video_path).stem), _rut_gon_ten_file(det_tag, 18).lower()
    prefix = f"{stem}_f{int(start_frame):06d}-{int(end_frame):06d}_{scope}_{dt}_{device}_s{int(stride)}"
    rec_dir = Path(output_dir) / prefix
    rec_dir.mkdir(parents=True, exist_ok=True)
    return {
        "dir": rec_dir, "prefix": prefix,
        "diem": rec_dir / "diem_chan.npy",
        "frame_idx": rec_dir / "frame_idx.npy",
        "heat": rec_dir / "heat.npy",
        "png": rec_dir / "heatmap.png",
        "meta": rec_dir / "meta.json",
    }

def _parse_corners_arg(text):
    if not text:
        return None
    vals = [float(x.strip()) for x in text.split(",")]
    if len(vals) != 8 or not all(math.isfinite(v) for v in vals):
        raise ValueError("--corners cần đúng 8 số hữu hạn: x1,y1,x2,y2,x3,y3,x4,y4")
    return np.float32(vals).reshape(4, 2)

def _doc_thong_tin_video(cap, so_giay=SO_GIAY, start_frame=0):
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps_ok = bool(raw_fps and np.isfinite(raw_fps) and raw_fps > 0)
    fps = float(raw_fps) if fps_ok else 30.0
    tong = int(max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    muc_tieu = int(round(so_giay * fps))
    cb = []
    if not fps_ok:
        cb.append("Không đọc được FPS video; tạm dùng mặc định 30.0 FPS.")
    elif abs(fps - 30.0) > 0.08:
        cb.append(f"Video có FPS = {fps:.2f} (khác 30 FPS) → cần {muc_tieu:,} frame để đủ {so_giay}s.")
    if tong > 0:
        if start_frame >= tong:
            cb.append(f"Mốc bắt đầu (frame {start_frame:,}) vượt quá cuối video ({tong:,} frame).")
        else:
            con = max(0, tong - max(0, int(start_frame)))
            if con / fps + 0.5 < so_giay:
                cb.append(
                    f"Đoạn video còn lại chỉ dài ~{_dinh_dang_thoi_gian(con / fps)} ({con:,} frame), "
                    f"ngắn hơn mục tiêu {so_giay}s → heatmap sẽ dừng sớm khi hết video."
                )
    return fps, tong, muc_tieu, cb

def doc_frame(cap):
    ok, f = cap.read()
    if not ok or f is None:
        return None
    h, w = f.shape[:2]
    if max(h, w) > MAX_CANH_KHUNG:
        s = MAX_CANH_KHUNG / max(h, w)
        f = cv2.resize(f, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return f

class _VideoPrefetcher:
    """Luồng phụ đọc & resize frame song song với tracker/detector (tối đa 3 frame đệm trong queue).

    - Giúp tiết kiệm ~3.8 ms/frame nhờ chồng lấp việc giải mã video với bước nhận diện.
    - An toàn release: caller chỉ gọi cap.release() sau khi close() xác nhận luồng phụ đã dừng hẳn,
      tránh crash C++ do hai luồng cùng truy cập cv2.VideoCapture.
    - Báo lỗi: nếu luồng phụ gặp ngoại lệ khi đọc video, lỗi được lưu vào self._err và ném lại ở
      read() trên luồng chính (không im lặng coi như hết video).
    """

    def __init__(self, cap, max_frames, stop_event=None, maxsize=3):
        self._cap, self._max = cap, int(max_frames)
        self._ext_stop, self._stop = stop_event, threading.Event()
        self._err = None
        self._q = queue.Queue(maxsize=maxsize)
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        cnt = 0
        try:
            while cnt < self._max and not self._stop.is_set():
                if self._ext_stop is not None and self._ext_stop.is_set():
                    break
                fr = doc_frame(self._cap)
                if fr is None:
                    break
                cnt += 1
                while not self._stop.is_set():
                    if self._ext_stop is not None and self._ext_stop.is_set():
                        return
                    try:
                        self._q.put(fr, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self._err = exc
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if self._ext_stop is not None and self._ext_stop.is_set():
                        break

    def read(self):
        while True:
            if self._ext_stop is not None and self._ext_stop.is_set():
                return None
            try:
                item = self._q.get(timeout=0.1)
                if item is None and self._err is not None:
                    raise self._err
                return item
            except queue.Empty:
                if not self._th.is_alive():
                    if self._err is not None:
                        raise self._err
                    return None

    def close(self):
        self._stop.set()
        self._th.join(timeout=3.0)
        return not self._th.is_alive()

# ==============================================================================
# PHẦN 2: VẼ SÂN CHUẨN BWF & HEATMAP (OPENCV LIVE + MATPLOTLIB LAST RESULT)
# ==============================================================================
def _lay_scope(scope=DEFAULT_HEATMAP_SCOPE):
    return HEATMAP_SCOPES.get(scope, HEATMAP_SCOPES[DEFAULT_HEATMAP_SCOPE])

def _suy_ra_scope_tu_heat(heat):
    return next((k for k, c in HEATMAP_SCOPES.items() if heat.shape == (c["rows"], c["cols"])), DEFAULT_HEATMAP_SCOPE)

def ve_san(ax=None, scope=DEFAULT_HEATMAP_SCOPE):
    sc = _lay_scope(scope)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 6.9))
    trai, phai = -LE_DOI, RONG_DON + LE_DOI
    px1, px2 = sc["pad_x"]
    py1, py2 = sc["pad_y"]
    ax.add_patch(Rectangle((px1, py1), px2 - px1, py2 - py1, color="#2e8b57", zorder=0))
    if scope == "singles":
        ax.add_patch(Rectangle((0.0, 0.0), RONG_DON, DAI_NUA_SAN, fill=False, edgecolor="#fde047", linewidth=1.2, linestyle="--", alpha=0.85, zorder=4))
    else:
        cx0, cx1 = sc["clip_x"]
        cy0, cy1 = sc["clip_y"]
        ax.add_patch(Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, fill=False, edgecolor="#fde047", linewidth=1.1, linestyle=":", alpha=0.8, zorder=4))
    for x in (trai, 0.0, RONG_DON, phai):
        ax.plot([x, x], [0.0, DAI_NUA_SAN], color="white", linewidth=2, zorder=3)
    for y in (GIAO_CAU_NGAN, GIAO_CAU_DAI_DOI, DAI_NUA_SAN):
        ax.plot([trai, phai], [y, y], color="white", linewidth=2, zorder=3)
    ax.plot([RONG_DON / 2, RONG_DON / 2], [GIAO_CAU_NGAN, DAI_NUA_SAN], color="white", linewidth=2, zorder=3)
    ax.plot([trai, phai], [0.0, 0.0], color="black", linewidth=4, zorder=3)
    ax.text(RONG_DON / 2, -0.09, "Lưới (Net)", ha="center", va="bottom", fontsize=8.5, color="#f8fafc", fontweight="bold")
    ax.set_xlim(px1, px2)
    ax.set_ylim(py2, py1)
    ax.set_aspect("equal")
    ax.set_xlabel("Chiều ngang (m)")
    ax.set_ylabel("Khoảng cách tới lưới (m)")
    return ax

def tao_ma_tran(scope=DEFAULT_HEATMAP_SCOPE):
    sc = _lay_scope(scope)
    return np.zeros((sc["rows"], sc["cols"]), dtype=np.int32)

def cap_nhat_heatmap(heat, x, y, scope=DEFAULT_HEATMAP_SCOPE):
    sc = _lay_scope(scope)
    x, y = np.atleast_1d(x, y)
    cx0, cx1 = sc["clip_x"]
    cy0, cy1 = sc["clip_y"]
    trong = np.isfinite(x) & np.isfinite(y) & (x >= cx0) & (x < cx1) & (y >= cy0) & (y < cy1)
    h = ((y[trong] - sc["y_min"]) / KICH_THUOC_O).astype(int)
    c = ((x[trong] - sc["x_min"]) / KICH_THUOC_O).astype(int)
    giu = (h >= 0) & (h < heat.shape[0]) & (c >= 0) & (c < heat.shape[1])
    np.add.at(heat, (h[giu], c[giu]), 1)
    return int(giu.sum())

def lam_muot(heat, sigma=2.0):
    ksize = int(6 * sigma) | 1
    return cv2.GaussianBlur(heat.astype(np.float64), (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)

def _chuan_hoa_heatmap_muot(heat, upscale=4):
    raw = lam_muot(heat)
    mx = float(raw.max())
    if mx <= 1e-9:
        return np.zeros((heat.shape[0] * upscale, heat.shape[1] * upscale), dtype=np.float32)
    chuan = (raw / mx).astype(np.float32)
    if upscale > 1:
        chuan = np.clip(cv2.resize(chuan, (heat.shape[1] * upscale, heat.shape[0] * upscale), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    return chuan

def _tao_hinh_heatmap_mpl(heat, tieu_de="Heatmap vùng hoạt động VĐV cầu lông", scope=None, subtitle=None):
    scope = scope or _suy_ra_scope_tu_heat(heat)
    sc = _lay_scope(scope)
    chuan = _chuan_hoa_heatmap_muot(heat, upscale=4)
    fig = Figure(figsize=(6.4, 7.0), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ve_san(ax, scope=scope)
    ax.imshow(
        np.ma.masked_less(chuan, 0.03),
        extent=[sc["x_min"], sc["x_max"], sc["y_max"], sc["y_min"]],
        cmap="jet", vmin=0, vmax=1, alpha=0.78, interpolation="bilinear", zorder=2,
    )
    sm = cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="jet")
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Mật độ tương đối (0–1, ẩn <0.03)", shrink=0.76, pad=0.04)
    ax.set_title(f"{tieu_de}\n{subtitle}" if subtitle else tieu_de, fontsize=9.0, pad=10)
    fig.tight_layout(pad=1.2)
    return fig

def _tao_nen_heatmap_opencv(width, height, scope):
    sc = _lay_scope(scope)
    base = np.full((height, width, 3), (245, 247, 250), dtype=np.uint8)
    px_lo, px_hi = sc["pad_x"]
    py_lo, py_hi = sc["pad_y"]
    cw_m, ch_m = px_hi - px_lo, py_hi - py_lo
    aw, ah = max(100, width - 90), max(100, height - 66)
    scale = min(aw / cw_m, ah / ch_m)
    cw, ch = int(round(cw_m * scale)), int(round(ch_m * scale))
    ox, oy = 36 + (aw - cw) // 2, 36 + (ah - ch) // 2
    m2px = lambda xm, ym: (int(round(ox + (xm - px_lo) * scale)), int(round(oy + (ym - py_lo) * scale)))

    cv2.rectangle(base, (ox, oy), (ox + cw, oy + ch), (87, 139, 46), -1)
    cv2.rectangle(base, (ox, oy), (ox + cw, oy + ch), (45, 65, 50), 1)
    ll, lm_u8 = np.zeros_like(base), np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in VACH_SAN_M:
        cv2.line(ll, m2px(x1, y1), m2px(x2, y2), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(lm_u8, m2px(x1, y1), m2px(x2, y2), 255, 2, cv2.LINE_AA)
    cv2.line(ll, m2px(-LE_DOI, 0.0), m2px(RONG_DON + LE_DOI, 0.0), (20, 20, 20), 4, cv2.LINE_AA)
    cv2.line(lm_u8, m2px(-LE_DOI, 0.0), m2px(RONG_DON + LE_DOI, 0.0), 255, 4, cv2.LINE_AA)
    lm = lm_u8 > 0
    base[lm] = ll[lm]

    for ym, lbl in ((0.0, "0.0"), (1.98, "1.98"), (4.0, "4.0"), (5.94, "5.94"), (6.70, "6.7")):
        _, ty = m2px(px_lo, ym)
        cv2.line(base, (ox - 4, ty), (ox, ty), (80, 90, 100), 1)
        cv2.putText(base, lbl, (max(2, ox - 32), ty + 4), CHU, 0.32, (65, 75, 85), 1, cv2.LINE_AA)
    cb_x1 = min(width - 42, ox + cw + 12)
    cb_grad = np.linspace(255, 0, max(1, ch), dtype=np.uint8)[:, None]
    base[oy:oy + ch, cb_x1:cb_x1 + 12] = cv2.applyColorMap(np.repeat(cb_grad, 12, axis=1), cv2.COLORMAP_JET)
    cv2.rectangle(base, (cb_x1, oy), (cb_x1 + 12, oy + ch), (70, 70, 70), 1)
    for lbl, ty in (("1.0", oy + 8), ("0.5", oy + ch // 2 + 4), ("0.0", oy + ch)):
        cv2.putText(base, lbl, (cb_x1 + 16, ty), CHU, 0.34, (45, 55, 65), 1, cv2.LINE_AA)
    sx1, sy1 = m2px(sc["x_min"], sc["y_min"])
    sx2, sy2 = m2px(sc["x_max"], sc["y_max"])
    return base, (sx1, sy1, sx2, sy2), ll[sy1:sy2, sx1:sx2].copy(), lm[sy1:sy2, sx1:sx2].copy()

def _render_heatmap_opencv(heat, width=430, height=470, tieu_de="Live Heatmap", so_mau=0, so_ok=0, scope=DEFAULT_HEATMAP_SCOPE):
    sc = _lay_scope(scope)
    key = (width, height, scope)
    if key not in _HM_CV_CACHE:
        _HM_CV_CACHE[key] = _tao_nen_heatmap_opencv(width, height, scope)
    base, (sx1, sy1, sx2, sy2), l_roi, lm_roi = _HM_CV_CACHE[key]
    canvas = base.copy()
    if heat.size and float(heat.max()) > 0:
        raw = cv2.GaussianBlur(heat.astype(np.float32), (13, 13), 2.0, borderType=cv2.BORDER_CONSTANT)
        mx = float(raw.max())
        if mx > 1e-9:
            norm_rs = cv2.resize(raw / mx, (max(1, sx2 - sx1), max(1, sy2 - sy1)), interpolation=cv2.INTER_LINEAR)
            color = cv2.applyColorMap(np.clip(norm_rs * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            roi = canvas[sy1:sy2, sx1:sx2]
            blended = cv2.addWeighted(roi, 0.22, color, 0.78, 0)
            np.copyto(roi, blended, where=(norm_rs >= 0.03)[:, :, None])
            np.copyto(roi, l_roi, where=lm_roi[:, :, None])
    cv2.putText(canvas, tieu_de, (12, 22), CHU, 0.50, (25, 32, 42), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"In grid: {so_mau}/{so_ok} | {sc['rows']}x{sc['cols']} ({KICH_THUOC_O:.1f}m/cell) | {scope}", (12, height - 10), CHU, 0.37, (70, 80, 92), 1, cv2.LINE_AA)
    return canvas

def ve_heatmap(heat, tieu_de="Heatmap vùng hoạt động VĐV cầu lông (10 phút)", ten_file=FILE_HEATMAP, hien_thi=True, scope=None, subtitle=None):
    fig = _tao_hinh_heatmap_mpl(heat, tieu_de=tieu_de, scope=scope, subtitle=subtitle)
    fig.savefig(ten_file, dpi=150)
    print(f"Đã lưu ảnh heatmap: {ten_file}")
    if hien_thi:
        try:
            plt.figure(figsize=(6.4, 7.0))
            img = _doc_anh(ten_file)
            if img is not None:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.axis("off")
                plt.tight_layout(pad=0)
                plt.show()
            plt.close()
        except Exception as e:
            print(f"Không thể mở cửa sổ đồ thị ({e}), ảnh đã lưu vào '{ten_file}'.")
    fig.clear()
    return str(ten_file)

def tao_heatmap(diem, file_heat=FILE_HEAT, file_anh=FILE_HEATMAP, tieu_de="Heatmap vùng hoạt động VĐV cầu lông (10 phút)", hien_thi=True, scope=DEFAULT_HEATMAP_SCOPE):
    d = np.asarray(diem, dtype=float).reshape(-1, 2)
    heat = tao_ma_tran(scope=scope)
    so_diem = cap_nhat_heatmap(heat, d[:, 0], d[:, 1], scope=scope)
    co = int(np.isfinite(d[:, 0]).sum())
    print(f"Thống kê heatmap [{scope}]: {so_diem} điểm trong phạm vi (trên {co}/{len(d)} mẫu nhận diện được).")
    np.save(file_heat, heat)
    ve_heatmap(heat, tieu_de=tieu_de, ten_file=file_anh, hien_thi=hien_thi, scope=scope, subtitle=f"Trong lưới: {so_diem:,}/{co:,} mẫu | Ô max: {int(heat.max())}")
    return heat

def _luu_bo_ket_qua(diem_list, frame_idx_list, heat, paths, meta, tieu_de="Heatmap vùng hoạt động VĐV cầu lông"):
    d = np.array(diem_list, dtype=float).reshape(-1, 2)
    np.save(paths["diem"], d)
    np.save(paths["frame_idx"], np.array(frame_idx_list, dtype=np.int32))
    np.save(paths["heat"], heat)
    sub = (
        f"Frame {meta['start_frame']:,}–{meta['end_frame']:,} | "
        f"OK: {meta['valid_court_frames']:,}/{meta['frames_processed']:,} ({meta['valid_court_sec']:.1f}s play)\n"
        f"{meta['detector']} [{meta['device'].upper()}, s={meta['stride']}] | max={int(heat.max())}"
    )
    fig = _tao_hinh_heatmap_mpl(heat, tieu_de=tieu_de, scope=meta.get("heatmap_scope", DEFAULT_HEATMAP_SCOPE), subtitle=sub)
    fig.savefig(paths["png"], dpi=150, bbox_inches="tight", pad_inches=0.14)
    fig.clear()
    _atomic_write_json(paths["meta"], meta)
    return d

# ==============================================================================
# PHẦN 3: ỔN ĐỊNH SÂN, HOMOGRAPHY ĐỘNG & XÁC MINH GÓC QUAY ĐA TIÊU CHÍ
# ==============================================================================
def chieu(H, diem):
    return cv2.perspectiveTransform(np.float32(diem).reshape(-1, 1, 2), H).reshape(-1, 2)

def _chuan_h(H):
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return None
    if abs(float(H[2, 2])) < 1e-8 or abs(float(np.linalg.det(H))) < 1e-9:
        return None
    return (H / H[2, 2]).astype(np.float64)

def _inv_h(H):
    H = _chuan_h(H)
    if H is None:
        return None
    try:
        return _chuan_h(np.linalg.inv(H))
    except np.linalg.LinAlgError:
        return None

def _dac_trung_tu_giac(goc):
    g = goc.astype(np.float32)
    edges = np.array([g[(k + 1) % 4] - g[k] for k in range(4)], dtype=np.float64)
    lens = np.linalg.norm(edges, axis=1)
    if np.any(lens < 1e-6):
        return None
    angles = []
    for k in range(4):
        v1, v2 = g[(k - 1) % 4] - g[k], g[(k + 1) % 4] - g[k]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return None
        angles.append(float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))))
    return {
        "area": float(cv2.contourArea(g)), "lens": lens, "dirs": edges / lens[:, None],
        "angles": np.array(angles, dtype=np.float64),
        "tb_ratio": float(lens[0] / max(lens[2], 1e-6)), "lr_ratio": float(lens[3] / max(lens[1], 1e-6)),
    }

def _ty_le_trong_khung(goc, shape):
    h, w = shape
    area = float(cv2.contourArea(goc.astype(np.float32)))
    if area < 1e-6:
        return 0.0
    khung = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    try:
        inter, _ = cv2.intersectConvexConvex(goc.astype(np.float32), khung)
    except cv2.error:
        return 0.0
    return float(np.clip(inter / area, 0.0, 1.0))

def _goc_hop_le(goc, shape, ref_stats=None):
    if goc is None or goc.shape != (4, 2) or not np.isfinite(goc).all():
        return False
    h, w = shape
    m_pad = 0.15 if ref_stats is None else 0.35
    if (goc[:, 0].min() < -m_pad * w or goc[:, 0].max() > (1 + m_pad) * w
            or goc[:, 1].min() < -m_pad * h or goc[:, 1].max() > (1 + m_pad) * h):
        return False
    if goc[0, 0] >= goc[1, 0] or goc[3, 0] >= goc[2, 0] or goc[3, 1] <= goc[0, 1] or goc[2, 1] <= goc[1, 1]:
        return False
    if not cv2.isContourConvex(goc.astype(np.float32)):
        return False
    st = _dac_trung_tu_giac(goc)
    if st is None or np.any(st["lens"] < 25.0) or st["area"] < 1000.0 or np.any(st["angles"] < 20.0) or np.any(st["angles"] > 160.0):
        return False
    if ref_stats is None:
        return True
    if _ty_le_trong_khung(goc, shape) < 0.50 or not (0.30 <= st["area"] / max(ref_stats["area"], 1e-6) <= 2.8):
        return False
    if float(np.max(np.abs(st["angles"] - ref_stats["angles"]))) > 18.0:
        return False
    if float(np.min(np.sum(st["dirs"] * ref_stats["dirs"], axis=1))) < 0.940:
        return False
    sc = st["lens"] / ref_stats["lens"]
    if float(sc.min()) < 0.50 or float(sc.max()) > 2.0 or float(sc.max() / max(sc.min(), 1e-6)) > 1.45:
        return False
    return (0.68 <= st["tb_ratio"] / max(ref_stats["tb_ratio"], 1e-6) <= 1.47
            and 0.68 <= st["lr_ratio"] / max(ref_stats["lr_ratio"], 1e-6) <= 1.47)

def _mask_ngoai(shape, *boxes, dem=20):
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    for b in boxes:
        if b is not None:
            x1, y1, x2, y2 = b
            m[max(0, int(y1) - dem):min(h, int(y2) + dem), max(0, int(x1) - dem):min(w, int(x2) + dem)] = 0
    return m

def _loc_box_xac_minh(shape, boxes):
    if not boxes:
        return ()
    h, w = shape
    tong = sum(max(0, int(b[2]) - int(b[0])) * max(0, int(b[3]) - int(b[1])) for b in boxes if b is not None)
    return boxes if tong <= 0.25 * h * w else ()

def _chieu_box_xyxy(M, box, shape):
    if M is None or box is None:
        return None
    x1, y1, x2, y2 = box
    gm = chieu(M, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    if not np.isfinite(gm).all():
        return None
    h, w = shape
    nx1, ny1 = max(0, int(np.floor(gm[:, 0].min()))), max(0, int(np.floor(gm[:, 1].min())))
    nx2, ny2 = min(w, int(np.ceil(gm[:, 0].max()))), min(h, int(np.ceil(gm[:, 1].max())))
    return (nx1, ny1, nx2, ny2) if (nx2 > nx1 + 5 and ny2 > ny1 + 5) else None

def _ncc_masked(a, b, mask, min_px=200):
    if int(mask.sum()) < min_px:
        return None
    va, vb = a[mask].astype(np.float32), b[mask].astype(np.float32)
    va -= va.mean()
    vb -= vb.mean()
    mau = float(np.sqrt(np.dot(va, va) * np.dot(vb, vb)))
    if mau < 1e-6:
        return None
    val = float(np.dot(va, vb) / mau)
    return val if np.isfinite(val) else None

def _diem_phan_bo_tot(pts, shape):
    if pts is None or len(pts) < 30:
        return False
    p = pts.reshape(-1, 2)
    return (np.ptp(p[:, 0]) >= 0.25 * shape[1]) and (np.ptp(p[:, 1]) >= 0.20 * shape[0])

def _trich_orb(orb, gray, mask=None):
    kp, des = orb.detectAndCompute(gray, mask)
    return (np.float32([k.pt for k in kp]), des) if (des is not None and kp and len(kp) >= 20) else (None, None)

def _ghep_orb(bf, p_src, d_src, p_dst, d_dst, goc, shape, ref_stats, min_inliers=24, min_ratio=0.30, ratio_lowe=0.72):
    if d_src is None or d_dst is None or len(p_src) < 20 or len(p_dst) < 20:
        return None, 0, 0.0
    tot = [c[0] for c in bf.knnMatch(d_src, d_dst, k=2) if len(c) == 2 and c[0].distance < ratio_lowe * c[1].distance]
    if len(tot) < max(18, min_inliers):
        return None, 0, 0.0
    src_all = np.float32([p_src[m.queryIdx] for m in tot])
    dst_all = np.float32([p_dst[m.trainIdx] for m in tot])
    M, inl = cv2.findHomography(src_all, dst_all, cv2.RANSAC, 3.0, maxIters=2000, confidence=0.995)
    M = _chuan_h(M)
    if M is None or inl is None:
        return None, 0, 0.0
    m_inl = inl.ravel() > 0
    n_inl, ratio = int(m_inl.sum()), int(m_inl.sum()) / max(len(tot), 1)
    if n_inl < min_inliers or ratio < min_ratio:
        return None, 0, 0.0
    h, w = shape
    s_in, d_in = src_all[m_inl], dst_all[m_inl]
    for arr in (s_in, d_in):
        if np.ptp(arr[:, 0]) < 0.25 * w or np.ptp(arr[:, 1]) < 0.18 * h or float(arr[:, 0].std()) < 0.08 * w or float(arr[:, 1].std()) < 0.06 * h:
            return None, 0, 0.0
    err = np.linalg.norm(chieu(M, s_in) - d_in, axis=1)
    if not np.isfinite(err).all() or float(np.median(err)) > 2.2 or not _goc_hop_le(chieu(M, goc), shape, ref_stats):
        return None, 0, 0.0
    return M, n_inl, ratio

def _tinh_tophat_roi(gray, goc_init, pad=_TOPHAT_PAD):
    h, w = gray.shape[:2]
    x1, y1 = max(0, int(np.floor(goc_init[:, 0].min())) - pad), max(0, int(np.floor(goc_init[:, 1].min())) - pad)
    x2, y2 = min(w, int(np.ceil(goc_init[:, 0].max())) + pad), min(h, int(np.ceil(goc_init[:, 1].max())) + pad)
    if x2 - x1 < 40 or y2 - y1 < 40:
        return None, None
    return cv2.morphologyEx(gray[y1:y2, x1:x2], cv2.MORPH_TOPHAT, _K_TOPHAT), (x1, y1, x2, y2)

def _lay_mau_vach(tophat, roi, H_inv, shape, ts, offsets, margin, boxes=(), box_pad=10, min_pts=1):
    """Lấy profile vuông góc qua 8 vạch trắng chuẩn BWF (dùng chung cho đánh giá & bám vạch)."""
    rx1, ry1, rx2, ry2 = roi
    h, w = shape
    lx1, ly1 = max(margin, rx1 + margin), max(margin, ry1 + margin)
    lx2, ly2 = min(w - margin - 1, rx2 - margin - 1), min(h - margin - 1, ry2 - margin - 1)
    for idx_v, (x1, y1, x2, y2) in enumerate(VACH_SAN_M):
        p1, p2 = chieu(H_inv, [(x1, y1), (x2, y2)])
        if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
            continue
        v = p2 - p1
        d = float(np.hypot(v[0], v[1]))
        if not np.isfinite(d) or d < 25.0:
            continue
        n = np.array([-v[1], v[0]], np.float32) / d
        pm = np.column_stack([x1 + ts * (x2 - x1), y1 + ts * (y2 - y1)])
        px = chieu(H_inv, pm)
        trong = np.isfinite(px).all(axis=1) & (px[:, 0] >= lx1) & (px[:, 0] <= lx2) & (px[:, 1] >= ly1) & (px[:, 1] <= ly2)
        for b in boxes:
            if b is not None and trong.any():
                bx1, by1, bx2, by2 = b
                trong &= ~((px[:, 0] >= bx1 - box_pad) & (px[:, 0] <= bx2 + box_pad) & (px[:, 1] >= by1 - box_pad) & (px[:, 1] <= by2 + box_pad))
        if int(trong.sum()) < min_pts:
            continue
        pm, px = pm[trong], px[trong]
        xs = np.clip(np.round(px[:, 0:1] + offsets * n[0]).astype(int) - rx1, 0, tophat.shape[1] - 1)
        ys = np.clip(np.round(px[:, 1:2] + offsets * n[1]).astype(int) - ry1, 0, tophat.shape[0] - 1)
        yield idx_v, pm, px, n, tophat[ys, xs].astype(np.float32)

def _danh_gia_vach_san(tophat, roi, H_inv, shape, boxes=(), peak_thr=16.0):
    if tophat is None or H_inv is None:
        return {"hit_all": 0.0, "hit_doc": 0.0, "hit_ngang": 0.0, "tot_doc": 0, "tot_ngang": 0, "so_vach_khop": 0, "peak_med": 0.0}
    hit_doc = tot_doc = hit_ngang = tot_ngang = so_vach = 0
    peaks_hit = []
    for idx_v, _, _, _, vals in _lay_mau_vach(tophat, roi, H_inv, shape, _TS_KT, _OFF_KT, 13, boxes, 10, 2):
        peak_c = vals[:, 7:18].max(axis=1)
        fl, fr = vals[:, :6], vals[:, 19:]
        fl_med = np.median(np.concatenate([fl, fr], axis=1), axis=1)
        ok = (peak_c >= peak_thr) & (peak_c >= 1.55 * np.maximum(fl_med, 4.0)) & (np.minimum(fl.min(axis=1), fr.min(axis=1)) <= 0.55 * peak_c)
        nh, nt = int(ok.sum()), len(ok)
        if nh:
            peaks_hit.extend(peak_c[ok].tolist())
        if idx_v in VACH_DOC_IDX:
            hit_doc, tot_doc = hit_doc + nh, tot_doc + nt
        else:
            hit_ngang, tot_ngang = hit_ngang + nh, tot_ngang + nt
        if nt >= 4 and nh / nt >= 0.35:
            so_vach += 1
    return {
        "hit_all": (hit_doc + hit_ngang) / max(tot_doc + tot_ngang, 1),
        "hit_doc": hit_doc / max(tot_doc, 1), "hit_ngang": hit_ngang / max(tot_ngang, 1),
        "tot_doc": tot_doc, "tot_ngang": tot_ngang, "so_vach_khop": so_vach,
        "peak_med": float(np.median(peaks_hit)) if peaks_hit else 0.0,
    }

def _bam_vach_san(tophat, roi, H_init, shape, ref_stats, boxes=(), peak_thr=18.0):
    if tophat is None:
        return H_init, False
    H_inv = _inv_h(H_init)
    if H_inv is None:
        return H_init, False
    goc_init = chieu(H_inv, GOC_SAN)
    pts_img, pts_san = [], []
    for _, pm, px, n, vals in _lay_mau_vach(tophat, roi, H_inv, shape, _TS_BAM, _OFF_BAM, 17, boxes, 14, 1):
        idx = vals.argmax(axis=1)
        peak = vals[np.arange(len(vals)), idx]
        ok = (peak >= peak_thr) & (peak >= 1.7 * np.maximum(np.median(vals, axis=1), 5.0)) & (np.minimum(vals[:, 0], vals[:, -1]) <= 0.6 * peak)
        for k in np.flatnonzero(ok):
            j, delta = int(idx[k]), 0.0
            if 0 < j < len(_OFF_BAM) - 1:
                vl, vc, vr = float(vals[k, j - 1]), float(vals[k, j]), float(vals[k, j + 1])
                if abs(vl - 2.0 * vc + vr) > 1e-6:
                    delta = float(np.clip(0.5 * (vl - vr) / (vl - 2.0 * vc + vr), -0.5, 0.5))
            pts_img.append(px[k] + (float(_OFF_BAM[j]) + delta) * n)
            pts_san.append(pm[k])
    if len(pts_img) < 18:
        return H_init, False
    p_i, p_s = np.float32(pts_img), np.float32(pts_san)
    if np.ptp(p_s[:, 0]) < 2.0 or np.ptp(p_s[:, 1]) < 2.0:
        return H_init, False
    H_new, inl = cv2.findHomography(p_i, p_s, cv2.RANSAC, 2.5)
    H_new = _chuan_h(H_new)
    if H_new is None or inl is None or int((inl.ravel() > 0).sum()) < 16:
        return H_init, False
    m_inl = inl.ravel() > 0
    if np.ptp(p_s[m_inl, 0]) < 2.0 or np.ptp(p_s[m_inl, 1]) < 2.0:
        return H_init, False
    H_new_inv = _inv_h(H_new)
    if H_new_inv is None:
        return H_init, False
    goc_new = chieu(H_new_inv, GOC_SAN)
    lech = np.linalg.norm(goc_new - goc_init, axis=1)
    if not _goc_hop_le(goc_new, shape, ref_stats) or float(lech.mean()) >= 22.0 or float(lech.max()) >= 38.0:
        return H_init, False
    thr_eval = max(12.0, peak_thr * 0.85)
    if _danh_gia_vach_san(tophat, roi, H_new_inv, shape, boxes=boxes, peak_thr=thr_eval)["hit_all"] + 0.03 < _danh_gia_vach_san(tophat, roi, H_inv, shape, boxes=boxes, peak_thr=thr_eval)["hit_all"]:
        return H_init, False
    return H_new, True

def _ve_khung_san_len_anh(anh, H_inv, mau=(0, 255, 0), day=1):
    for x1, y1, x2, y2 in VACH_SAN_M:
        pt = chieu(H_inv, [(x1, y1), (x2, y2)])
        if np.isfinite(pt).all():
            cv2.line(anh, tuple(np.round(pt[0]).astype(int)), tuple(np.round(pt[1]).astype(int)), mau, day)
    pt_net = chieu(H_inv, [[-LE_DOI, 0.0], [RONG_DON + LE_DOI, 0.0]])
    if np.isfinite(pt_net).all():
        cv2.line(anh, tuple(np.round(pt_net[0]).astype(int)), tuple(np.round(pt_net[1]).astype(int)), (0, 255, 255), day + 1)

def tao_vung_san(goc, shape, noi_tren=0.35):
    h, w = shape
    doi = [(dx, dy) for dx in (-60, 60) for dy in (-int(noi_tren * h), 35)]
    vung = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(vung, cv2.convexHull(np.concatenate([goc + d for d in doi]).astype(np.int32)), 255)
    return vung

class BoTheoDoiSan:
    """Theo dõi chuyển động camera và xác minh chặt góc quay gốc so với anh_mau."""

    def __init__(self, anh_mau, goc_mau, ncc_min=NCC_REF_GIU, so_frame_xac_nhan=SO_FRAME_XAC_NHAN):
        self.anh_mau, self.goc_ref, self.shape = anh_mau, goc_mau.astype(np.float32), anh_mau.shape[:2]
        self.ref_stats = _dac_trung_tu_giac(self.goc_ref)
        if self.ref_stats is None or not _goc_hop_le(self.goc_ref, self.shape):
            raise ValueError("4 điểm góc sân không hợp lệ, vui lòng chọn lại đúng thứ tự.")
        self.H_ref_san = _chuan_h(cv2.findHomography(self.goc_ref, GOC_SAN)[0])
        if self.H_ref_san is None:
            raise ValueError("4 điểm góc sân bị thẳng hàng, không thể tính Homography.")

        self.ncc_giu = float(ncc_min)
        self.ncc_phuc_hoi = min(0.95, self.ncc_giu + 0.08)
        self.so_frame_xac_nhan = max(1, int(so_frame_xac_nhan))

        h, w = self.shape
        self.ws, self.hs = 240, max(120, int(round(240 * h / w)))
        self.S_ref, self.S_ref_inv = np.diag([self.ws / w, self.hs / h, 1.0]), np.diag([w / self.ws, h / self.hs, 1.0])
        self.ws_lk, self.hs_lk = 160, max(90, int(round(160 * h / w)))
        self.S_lk, self.S_lk_inv = np.diag([self.ws_lk / w, self.hs_lk / h, 1.0]), np.diag([w / self.ws_lk, h / self.hs_lk, 1.0])

        gray_ref = cv2.cvtColor(anh_mau, cv2.COLOR_BGR2GRAY)
        self.ref_gray_s = cv2.resize(gray_ref, (self.ws, self.hs), interpolation=cv2.INTER_AREA)
        self.ref_grad_s = self._tinh_grad_s(self.ref_gray_s)
        self.ref_mask_s = np.full((self.hs, self.ws), 255, np.uint8)

        goc_s = (self.goc_ref * np.float32([self.ws / w, self.hs / h])).astype(np.int32)
        mask_san_s = np.zeros((self.hs, self.ws), np.uint8)
        cv2.fillConvexPoly(mask_san_s, goc_s, 255)
        self.ref_san_mask_u8 = cv2.dilate(mask_san_s, _K_DILATE_SAN)
        self.ref_san_trong_u8 = mask_san_s
        self.ref_san_trong_s = mask_san_s > 0

        # Tự hiệu chuẩn màu mặt sân Lab (loại trừ vạch trắng sáng)
        ref_lab_s = cv2.cvtColor(cv2.resize(anh_mau, (self.ws, self.hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
        self.ref_ab_s = np.ascontiguousarray(ref_lab_s[:, :, 1:])
        pix_in = ref_lab_s[self.ref_san_trong_s]
        pix_mat = pix_in[pix_in[:, 0] <= float(np.percentile(pix_in[:, 0], 80))] if len(pix_in) else pix_in
        if len(pix_mat) >= 30:
            self.ref_lab_med = np.median(pix_mat, axis=0)
            dist_ab = np.hypot(pix_mat[:, 1] - self.ref_lab_med[1], pix_mat[:, 2] - self.ref_lab_med[2])
            self.tol_ab = float(np.clip(2.8 * float(np.median(np.abs(dist_ab - np.median(dist_ab)))) + 10.0, 15.0, 26.0))
            self.ref_mat_ratio = float((dist_ab <= self.tol_ab).mean())
        else:
            self.ref_lab_med, self.tol_ab, self.ref_mat_ratio = None, 20.0, 0.0

        # Tự hiệu chuẩn ngưỡng vạch trắng BWF từ anh_mau
        th_ref, roi_ref = _tinh_tophat_roi(gray_ref, self.goc_ref)
        ref_v = _danh_gia_vach_san(th_ref, roi_ref, _inv_h(self.H_ref_san), self.shape, peak_thr=15.0)
        self.line_peak_bam = float(np.clip(0.35 * ref_v["peak_med"], 14.0, 22.0)) if ref_v["peak_med"] > 0 else 18.0
        self.line_peak_kt = float(np.clip(0.30 * ref_v["peak_med"], 12.0, 18.0)) if ref_v["peak_med"] > 0 else 15.0
        self.ref_line_hit = ref_v["hit_all"]
        self.dung_kt_vach = ref_v["hit_all"] >= 0.30 and ref_v["tot_doc"] >= 8 and ref_v["tot_ngang"] >= 6

        self.orb = cv2.ORB_create(nfeatures=2500, scaleFactor=1.2, nlevels=8)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.pts_ref, self.des_ref = _trich_orb(self.orb, gray_ref)
        self.kf_pts, self.kf_des, self.kf_M = self.pts_ref, self.des_ref, np.eye(3, dtype=np.float64)
        self.frame_idx = self.so_frame_mat = 0
        self.reset()

    @staticmethod
    def _tinh_grad_s(gray_s):
        gx = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.GaussianBlur(cv2.magnitude(gx, gy), (3, 3), 0)

    def reset(self):
        self.prev_gray = self.prev_gray_lk = self.prev_pts = self.prev_M = None
        self.prev_valid = False
        self.so_frame_lien_tuc = self.so_frame_phuc_hoi = 0
        self.last_ncc, self.cand_goc_cho = 0.0, None
        self._warp_cache = self._warp_full_cache = None

    def _get_warped_ref(self, M_s, full=False):
        # Dùng sai số dịch chuyển 4 góc (pixel) thay vì hiệu phần tử ma trận để chuẩn hóa thành phần phối cảnh
        c_now = chieu(M_s, np.float32([[0.0, 0.0], [self.ws - 1.0, 0.0], [self.ws - 1.0, self.hs - 1.0], [0.0, self.hs - 1.0]]))
        stale_base = (self._warp_cache is None) or (float(np.linalg.norm(c_now - self._warp_cache[0], axis=1).max()) >= 0.25)
        if stale_base:
            w_gray = cv2.warpPerspective(self.ref_gray_s, M_s, (self.ws, self.hs))
            w_grad = cv2.warpPerspective(self.ref_grad_s, M_s, (self.ws, self.hs))
            w_mask = cv2.warpPerspective(self.ref_mask_s, M_s, (self.ws, self.hs), flags=cv2.INTER_NEAREST) > 0
            w_san = cv2.warpPerspective(self.ref_san_mask_u8, M_s, (self.ws, self.hs), flags=cv2.INTER_NEAREST) > 0
            self._warp_cache = (c_now, w_gray, w_grad, w_mask, w_san)
        if not full:
            return self._warp_cache[1:]
        stale_full = stale_base or (self._warp_full_cache is None) or (float(np.linalg.norm(c_now - self._warp_full_cache[0], axis=1).max()) >= 0.25)
        if stale_full:
            w_ab = cv2.warpPerspective(self.ref_ab_s, M_s, (self.ws, self.hs))
            w_trong = cv2.warpPerspective(self.ref_san_trong_u8, M_s, (self.ws, self.hs), flags=cv2.INTER_NEAREST) > 0
            self._warp_full_cache = (c_now, w_ab, w_trong)
        return self._warp_cache[1:] + self._warp_full_cache[1:]

    def _xac_minh_san(self, frame, curr_gray, M_ref_t, H_f, tophat, roi, boxes_verif=(), strict=False, cache_s=None, fast_ok=False):
        H_inv = _inv_h(H_f)
        if M_ref_t is None or H_inv is None:
            return False, -1.0, {"ly_do": "H_LOI", "ncc": 0.0, "vach": 0.0}
        if not _goc_hop_le(chieu(H_inv, GOC_SAN), self.shape, self.ref_stats):
            return False, -1.0, {"ly_do": "HINH_HOC", "ncc": 0.0, "vach": 0.0}

        h, w = self.shape
        if cache_s is not None and "gray_s" in cache_s:
            curr_gray_s, curr_grad_s = cache_s["gray_s"], cache_s["grad_s"]
        else:
            curr_gray_s = cv2.resize(curr_gray, (self.ws, self.hs), interpolation=cv2.INTER_AREA)
            curr_grad_s = self._tinh_grad_s(curr_gray_s)
            if cache_s is not None:
                cache_s["gray_s"], cache_s["grad_s"] = curr_gray_s, curr_grad_s
        if cache_s is not None and "grad_s" not in cache_s:
            cache_s["grad_s"] = curr_grad_s

        M_s = self.S_ref @ M_ref_t @ self.S_ref_inv
        w_gray, w_grad, w_mask, w_san = self._get_warped_ref(M_s, full=False)
        m_valid = w_mask.copy()
        if boxes_verif:
            sx, sy = self.ws / w, self.hs / h
            for b in boxes_verif:
                if b is not None:
                    x1, y1 = max(0, int(np.floor((b[0] - 12) * sx))), max(0, int(np.floor((b[1] - 12) * sy)))
                    x2, y2 = min(self.ws, int(np.ceil((b[2] + 12) * sx))), min(self.hs, int(np.ceil((b[3] + 12) * sy)))
                    m_valid[y1:y2, x1:x2] = False

        if float(w_mask.sum()) / float(self.ws * self.hs) < (0.50 if strict else 0.42):
            return False, -1.0, {"ly_do": "CHONG_LAP", "ncc": 0.0, "vach": 0.0}
        ncc_full = _ncc_masked(w_gray, curr_gray_s, m_valid, min_px=int(0.30 * self.ws * self.hs))
        if ncc_full is None or ncc_full < (self.ncc_phuc_hoi if strict else self.ncc_giu):
            return False, -1.0, {"ly_do": "NCC", "ncc": 0.0 if ncc_full is None else ncc_full, "vach": 0.0}
        ncc_grad = _ncc_masked(w_grad, curr_grad_s, m_valid & w_san, min_px=250)
        if ncc_grad is None or ncc_grad < (NCC_GRAD_MIN + (0.06 if strict else 0.0)):
            return False, -1.0, {"ly_do": "BIEN", "ncc": ncc_full, "vach": 0.0}

        if fast_ok and not strict and ncc_full >= 0.72 and ncc_grad >= 0.45:
            return True, float(0.55 * ncc_full + 0.45 * ncc_grad), {
                "ly_do": "FAST", "ncc": float(ncc_full), "grad": float(ncc_grad),
                "vach": 0.0, "mau": 1.0, "ab_bg": 0.0, "luoi": 1.0,
            }

        if cache_s is not None and "lab_s" in cache_s:
            curr_lab_s = cache_s["lab_s"]
        else:
            curr_lab_s = cv2.cvtColor(cv2.resize(frame, (self.ws, self.hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
            if cache_s is not None:
                cache_s["lab_s"] = curr_lab_s
        _, _, _, _, w_ab, w_trong = self._get_warped_ref(M_s, full=True)

        # 1. Nền ngoài sân (chặn góc đối diện 180° và dissolve)
        wbg, ab_bg_med = m_valid & (~w_san), 0.0
        if int(wbg.sum()) >= int(0.15 * self.ws * self.hs):
            ncc_bg = _ncc_masked(w_gray, curr_gray_s, wbg, min_px=int(0.12 * self.ws * self.hs))
            if ncc_bg is None or ncc_bg < (NCC_BG_GIU + (0.06 if strict else 0.0)):
                return False, -1.0, {"ly_do": "NEN_NCC", "ncc": ncc_full, "vach": 0.0}
            if float(w_grad[wbg].std()) > 4.0:
                nb = _ncc_masked(w_grad, curr_grad_s, wbg, min_px=int(0.12 * self.ws * self.hs))
                if nb is None or nb < (0.42 if strict else 0.35):
                    return False, -1.0, {"ly_do": "NEN_BIEN", "ncc": ncc_full, "vach": 0.0}
            ab_bg_med = float(np.median(np.hypot(w_ab[wbg, 0] - curr_lab_s[wbg, 1], w_ab[wbg, 1] - curr_lab_s[wbg, 2])))
            if ab_bg_med > (max(1.0, AB_BG_MED_GIU - 2.0) if strict else AB_BG_MED_GIU):
                return False, -1.0, {"ly_do": "NEN_MAU", "ncc": ncc_full, "vach": 0.0}

        # 2. Lưới cục bộ 3×4 (thoát sớm khi ncc_t < 0.45 để bỏ qua tính Lab)
        tile_ok = tile_tot = 0
        th_o, tw_o = self.hs // 3, self.ws // 4
        tile_ab_thr = 13.0 if strict else 17.0
        for rr in range(3):
            y1, y2 = rr * th_o, (self.hs if rr == 2 else (rr + 1) * th_o)
            for cc in range(4):
                x1, x2 = cc * tw_o, (self.ws if cc == 3 else (cc + 1) * tw_o)
                tm = m_valid[y1:y2, x1:x2]
                if int(tm.sum()) < int(0.35 * (y2 - y1) * (x2 - x1)):
                    continue
                wg_t = w_gray[y1:y2, x1:x2]
                if float(wg_t[tm].std()) < 5.0:
                    continue
                tile_tot += 1
                ncc_t = _ncc_masked(wg_t, curr_gray_s[y1:y2, x1:x2], tm, min_px=80)
                if ncc_t is None or ncc_t < 0.45:
                    continue
                grad_t = _ncc_masked(w_grad[y1:y2, x1:x2], curr_grad_s[y1:y2, x1:x2], tm, min_px=80)
                if grad_t is not None and grad_t < 0.42:
                    continue
                wa_t, cl_t = w_ab[y1:y2, x1:x2], curr_lab_s[y1:y2, x1:x2]
                if float(np.median(np.hypot(wa_t[tm, 0] - cl_t[tm, 1], wa_t[tm, 1] - cl_t[tm, 2]))) <= tile_ab_thr:
                    tile_ok += 1
        if tile_tot >= 4 and (tile_ok / tile_tot) < (0.72 if strict else 0.62):
            return False, -1.0, {"ly_do": f"LUOI({tile_ok}/{tile_tot})", "ncc": ncc_full, "vach": 0.0}

        # 3) Màu mặt thảm sân Lab
        mau_ok, mat_ratio = True, 1.0
        if self.ref_lab_med is not None:
            pix = curr_lab_s[m_valid & w_trong]
            pix_mat = pix[pix[:, 0] <= float(np.percentile(pix[:, 0], 82))] if len(pix) >= 120 else ()
            if len(pix_mat) < 60:
                mau_ok, mat_ratio = False, 0.0
            else:
                mat_ratio = float((np.hypot(pix_mat[:, 1] - self.ref_lab_med[1], pix_mat[:, 2] - self.ref_lab_med[2]) <= self.tol_ab + 4.0).mean())
                mau_ok = (mat_ratio >= max(0.38, (0.62 if strict else 0.52) * self.ref_mat_ratio)) and (abs(float(np.median(pix_mat[:, 0])) - float(self.ref_lab_med[0])) <= 65.0)
        if not mau_ok:
            return False, -1.0, {"ly_do": "MAU_SAN", "ncc": ncc_full, "vach": 0.0}

        # 4) Khớp 8 vạch trắng chuẩn BWF
        v_score = 0.0
        if self.dung_kt_vach:
            v = _danh_gia_vach_san(tophat, roi, H_inv, self.shape, boxes=boxes_verif, peak_thr=self.line_peak_kt)
            v_score = v["hit_all"]
            all_thr = min(0.48 if strict else 0.40, max(0.28, (0.55 if strict else 0.45) * self.ref_line_hit))
            axis_thr = min(0.38 if strict else 0.30, max(0.22, 0.78 * all_thr))
            if v["tot_doc"] < 8 or v["tot_ngang"] < 6 or v_score < all_thr or v["hit_doc"] < axis_thr or v["hit_ngang"] < axis_thr or v["so_vach_khop"] < (4 if strict else 3):
                return False, -1.0, {"ly_do": "VACH", "ncc": ncc_full, "vach": v_score}
        elif ncc_full < (0.66 if strict else 0.56) or ncc_grad < (0.42 if strict else 0.36):
            return False, -1.0, {"ly_do": "NCC_CAO", "ncc": ncc_full, "vach": 0.0}

        tile_ratio = tile_ok / tile_tot if tile_tot else 1.0
        diem_tong = 0.35 * ncc_full + 0.25 * ncc_grad + 0.20 * tile_ratio + 0.20 * (v_score if self.dung_kt_vach else mat_ratio)
        return True, float(diem_tong), {
            "ly_do": "OK", "ncc": float(ncc_full), "grad": float(ncc_grad), "vach": float(v_score),
            "mau": float(mat_ratio), "ab_bg": float(ab_bg_med), "luoi": float(tile_ratio),
        }

    def _lk_buoc(self, curr_gray, prev_boxes=(), curr_gray_lk=None):
        if not self.prev_valid or self.prev_gray is None:
            return None, None, None
        h, w = self.shape
        if self.prev_pts is None or len(self.prev_pts) < 90:
            mask = _mask_ngoai((h, w), *prev_boxes, dem=22) if prev_boxes else None
            pts = cv2.goodFeaturesToTrack(self.prev_gray, 280, 0.01, 18, mask=mask)
            if pts is None or len(pts) < 15:
                return None, None, None
            self.prev_pts = pts.astype(np.float32)

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, self.prev_pts, None, winSize=(21, 21), maxLevel=3)
        if p1 is None or st1 is None:
            return None, None, None
        p2, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, self.prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
        if p2 is None or st2 is None:
            return None, None, None

        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(self.prev_pts - p2, axis=2).ravel() < 1.8)
        for b in prev_boxes:
            if b is not None and ok.any():
                px, py = self.prev_pts[:, 0, 0], self.prev_pts[:, 0, 1]
                ok &= ~((px >= b[0] - 20) & (px <= b[2] + 20) & (py >= b[1] - 20) & (py <= b[3] + 20))
        if int(ok.sum()) < 15:
            return None, None, None
        src, dst = self.prev_pts[ok, 0, :], p1[ok, 0, :]
        M_step, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.5, maxIters=400, confidence=0.99)
        M_step = _chuan_h(M_step)
        if M_step is None or inl is None or int(inl.sum()) < 12 or int(inl.sum()) / int(ok.sum()) < 0.45:
            return None, None, None

        M_s = self.S_lk @ M_step @ self.S_lk_inv
        ps = self.prev_gray_lk if self.prev_gray_lk is not None else cv2.resize(self.prev_gray, (self.ws_lk, self.hs_lk), interpolation=cv2.INTER_AREA)
        cs = curr_gray_lk if curr_gray_lk is not None else cv2.resize(curr_gray, (self.ws_lk, self.hs_lk), interpolation=cv2.INTER_AREA)
        wp = cv2.warpPerspective(ps, M_s, (self.ws_lk, self.hs_lk))
        wm = cv2.warpPerspective(np.full_like(ps, 255), M_s, (self.ws_lk, self.hs_lk), flags=cv2.INTER_NEAREST) > 0
        ncc = _ncc_masked(wp, cs, wm, min_px=int(0.35 * self.ws_lk * self.hs_lk))
        if ncc is None or ncc < 0.62:
            return None, None, None
        M_lk = _chuan_h(M_step @ self.prev_M)
        if M_lk is None or not _goc_hop_le(chieu(M_lk, self.goc_ref), (h, w), self.ref_stats):
            return None, None, None
        return M_lk, M_step, dst[inl.ravel() > 0].reshape(-1, 1, 2).astype(np.float32)

    def _danh_gia_ung_vien(self, frame, curr_gray, M_init, boxes_verif=(), strict=False, cache_s=None, allow_fast=False):
        M_inv = _inv_h(M_init)
        H_init = _chuan_h(self.H_ref_san @ M_inv) if M_inv is not None else None
        H_init_inv = _inv_h(H_init) if H_init is not None else None
        if H_init is None or H_init_inv is None:
            return False, -1.0, None, None, None, False, {"ly_do": "H_LOI", "ncc": 0.0, "vach": 0.0}
        goc_init = chieu(H_init_inv, GOC_SAN)
        if not _goc_hop_le(goc_init, self.shape, self.ref_stats):
            return False, -1.0, None, None, None, False, {"ly_do": "HINH_HOC", "ncc": 0.0, "vach": 0.0}

        if allow_fast and not strict:
            ok_f, diem_f, info_f = self._xac_minh_san(frame, curr_gray, M_init, H_init, None, None, boxes_verif, False, cache_s, fast_ok=True)
            if ok_f and info_f.get("ly_do") == "FAST":
                return True, diem_f, goc_init, H_init, M_init, False, info_f

        tophat, roi = _tinh_tophat_roi(curr_gray, goc_init)
        H_f, bam = _bam_vach_san(tophat, roi, H_init, self.shape, self.ref_stats, boxes=boxes_verif, peak_thr=self.line_peak_bam)
        H_f_inv = _inv_h(H_f)
        M_f = _chuan_h(H_f_inv @ self.H_ref_san) if H_f_inv is not None else None
        if M_f is None or not _goc_hop_le(chieu(H_f_inv, GOC_SAN), self.shape, self.ref_stats):
            H_f, H_f_inv, M_f, bam = H_init, H_init_inv, M_init, False
        ok_xm, diem, info = self._xac_minh_san(frame, curr_gray, M_f, H_f, tophat, roi, boxes_verif, strict, cache_s)
        if not ok_xm and bam:
            ok2, d2, i2 = self._xac_minh_san(frame, curr_gray, M_init, H_init, tophat, roi, boxes_verif, strict, cache_s)
            if ok2:
                return True, d2, chieu(H_init_inv, GOC_SAN), H_init, M_init, False, i2
        return ok_xm, diem, (chieu(H_f_inv, GOC_SAN) if ok_xm else None), H_f, M_f, bam, info

    def tim_san_doc_lap(self, frame):
        if frame is None or frame.shape[:2] != self.shape:
            return False, None, None, None
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p_c, d_c = _trich_orb(self.orb, curr_gray)
        M, _, _ = _ghep_orb(self.bf, self.pts_ref, self.des_ref, p_c, d_c, self.goc_ref, self.shape, self.ref_stats, min_inliers=26, min_ratio=0.32)
        if M is None:
            return False, None, None, None
        ok_xm, _, goc_c, H_f, M_f, _, _ = self._danh_gia_ung_vien(frame, curr_gray, M, strict=True, cache_s={})
        return (ok_xm and goc_c is not None), goc_c, H_f, M_f

    def cap_nhat(self, frame, prev_boxes=()):
        if frame is None or frame.shape[:2] != self.shape:
            self.reset()
            return False, None, None, None, None, "BO QUA (SAI KICH THUOC)"
        h, w = self.shape
        self.frame_idx += 1

        dang_xac_nhan = (not self.prev_valid) and (self.so_frame_phuc_hoi > 0)
        if not self.prev_valid and not dang_xac_nhan:
            self.so_frame_mat += 1
            if self.so_frame_mat % 2 == 0:
                return False, None, None, None, None, "BO QUA (CHO QUET LAI)"
        else:
            self.so_frame_mat = 0

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Resize 1 lần sang (ws, hs), suy ra (ws_lk, hs_lk) từ ảnh nhỏ hơn
        curr_gray_s = cv2.resize(curr_gray, (self.ws, self.hs), interpolation=cv2.INTER_AREA)
        curr_gray_lk = cv2.resize(curr_gray_s, (self.ws_lk, self.hs_lk), interpolation=cv2.INTER_AREA)
        cache_s = {"gray_s": curr_gray_s, "grad_s": self._tinh_grad_s(curr_gray_s)}

        M_lk, M_step, pts_next = self._lk_buoc(curr_gray, prev_boxes, curr_gray_lk=curr_gray_lk)
        boxes_est = tuple(b for b in (_chieu_box_xyxy(M_step, bx, (h, w)) for bx in prev_boxes) if b is not None) if M_step is not None else ()
        boxes_verif = _loc_box_xac_minh((h, w), boxes_est)

        M_orb, nguon_orb = None, "ORB"
        if ((M_lk is None) or (not self.prev_valid) or (self.last_ncc < 0.65) or (self.frame_idx % 25 == 0)) and self.des_ref is not None:
            mask_orb = _mask_ngoai((h, w), *boxes_verif, dem=20) if boxes_verif else None
            p_c, d_c = _trich_orb(self.orb, curr_gray, mask=mask_orb)
            min_inl, min_rat = (26, 0.32) if not self.prev_valid else (22, 0.28)
            M_cand, _, _ = _ghep_orb(self.bf, self.pts_ref, self.des_ref, p_c, d_c, self.goc_ref, (h, w), self.ref_stats, min_inl, min_rat)
            if M_cand is not None:
                M_orb = M_cand
            elif M_lk is None and self.kf_des is not None and self.kf_des is not self.des_ref:
                M_kf, _, _ = _ghep_orb(self.bf, self.kf_pts, self.kf_des, p_c, d_c, chieu(self.kf_M, self.goc_ref), (h, w), self.ref_stats, 26, 0.32)
                M_ckf = _chuan_h(M_kf @ self.kf_M) if M_kf is not None else None
                if M_ckf is not None and _goc_hop_le(chieu(M_ckf, self.goc_ref), (h, w), self.ref_stats):
                    M_orb, nguon_orb = M_ckf, "KF"

        if M_lk is None and M_orb is None:
            self.reset()
            return False, None, None, None, None, "BO QUA (MAT DAC TRUNG)"

        strict = not self.prev_valid
        ung_vien = []
        lech = float(np.linalg.norm(chieu(M_orb, self.goc_ref) - chieu(M_lk, self.goc_ref), axis=1).mean()) if (M_orb is not None and M_lk is not None) else 0.0
        if M_orb is not None:
            ung_vien.append((nguon_orb, M_orb, boxes_verif if (M_lk is not None and lech <= 35.0) else ()))
        if M_lk is not None and (M_orb is None or lech > 35.0):
            ung_vien.append(("LK", M_lk, boxes_verif))

        step_shift = float(np.linalg.norm(chieu(M_step, self.goc_ref) - self.goc_ref, axis=1).mean()) if M_step is not None else 999.0
        # Chỉ bật lối tắt FAST khi không có ứng viên ORB đối nghịch (tránh so điểm khác thang)
        allow_fast_lk = (M_orb is None) and self.prev_valid and self.so_frame_lien_tuc >= 5 and (self.frame_idx % 3 != 0) and step_shift <= 3.0
        tot_nhat, ly_do_loi = None, "KHONG KHOP"
        for nguon, M_init, bx_v in ung_vien:
            ok_xm, diem, goc_c, H_f, M_f, bam, info = self._danh_gia_ung_vien(
                frame, curr_gray, M_init, bx_v, strict, cache_s, allow_fast=(allow_fast_lk and nguon == "LK"),
            )
            if ok_xm and (tot_nhat is None or diem > tot_nhat[0]):
                tot_nhat = (diem, nguon, goc_c, H_f, M_f, bam, info)
            elif not ok_xm:
                ly_do_loi = f"{info['ly_do']} NCC={info['ncc']:.2f} V={info['vach']:.2f}"

        if tot_nhat is None:
            self.reset()
            return False, None, None, None, None, f"BO QUA ({ly_do_loi})"

        _, nguon, goc_c, H_f, M_f, bam, info = tot_nhat
        self.so_frame_mat, self.last_ncc = 0, float(info.get("ncc", 0.0))

        if not self.prev_valid:
            same = self.cand_goc_cho is not None and float(np.linalg.norm(goc_c - self.cand_goc_cho, axis=1).mean()) <= 35.0
            self.so_frame_phuc_hoi = self.so_frame_phuc_hoi + 1 if same else 1
            self.cand_goc_cho = goc_c.copy()
            self.prev_gray, self.prev_gray_lk, self.prev_M, self.prev_pts = curr_gray, curr_gray_lk, M_f, None
            if self.so_frame_phuc_hoi < self.so_frame_xac_nhan:
                return False, None, None, None, None, f"XAC NHAN ({self.so_frame_phuc_hoi}/{self.so_frame_xac_nhan})"
            self.prev_valid, self.so_frame_lien_tuc, M_prev_to_c = True, self.so_frame_phuc_hoi, None
        else:
            inv_prev = _inv_h(self.prev_M) if self.prev_M is not None else None
            M_prev_to_c = _chuan_h(M_f @ inv_prev) if inv_prev is not None else None
            self.so_frame_lien_tuc += 1
            self.prev_gray, self.prev_gray_lk, self.prev_M = curr_gray, curr_gray_lk, M_f
            self.prev_pts = pts_next if (nguon == "LK" and pts_next is not None and len(pts_next) >= 60 and _diem_phan_bo_tot(pts_next, (h, w))) else None

        if self.frame_idx % 30 == 0 and self.so_frame_lien_tuc >= 5 and info["ncc"] >= 0.60 and (bam or nguon == "ORB"):
            kp_f, kd_f = _trich_orb(self.orb, curr_gray, mask=_mask_ngoai((h, w), *boxes_verif, dem=25))
            if kd_f is not None:
                self.kf_pts, self.kf_des, self.kf_M = kp_f, kd_f, M_f

        is_fast = (info.get("ly_do") == "FAST")
        nhan = f"{nguon}+VACH" if bam else (f"{nguon}+FAST" if is_fast else nguon)
        v_txt = "fast" if is_fast else f"{info['vach']:.2f}"
        return True, goc_c, H_f, M_f, M_prev_to_c, f"{nhan} (NCC={info['ncc']:.2f} V={v_txt})"

# ==============================================================================
# PHẦN 4: MÔ HÌNH PYTORCH NHẬN DIỆN VĐV (FASTERRCNN / CNN2LOP / MOTION)
# ==============================================================================
class CNN2Lop(nn.Module):
    """CNN phân loại nhị phân (0_nen vs 1_vdv): 4 khối Conv-BN-ReLU-MaxPool."""

    def __init__(self):
        super().__init__()
        khoi = lambda v, r: nn.Sequential(nn.Conv2d(v, r, 3, padding=1), nn.BatchNorm2d(r), nn.ReLU(), nn.MaxPool2d(2))
        self.dac_trung = nn.Sequential(khoi(3, 16), khoi(16, 32), khoi(32, 64), khoi(64, 128))
        self.phan_loai = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.phan_loai(self.dac_trung(x))

def tien_xu_ly(anh):
    return torch.from_numpy(cv2.resize(anh, (CO_ANH, CO_ANH))).permute(2, 0, 1).float() / 255.0 - 0.5

def tang_cuong(anh, rng):
    h, w = anh.shape[:2]
    if h >= 12 and w >= 12:
        tr, du = rng.integers(0, h // 10 + 1, 2)
        tl, ph = rng.integers(0, w // 10 + 1, 2)
        anh = np.ascontiguousarray(anh[tr:h - du, tl:w - ph])
    if rng.random() < 0.5:
        anh = cv2.flip(anh, 1)
    if rng.random() < 0.2:
        anh = cv2.cvtColor(cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return np.clip(anh.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30), 0, 255).astype(np.uint8)

class AnhCat(Dataset):
    def __init__(self, ds, train):
        self.ds, self.train, self.rng = ds, train, np.random.default_rng(0)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        p, nhan = self.ds[i]
        anh = _doc_anh(p)
        if anh is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {p}")
        return tien_xu_ly(tang_cuong(anh, self.rng) if self.train else anh), nhan

def _tai_state_dict(duong_dan, device=None):
    dev = _giai_quyet_thiet_bi(device or THIET_BI)
    try:
        return torch.load(duong_dan, map_location=dev, weights_only=True)
    except TypeError:
        return torch.load(duong_dan, map_location=dev)

def tai_cnn(duong_dan=FILE_MODEL, device=None):
    dev = _giai_quyet_thiet_bi(device or THIET_BI)
    m = CNN2Lop()
    m.load_state_dict(_tai_state_dict(duong_dan, device=dev))
    return m.to(dev).eval()

@torch.inference_mode()
def xac_suat_vdv_batch(model, ds_anh, device=None):
    if not ds_anh:
        return []
    dev = _giai_quyet_thiet_bi(device or THIET_BI)
    batch = torch.stack([tien_xu_ly(a) for a in ds_anh]).to(dev)
    return [float(p) for p in model(batch).softmax(1)[:, 1].cpu().numpy()]

def train_cnn(thu_muc=THU_MUC_DU_LIEU, file_model=FILE_MODEL, so_epoch=SO_EPOCH, device="auto", val_prefixes=None, plot_path=None, cancel_event=None, progress_cb=None):
    """Huấn luyện CNN2Lop từ du_lieu/{0_nen,1_vdv}; chọn best bal_acc (hòa ưu tiên val_loss thấp)."""
    dev = _giai_quyet_thiet_bi(device)
    if int(so_epoch) < 1:
        raise ValueError("so_epoch phải >= 1.")
    thu_muc, file_model = Path(thu_muc), Path(file_model)
    plot_path = BASE_DIR / "qua_trinh_train.png" if plot_path is None else Path(plot_path)
    ds = [(f, n) for n, ten in enumerate(LOP) for f in sorted((thu_muc / ten).glob("*.jpg"))]
    so = [sum(n == k for _, n in ds) for k in (0, 1)]
    if min(so) < 20:
        raise ValueError(f"Mỗi lớp cần >= 20 ảnh để train CNN2Lop, hiện có {so}.")

    if val_prefixes:
        prefs = tuple(val_prefixes)
        ds_kt, ds_tr = [it for it in ds if it[0].name.startswith(prefs)], [it for it in ds if not it[0].name.startswith(prefs)]
        if len(ds_kt) < 20 or len(ds_tr) < 40:
            raise ValueError(f"Chia theo tiền tố {prefs} quá ít mẫu (train={len(ds_tr)}, val={len(ds_kt)}).")
    else:
        ds_tr, ds_kt = [], []
        for cls_id in (0, 1):
            items = [it for it in ds if it[1] == cls_id]
            n_kt = max(1, len(items) // 5)
            ds_tr.extend(items[:-n_kt])
            ds_kt.extend(items[-n_kt:])

    print(f"Train CNN2Lop trên {dev.upper()} | Tổng={so} | train={len(ds_tr)} | val={len(ds_kt)}")
    torch.manual_seed(0)
    tai_tr = DataLoader(AnhCat(ds_tr, True), batch_size=32, shuffle=True)
    tai_kt = DataLoader(AnhCat(ds_kt, False), batch_size=64)
    dem = np.bincount([n for _, n in ds_tr], minlength=2).clip(min=1)
    model = CNN2Lop().to(dev)
    ham_loss = nn.CrossEntropyLoss(weight=torch.tensor(len(ds_tr) / (2 * dem), dtype=torch.float32, device=dev))
    toi_uu = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    ds_loss, ds_vloss, ds_vacc, ds_bacc = [], [], [], []
    best_bal, best_vloss, best_ep, best_cm = -1.0, float("inf"), 0, np.zeros((2, 2), dtype=int)
    for ep in range(1, so_epoch + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Đã hủy huấn luyện CNN2Lop.")
        model.train()
        tong_loss = 0.0
        for x, y in tai_tr:
            x, y = x.to(dev), y.to(dev)
            toi_uu.zero_grad()
            loss = ham_loss(model(x), y)
            loss.backward()
            toi_uu.step()
            tong_loss += float(loss.item()) * len(y)

        model.eval()
        vloss_sum, bang = 0.0, np.zeros((2, 2), dtype=int)
        with torch.inference_mode():
            for x, y in tai_kt:
                logits = model(x.to(dev))
                vloss_sum += float(ham_loss(logits, y.to(dev)).item()) * len(y)
                np.add.at(bang, (y.numpy(), logits.argmax(1).cpu().numpy()), 1)
        bacc = float((bang.diagonal() / bang.sum(1).clip(min=1)).mean())
        racc = float(bang.diagonal().sum() / max(bang.sum(), 1))
        el, evl = tong_loss / max(len(ds_tr), 1), vloss_sum / max(len(ds_kt), 1)
        ds_loss.append(el); ds_vloss.append(evl); ds_bacc.append(bacc); ds_vacc.append(racc)
        print(f"Epoch {ep:2d}/{so_epoch} | train_loss {el:.4f} | val_loss {evl:.4f} | val_acc {racc:.3f} | bal_acc {bacc:.3f}")
        if progress_cb is not None:
            progress_cb(ep, so_epoch, el, evl, bacc)
        if (bacc > best_bal + 1e-9) or (abs(bacc - best_bal) <= 1e-9 and evl < best_vloss):
            best_bal, best_vloss, best_ep, best_cm = bacc, evl, ep, bang.copy()
            _atomic_torch_save(model.state_dict(), file_model)

    print(f"Đã lưu model tốt nhất '{file_model}' (ep={best_ep}, bal_acc={best_bal:.3f}, val_loss={best_vloss:.4f}, CM={best_cm.tolist()}).")
    if plot_path:
        fig = Figure(figsize=(10.2, 4.2), dpi=150)
        FigureCanvasAgg(fig)
        ep_x = list(range(1, len(ds_loss) + 1))
        a, b = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
        a.plot(ep_x, ds_loss, marker="o", markersize=3, label="Train Loss")
        a.plot(ep_x, ds_vloss, marker="s", markersize=3, label="Val Loss")
        a.axvline(best_ep, color="#16a34a", linestyle=":", linewidth=1.2, label=f"Best ep={best_ep}")
        a.set_title("Loss (Weighted CrossEntropy)"); a.set_xlabel("Epoch"); a.legend(fontsize=8); a.grid(True, alpha=0.3)
        b.plot(ep_x, ds_bacc, marker="o", markersize=3, label="Balanced Acc")
        b.plot(ep_x, ds_vacc, linestyle="--", alpha=0.8, label="Overall Acc")
        b.axvline(best_ep, color="#16a34a", linestyle=":", linewidth=1.2, label=f"Best ep={best_ep}")
        b.set_title("Validation Accuracy"); b.set_xlabel("Epoch"); b.set_ylim(0.0, 1.05); b.legend(fontsize=8); b.grid(True, alpha=0.3)
        fig.tight_layout(); fig.savefig(plot_path, dpi=150); fig.clear()
        print(f"Đã lưu biểu đồ train: {plot_path}")
    return {
        "file_model": str(file_model), "best_epoch": best_ep, "best_balanced_acc": best_bal,
        "best_val_loss": best_vloss, "confusion_matrix": best_cm.tolist(),
        "loss": ds_loss, "val_loss": ds_vloss, "val_acc": ds_vacc, "bal_acc": ds_bacc,
    }

def _tai_fasterrcnn(device=None):
    dev = _giai_quyet_thiet_bi(device or THIET_BI)
    local_w = next((p for p in FILE_FASTER_RCNN_PATHS if p.is_file()), None)
    try:
        if local_w is not None:
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
            try:
                m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
            except TypeError:
                m = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=False, pretrained_backbone=False)
            m.load_state_dict(_tai_state_dict(local_w, device="cpu"))
            print(f"Đã tải FasterRCNN cục bộ (offline): '{local_w}'.")
        else:
            try:
                from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights, fasterrcnn_mobilenet_v3_large_320_fpn
                m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
            except ImportError:
                from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
                m = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)
            print("Đã tải FasterRCNN từ cache/Internet của TorchVision.")
        # Rút gọn proposal & lọc điểm sớm (0 miss trên 5 sân; ~1.5-2.7cm median vs mặc định)
        m.rpn._pre_nms_top_n["testing"] = RPN_PRE_NMS
        m.rpn._post_nms_top_n["testing"] = RPN_POST_NMS
        m.roi_heads.score_thresh = RCNN_ROI_SCORE_THR
        m.roi_heads.detections_per_img = RCNN_DET_PER_IMG
        m = m.to(dev).eval()
        if dev == "cpu":
            m = m.to(memory_format=torch.channels_last)
        return m
    except Exception as e:
        print(f"Không dùng được TorchVision FasterRCNN ({e}). Chuyển sang chế độ dự phòng offline...")
        return None

def _gop_contour(contours, shape):
    h, w = shape
    nhom = [[x, y, x + bw - 1, y + bh - 1, float(cv2.contourArea(c)), [c[:, 0, :]]]
            for c in contours if cv2.contourArea(c) >= 200.0 for x, y, bw, bh in [cv2.boundingRect(c)]]
    nhom.sort(key=lambda g: g[1])
    gop = True
    while gop and len(nhom) > 1:
        gop, kq, used = False, [], [False] * len(nhom)
        for i, a in enumerate(nhom):
            if used[i]:
                continue
            used[i] = True
            for j in range(i + 1, len(nhom)):
                if used[j]:
                    continue
                b = nhom[j]
                wa, ha, wb, hb = a[2] - a[0] + 1, a[3] - a[1] + 1, b[2] - b[0] + 1, b[3] - b[1] + 1
                hop_x = (min(a[2], b[2]) - max(a[0], b[0]) >= -0.35 * max(wa, wb, 30)) and (abs((a[0] + a[2]) - (b[0] + b[2])) <= 1.5 * max(wa, wb, 35))
                hop_y = (max(a[1], b[1]) - min(a[3], b[3])) <= 0.45 * max(ha, hb, 70)
                if hop_x and hop_y and (max(a[2], b[2]) - min(a[0], b[0]) + 1) <= 0.28 * w and (max(a[3], b[3]) - min(a[1], b[1]) + 1) <= 0.65 * h:
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4], a[5] + b[5]]
                    used[j] = gop = True
            kq.append(a)
        nhom = kq
    return nhom

def _kich_thuoc_vdv_hop_le(bw, bh, court_h, frame_h):
    if bw < 16 or bh < 35 or bh < 0.65 * bw or bh > 0.85 * frame_h:
        return False
    return not (court_h > 40.0 and not (0.10 * court_h <= bh <= 1.65 * court_h))

class BoPhatHienVDV:
    """Bộ phát hiện VĐV đa chế độ: PyTorch FasterRCNN (ưu tiên), CNN2Lop cục bộ, hoặc Motion."""

    def __init__(self, che_do="auto", file_model=FILE_MODEL, max_players=SO_VDV_TOI_DA, device=None):
        self.fasterrcnn = self.cnn = None
        self.fallback_note = ""
        self.max_players = max(1, int(max_players))
        self.device = _giai_quyet_thiet_bi(device or THIET_BI)
        self._cpu_cl = (self.device == "cpu")
        if self._cpu_cl:
            torch.set_num_threads(CPU_TORCH_THREADS)
        if che_do in ("auto", "rcnn"):
            self.fasterrcnn = _tai_fasterrcnn(device=self.device)
            if self.fasterrcnn is None:
                self.fallback_note = "Không tải được FasterRCNN — chuyển sang chế độ offline."
        if self.fasterrcnn is None:
            if file_model and Path(file_model).is_file():
                self.cnn = tai_cnn(file_model, device=self.device)
                print(f"Đã tải mô hình CNN2Lop cục bộ '{file_model}' trên {self.device.upper()}.")
            else:
                self.fallback_note = f"Thiếu '{file_model}' → chỉ tách nền chuyển động thuần (Motion)."
                print(self.fallback_note)

    @property
    def ten(self):
        if self.fasterrcnn is not None:
            return "PyTorch FasterRCNN"
        return "Motion+CNN2Lop" if self.cnn is not None else "Motion"

    def _to_rcnn_tensor(self, bgr):
        t = torch.from_numpy(bgr).to(self.device, non_blocking=(self.device == "cuda")).permute(2, 0, 1)[[2, 1, 0]].float().div_(255.0)
        return t.unsqueeze(0).to(memory_format=torch.channels_last)[0] if self._cpu_cl else t

    @torch.inference_mode()
    def phat_hien_tat_ca_nguoi(self, frame, conf_thr=0.45):
        if self.fasterrcnn is None:
            return []
        old_det = self.fasterrcnn.roi_heads.detections_per_img
        self.fasterrcnn.roi_heads.detections_per_img = 100
        try:
            out = self.fasterrcnn([self._to_rcnn_tensor(frame)])[0]
        finally:
            self.fasterrcnn.roi_heads.detections_per_img = old_det
        return [
            (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            for b, lb, sc in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy())
            if lb == 1 and sc >= conf_thr
        ]

    @torch.inference_mode()
    def phat_hien(self, frame, goc_t, H_t, nen_u8=None, prev_toa_do=()):
        h, w = frame.shape[:2]
        court_h = float(max(goc_t[3, 1] - goc_t[0, 1], goc_t[2, 1] - goc_t[1, 1]))
        ung_vien = []
        if self.fasterrcnn is not None:
            rx1, rx2 = max(0, int(np.floor(goc_t[:, 0].min())) - 80), min(w, int(np.ceil(goc_t[:, 0].max())) + 80)
            ry1, ry2 = max(0, int(np.floor(goc_t[:, 1].min())) - int(0.35 * h) - 20), min(h, int(np.ceil(goc_t[:, 1].max())) + 55)
            roi = frame[ry1:ry2, rx1:rx2] if (rx2 > rx1 and ry2 > ry1) else None
            if roi is None or roi.size == 0:
                return [], None
            out = self.fasterrcnn([self._to_rcnn_tensor(roi)])[0]
            for (bx1, by1, bx2, by2), lb, sc in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy()):
                if lb != 1 or sc < NGUONG_PHAT_HIEN:
                    continue
                x1, y1 = max(0, int(round(bx1)) + rx1), max(0, int(round(by1)) + ry1)
                x2, y2 = min(w - 1, int(round(bx2)) + rx1), min(h - 1, int(round(by2)) + ry1)
                bw, bh = x2 - x1 + 1, y2 - y1 + 1
                if not _kich_thuoc_vdv_hop_le(bw, bh, court_h, h):
                    continue
                chan = (0.5 * (x1 + x2), float(y2))
                sx, sy = chieu(H_t, [chan])[0]
                if _trong_vung_phat_hien(sx, sy):
                    dist = min((float(np.hypot(sx - px, sy - py)) for px, py in prev_toa_do), default=0.0) if prev_toa_do else 0.0
                    ung_vien.append((float(sc) * (bw * bh) / (1.0 + 0.8 * dist), (x1, y1, x2, y2), chan, (float(sx), float(sy)), float(sc)))
            return sorted(ung_vien, key=lambda it: it[0], reverse=True)[:self.max_players], None

        if nen_u8 is None:
            return [], None
        vung_t = tao_vung_san(goc_t, (h, w))
        ys, xs = np.nonzero(vung_t)
        if len(xs) == 0:
            return [], None
        rx1, rx2 = max(0, int(xs.min()) - 20), min(w, int(xs.max()) + 20)
        ry1, ry2 = max(0, int(ys.min()) - 20), min(h, int(ys.max()) + 20)
        khac = cv2.absdiff(cv2.GaussianBlur(frame[ry1:ry2, rx1:rx2], (5, 5), 0), cv2.GaussianBlur(nen_u8[ry1:ry2, rx1:rx2], (5, 5), 0)).max(axis=2)
        roi_v = vung_t[ry1:ry2, rx1:rx2]
        if (roi_v > 0).any() and (nhieu := int(np.median(khac[roi_v > 0]))) > 4:
            khac = np.clip(khac.astype(np.int16) - min(nhieu, 18), 0, 255).astype(np.uint8)
        mask_roi = cv2.morphologyEx(cv2.threshold(khac, NGUONG_KHAC, 255, cv2.THRESH_BINARY)[1] & roi_v, cv2.MORPH_OPEN, _K_OPEN)
        mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, _K_CLOSE)
        contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        raw_cands, dt_khung = [], float(h * w)
        for lx1, ly1, lx2, ly2, dt, ds_pts in _gop_contour(contours, (ry2 - ry1, rx2 - rx1)):
            x1, y1, x2, y2 = lx1 + rx1, ly1 + ry1, lx2 + rx1, ly2 + ry1
            bw, bh = x2 - x1 + 1, y2 - y1 + 1
            if not _kich_thuoc_vdv_hop_le(bw, bh, court_h, h) or dt > 0.25 * dt_khung or (dt < DT_MIN and (bw * bh < DT_MIN * 1.4 or dt < DT_MIN * 0.65)):
                continue
            crop = frame[y1:y2 + 1, x1:x2 + 1]
            pts = np.vstack(ds_pts)
            day = pts[pts[:, 1] >= ly2 + 1 - max(3, bh // 20)]
            if crop.size == 0 or len(day) == 0:
                continue
            chan = (float(day[:, 0].mean() + rx1), float(y2))
            sx, sy = chieu(H_t, [chan])[0]
            if _trong_vung_phat_hien(sx, sy):
                dist = min((float(np.hypot(sx - px, sy - py)) for px, py in prev_toa_do), default=None) if prev_toa_do else None
                raw_cands.append((dt, (x1, y1, x2, y2), chan, (float(sx), float(sy)), dist, crop))

        if raw_cands:
            probs = xac_suat_vdv_batch(self.cnn, [c[5] for c in raw_cands], device=self.device) if self.cnn is not None else [1.0] * len(raw_cands)
            for (dt, box, chan, pt, dist, _), sc in zip(raw_cands, probs):
                if self.cnn is not None and sc < (0.35 if (dist is not None and dist < 1.5) else NGUONG_PHAT_HIEN):
                    continue
                ung_vien.append((dt * sc / (1.0 + 0.8 * dist if dist is not None else 1.0), box, chan, pt, sc))

        return sorted(ung_vien, key=lambda it: it[0], reverse=True)[:self.max_players], mask_roi

# ==============================================================================
# PHẦN 5: CẮT DỮ LIỆU TRAIN, NỀN TRUNG VỊ, PIPELINE CHUNG & XUẤT KẾT QUẢ
# ==============================================================================
def _boxes_overlap(a, b, pad=8):
    return not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3])

def _khoi_tao_nen_trung_vi(cap, tracker, anh_mau, start_frame, span_frames, fps=30.0, calib_frame=None, n_samples=MEDIAN_BG_SAMPLES):
    """Lấy nền trung vị từ nhiều frame đã căn chỉnh (loại trùng calib_frame & viền biên giả)."""
    h, w = tracker.shape
    span = min(max(1, int(span_frames)), max(1, int(round(20.0 * max(fps, 1.0)))))
    idxs = np.unique(np.linspace(int(start_frame), int(start_frame) + span - 1, max(3, int(n_samples))).astype(int))
    aligned = [anh_mau]
    masks = [np.ones((h, w), dtype=bool)]
    ones_u8 = np.full((h, w), 255, dtype=np.uint8)
    for idx in idxs:
        if calib_frame is not None and int(idx) == int(calib_frame):
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        fr = doc_frame(cap)
        if fr is None or fr.shape[:2] != (h, w):
            continue
        ok, _, _, M_f = tracker.tim_san_doc_lap(fr)
        M_inv = _inv_h(M_f) if (ok and M_f is not None) else None
        if M_inv is not None:
            aligned.append(cv2.warpPerspective(fr, M_inv, (w, h), borderMode=cv2.BORDER_REPLICATE))
            masks.append(cv2.warpPerspective(ones_u8, M_inv, (w, h), flags=cv2.INTER_NEAREST) > 0)
    if len(aligned) < 3:
        return anh_mau, np.ones((h, w), dtype=bool)
    # Chỉ giữ pixel có >= 2 mẫu hợp lệ để tránh viền nhân bản BORDER_REPLICATE
    valid = np.sum(masks, axis=0) >= max(2, len(aligned) // 2)
    bg = np.median(np.stack(aligned, axis=0), axis=0).astype(np.uint8)
    return np.where(valid[:, :, None], bg, anh_mau), valid

def cat_du_lieu_train(video_path, thu_muc=THU_MUC_DU_LIEU, so_frame_lay=SO_FRAME_LAY, device="auto", prefix="", clear_existing=False, goc=None, calib_frame=None, neg_per_pos=1, cancel_event=None, progress_cb=None):
    """Dùng FasterRCNN (teacher) tự gán nhãn crop VĐV/nền (50% hard negative quanh sân)."""
    dev, thu_muc = _giai_quyet_thiet_bi(device), Path(thu_muc)
    if goc is None or calib_frame is None:
        raise ValueError("cat_du_lieu_train cần cả goc và calib_frame (hiệu chuẩn qua GUI hoặc --corners/--calib-frame).")
    cap0 = cv2.VideoCapture(str(video_path))
    if not cap0.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    try:
        cap0.set(cv2.CAP_PROP_POS_FRAMES, int(calib_frame))
        anh_mau = doc_frame(cap0)
        if anh_mau is None:
            raise RuntimeError(f"Không đọc được frame hiệu chuẩn {calib_frame} từ {video_path}.")
    finally:
        cap0.release()

    tracker = BoTheoDoiSan(anh_mau, np.float32(goc))
    bo_rcnn = BoPhatHienVDV(che_do="rcnn", file_model=None, device=dev)
    if bo_rcnn.fasterrcnn is None:
        raise RuntimeError("Cần FasterRCNN để tự gán nhãn khi cắt dữ liệu train CNN2Lop.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    try:
        tong = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if tong <= 0:
            raise RuntimeError(f"Không đọc được số frame của video: {video_path}")
        tm_nen, tm_vdv = thu_muc / LOP[0], thu_muc / LOP[1]
        for tm in (tm_nen, tm_vdv):
            tm.mkdir(parents=True, exist_ok=True)
            if clear_existing:
                for p in tm.glob("*.jpg"):
                    p.unlink()

        h, w = tracker.shape
        rng, so_vdv, so_nen, so_ok = np.random.default_rng(0), 0, 0, 0
        ds_i = np.unique(np.linspace(0, max(tong - 1, 0), max(1, int(so_frame_lay))).astype(int))
        tag = f"{prefix}_" if prefix else ""
        print(f"Đang cắt dữ liệu từ {len(ds_i)} frame mẫu của '{Path(video_path).name}' trên {dev.upper()}...")
        pos = 0
        for idx_s, target in enumerate(ds_i, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Đã hủy cắt dữ liệu train.")
            while pos < int(target):
                if not cap.grab():
                    pos = -1
                    break
                pos += 1
            if pos < 0:
                break
            frame = doc_frame(cap); pos += 1
            if frame is None:
                continue
            ok, goc_t, H_t, _ = tracker.tim_san_doc_lap(frame)
            if not ok:
                continue
            so_ok += 1
            kq, _ = bo_rcnn.phat_hien(frame, goc_t, H_t)
            if not kq:
                continue
            _, (x1, y1, x2, y2), _, _, _ = kq[0]
            bw, bh = x2 - x1 + 1, y2 - y1 + 1
            if not (bw >= 16 and bh >= 35 and 0.8 <= bh / bw <= 4.5):
                continue

            avoid = [(x1, y1, x2, y2)] + [
                pb for pb in bo_rcnn.phat_hien_tat_ca_nguoi(frame, conf_thr=0.45)
                if (lambda p: -0.8 <= p[0] <= 6.0 and -7.5 <= p[1] <= 7.5)(chieu(H_t, [(0.5 * (pb[0] + pb[2]), float(pb[3]))])[0])
            ]
            _luu_anh(tm_vdv / f"{tag}{target:07d}.jpg", frame[y1:y2 + 1, x1:x2 + 1])
            so_vdv += 1
            if bw < w and bh < h:
                cx1, cx2 = max(0, int(np.floor(goc_t[:, 0].min())) - 40), min(w - bw, int(np.ceil(goc_t[:, 0].max())) + 40 - bw)
                cy1, cy2 = max(0, int(np.floor(goc_t[:, 1].min())) - 60), min(h - bh, int(np.ceil(goc_t[:, 1].max())) + 20 - bh)
                picked = 0
                for att in range(45 * max(1, neg_per_pos)):
                    use_c = (att % 2 == 0) and (cx2 > cx1) and (cy2 > cy1)
                    nx = int(rng.integers(cx1, cx2 + 1) if use_c else rng.integers(0, w - bw))
                    ny = int(rng.integers(cy1, cy2 + 1) if use_c else rng.integers(0, h - bh))
                    if not any(_boxes_overlap((nx, ny, nx + bw, ny + bh), ab, pad=8) for ab in avoid):
                        _luu_anh(tm_nen / f"{tag}{target:07d}_n{'' if picked == 0 else f'_{picked}'}.jpg", frame[ny:ny + bh, nx:nx + bw])
                        so_nen += 1; picked += 1
                        if picked >= neg_per_pos:
                            break
            if progress_cb is not None and (idx_s % 25 == 0 or idx_s == len(ds_i)):
                progress_cb(idx_s, len(ds_i), so_vdv, so_nen)
        print(f"Hoàn tất cắt dữ liệu '{tag or 'default'}': hợp lệ={so_ok}/{len(ds_i)}, VĐV={so_vdv}, nền={so_nen}.")
        return {"sampled": len(ds_i), "valid_court": so_ok, "pos": so_vdv, "neg": so_nen}
    finally:
        cap.release()

def _bgr_sang_photo(bgr, max_w, max_h):
    h, w = bgr.shape[:2]
    scale = min(1.0, max_w / max(w, 1), max_h / max(h, 1))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), scale

def _ve_nhan_vdv(anh, box, chan, tx, ty, sc, is_warp=False):
    h, w = anh.shape[:2]
    x1, y1, x2, y2 = box
    cv2.rectangle(anh, (x1, y1), (x2, y2), (0, 140, 255) if is_warp else (0, 0, 255), 2)
    cv2.circle(anh, (int(chan[0]), int(chan[1])), 6, (0, 255, 255), -1)
    label = f"VDV1 ({'warp' if is_warp else f'{sc:.0%}'}) x={tx:.2f}m y={ty:.2f}m"
    (tw, th), bl = cv2.getTextSize(label, CHU, 0.50, 1)
    lx, ly = max(4, min(w - tw - 10, x1)), max(th + 8, y1 - 8)
    cv2.rectangle(anh, (lx - 4, ly - th - 4), (lx + tw + 4, ly + bl + 2), (20, 20, 20), -1)
    cv2.putText(anh, label, (lx, ly), CHU, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

def chay_pipeline(
    video_path, goc, anh_mau, calib_frame_idx, so_giay=SO_GIAY, start_frame=0,
    che_do="auto", device="auto", stride_cpu=STRIDE_CPU, heatmap_scope=DEFAULT_HEATMAP_SCOPE,
    update_every=HEATMAP_UPDATE_EVERY, output_dir=OUTPUT_DIR, max_players=SO_VDV_TOI_DA,
    ncc_min=NCC_REF_GIU, so_frame_xac_nhan=SO_FRAME_XAC_NHAN,
    stop_event=None, pause_event=None, on_frame=None,
):
    """Lõi tracking duy nhất dùng chung cho cả CLI headless lẫn GUI."""
    dev = _giai_quyet_thiet_bi(device)
    scope = heatmap_scope if heatmap_scope in HEATMAP_SCOPES else DEFAULT_HEATMAP_SCOPE
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    reader = None
    try:
        fps, tong_frame, muc_tieu, canh_bao = _doc_thong_tin_video(cap, so_giay=so_giay, start_frame=start_frame)
        if tong_frame > 0 and start_frame >= tong_frame:
            raise ValueError(f"Mốc bắt đầu (frame {start_frame}) vượt quá tổng số frame ({tong_frame}).")
        for cb in canh_bao:
            print(f"[CẢNH BÁO] {cb}")

        tracker = BoTheoDoiSan(anh_mau, goc, ncc_min=ncc_min, so_frame_xac_nhan=so_frame_xac_nhan)
        detector = BoPhatHienVDV(che_do=che_do, max_players=max_players, device=dev)
        h, w = tracker.shape

        if detector.fasterrcnn is None:
            pad = 320
            ch, cw = h + 2 * pad, w + 2 * pad
            T_pad = np.array([[1.0, 0.0, float(pad)], [0.0, 1.0, float(pad)], [0.0, 0.0, 1.0]])
            T_unpad = np.array([[1.0, 0.0, float(-pad)], [0.0, 1.0, float(-pad)], [0.0, 0.0, 1.0]])
            # Nền trung vị nhiều frame xóa bóng VĐV đứng sẵn (tăng recall +14–19% trên các sân)
            span_bg = max(1, min(muc_tieu, tong_frame - int(start_frame))) if tong_frame > 0 else muc_tieu
            init_bg, init_valid = _khoi_tao_nen_trung_vi(cap, tracker, anh_mau, start_frame, span_bg, fps=fps, calib_frame=calib_frame_idx)
            nen_canvas = np.zeros((ch, cw, 3), np.uint8)
            da_co = np.zeros((ch, cw), bool)
            nen_canvas[pad:pad + h, pad:pad + w] = init_bg
            da_co[pad:pad + h, pad:pad + w] = init_valid
        else:
            pad = ch = cw = 0
            T_pad = T_unpad = nen_canvas = da_co = None

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        reader = _VideoPrefetcher(cap, muc_tieu, stop_event=stop_event, maxsize=3)

        stride = 1 if (detector.fasterrcnn is None or dev == "cuda") else max(1, int(stride_cpu))
        lich_su = deque(maxlen=5)
        diem_chan, frame_indices = [], []
        heat = tao_ma_tran(scope=scope)
        last_boxes = prev_toa_do = ()
        prev_pos = last_det_pt = None
        last_det_k = -1
        vel = (0.0, 0.0)
        mat_dau = frame_video = so_hop_le = so_bo_qua = so_mau_hm = so_ngoai_luoi = hm_updates = 0
        t0 = time.perf_counter()

        print(f"Bắt đầu [{detector.ten}] trên {dev.upper()} | scope={scope} | FPS={fps:.2f} | từ frame {start_frame} | stride={stride} | mục tiêu={muc_tieu} frame")
        while frame_video < muc_tieu:
            if stop_event is not None and stop_event.is_set():
                break
            if pause_event is not None and pause_event.is_set():
                time.sleep(0.05)
                continue
            frame = reader.read()
            if frame is None:
                break
            cur_frame_idx = int(start_frame) + frame_video
            frame_video += 1
            hien = frame.copy() if on_frame is not None else None

            ok, goc_t, H_t, M_ref_t, M_prev_t, tt_san = tracker.cap_nhat(frame, prev_boxes=last_boxes)
            M_t_ref = _inv_h(M_ref_t) if ok else None
            hm_dirty = False

            if ok and M_t_ref is not None:
                so_hop_le += 1
                boxes_cur = tuple(b for b in (_chieu_box_xyxy(M_prev_t, bx, (h, w)) for bx in last_boxes) if b is not None) if M_prev_t is not None else ()
                nen_u8 = m_nen = None
                if detector.fasterrcnn is None:
                    M_c2t, M_t2c = M_ref_t @ T_unpad, T_pad @ M_t_ref
                    nen_raw = cv2.warpPerspective(nen_canvas, M_c2t, (w, h), borderMode=cv2.BORDER_REPLICATE)
                    m_nen = cv2.erode(cv2.warpPerspective(da_co.astype(np.uint8) * 255, M_c2t, (w, h), flags=cv2.INTER_NEAREST), _K_VIEN) > 0
                    nen_u8 = frame.copy(); nen_u8[m_nen] = nen_raw[m_nen]

                chay_detect = (stride == 1) or (so_hop_le % stride == 1) or (not boxes_cur)
                if chay_detect:
                    kq, _ = detector.phat_hien(frame, goc_t, H_t, nen_u8=nen_u8, prev_toa_do=prev_toa_do)
                else:
                    kq = []
                    dt_d = max(1, min(stride - 1, so_hop_le - last_det_k)) if last_det_pt is not None else 0
                    for bx in boxes_cur:
                        chan = (0.5 * (bx[0] + bx[2]), float(bx[3]))
                        sx, sy = chieu(H_t, [chan])[0]
                        if max_players == 1 and dt_d > 0:
                            sx = float(np.clip(sx + vel[0] * dt_d, DET_CLIP_X[0], DET_CLIP_X[1] - 1e-4))
                            sy = float(np.clip(sy + vel[1] * dt_d, DET_CLIP_Y[0], DET_CLIP_Y[1] - 1e-4))
                        if _trong_vung_phat_hien(sx, sy):
                            kq.append((1.0, bx, chan, (float(sx), float(sy)), -1.0))

                if detector.fasterrcnn is None and m_nen is not None and (tracker.frame_idx % 10 == 0 or m_nen.mean() < 0.90):
                    m_ngoai = _mask_ngoai((h, w), *(tuple(it[1] for it in kq) + boxes_cur), dem=25)
                    f_can = cv2.warpPerspective(frame, M_t2c, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
                    v_can = cv2.erode(cv2.warpPerspective(m_ngoai, M_t2c, (cw, ch), flags=cv2.INTER_NEAREST), _K_VIEN) > 0
                    moi, cu = v_can & (~da_co), v_can & da_co
                    if moi.any():
                        nen_canvas[moi], da_co[moi] = f_can[moi], True
                    if cu.any():
                        nen_canvas[cu] = cv2.addWeighted(nen_canvas[cu], 0.90, f_can[cu], 0.10, 0)

                if hien is not None and (H_inv := _inv_h(H_t)) is not None:
                    _ve_khung_san_len_anh(hien, H_inv, mau=(0, 255, 0), day=1)

                if kq:
                    last_boxes, prev_toa_do = tuple(it[1] for it in kq), tuple(it[3] for it in kq)
                    if max_players == 1:
                        cur_pt = kq[0][3]
                        if chay_detect:
                            if last_det_pt is not None and 1 <= (so_hop_le - last_det_k) <= 4:
                                dt_k = float(so_hop_le - last_det_k)
                                vx, vy = (cur_pt[0] - last_det_pt[0]) / dt_k, (cur_pt[1] - last_det_pt[1]) / dt_k
                                spd = math.hypot(vx, vy)
                                if spd <= MAX_JUMP_M_PER_FRAME / dt_k:
                                    s_v = min(1.0, VEL_CAP_M / max(spd, 1e-6))
                                    vel = (VEL_DAMP * vx * s_v, VEL_DAMP * vy * s_v)
                                else:
                                    vel = (0.0, 0.0)
                            else:
                                vel = (0.0, 0.0)
                            last_det_pt, last_det_k = cur_pt, so_hop_le
                        if mat_dau >= 3 or (prev_pos is not None and math.hypot(cur_pt[0] - prev_pos[0], cur_pt[1] - prev_pos[1]) > MAX_JUMP_M_PER_FRAME):
                            lich_su.clear()
                        mat_dau, prev_pos = 0, cur_pt
                        lich_su.append(cur_pt)
                        muot = np.median(lich_su, axis=0)
                        tx, ty = float(muot[0]), float(muot[1])
                        diem_chan.append((tx, ty)); frame_indices.append(cur_frame_idx)
                        added = cap_nhat_heatmap(heat, tx, ty, scope=scope)
                        so_mau_hm += added; so_ngoai_luoi += (added == 0)
                        if hien is not None:
                            _ve_nhan_vdv(hien, kq[0][1], kq[0][2], tx, ty, kq[0][4], is_warp=not chay_detect)
                    else:
                        mat_dau = 0
                        for idx_p, it in enumerate(kq):
                            tx, ty = it[3]
                            diem_chan.append((tx, ty)); frame_indices.append(cur_frame_idx)
                            added = cap_nhat_heatmap(heat, tx, ty, scope=scope)
                            so_mau_hm += added; so_ngoai_luoi += (added == 0)
                            if hien is not None and idx_p == 0:
                                _ve_nhan_vdv(hien, it[1], it[2], tx, ty, it[4], is_warp=not chay_detect)
                else:
                    mat_dau += 1
                    diem_chan.append((np.nan, np.nan)); frame_indices.append(cur_frame_idx)
                    if mat_dau >= 3:
                        lich_su.clear(); vel = (0.0, 0.0); last_det_pt = None
                    if mat_dau < 12 and boxes_cur:
                        last_boxes = boxes_cur
                    else:
                        last_boxes = prev_toa_do = (); prev_pos = None

                if so_hop_le % max(1, int(update_every)) == 0:
                    hm_dirty = True; hm_updates += 1
            else:
                so_bo_qua += 1
                lich_su.clear()
                last_boxes = prev_toa_do = (); prev_pos = last_det_pt = None
                vel, mat_dau = (0.0, 0.0), 0
                if hien is not None:
                    cv2.putText(hien, tt_san, (10, 30), CHU, 0.72, (0, 0, 255), 2)

            if on_frame is not None:
                dt = max(time.perf_counter() - t0, 1e-6)
                proc_fps = frame_video / dt
                on_frame({
                    "type": "frame", "vis": hien, "heat": heat.copy() if hm_dirty else None,
                    "hm_dirty": hm_dirty, "hm_updates": hm_updates, "frame_video": frame_video,
                    "muc_tieu": muc_tieu, "so_hop_le": so_hop_le, "so_bo_qua": so_bo_qua,
                    "so_mau_hm": so_mau_hm, "so_ngoai_luoi": so_ngoai_luoi, "proc_fps": proc_fps,
                    "elapsed": dt, "eta": max(0.0, (muc_tieu - frame_video) / max(proc_fps, 1e-3)),
                    "stride": stride, "det": detector.ten, "device": dev.upper(),
                    "fallback_note": detector.fallback_note, "tt_san": tt_san,
                })
            elif frame_video % 250 == 0:
                print(f"Đã xử lý {frame_video}/{muc_tieu} frame (OK: {so_hop_le} | BQ: {so_bo_qua} | HM: {so_mau_hm})...")

        if frame_video == 0:
            raise RuntimeError("Không đọc được frame nào từ đoạn video đã chọn.")
        elapsed = max(time.perf_counter() - t0, 1e-6)
        end_frame = int(start_frame) + frame_video - 1
        paths = _tao_duong_dan_xuat(video_path, start_frame, end_frame, scope, output_dir, detector.ten, dev, stride)
        meta = {
            "video_name": Path(video_path).name, "video_fps": round(fps, 3), "processed_size": [w, h],
            "start_frame": int(start_frame), "end_frame": int(end_frame), "frames_processed": int(frame_video),
            "timeline_sec": round(frame_video / fps, 2), "valid_court_frames": int(so_hop_le),
            "valid_court_sec": round(so_hop_le / fps, 2), "skipped_frames": int(so_bo_qua),
            "detected_samples": int(sum(np.isfinite(p[0]) for p in diem_chan)),
            "heatmap_samples": int(so_mau_hm), "outside_grid_samples": int(so_ngoai_luoi),
            "heatmap_scope": scope, "grid_shape": list(heat.shape), "detector": detector.ten,
            "device": dev, "stride": int(stride), "max_players": int(max_players),
            "ncc_min": float(ncc_min), "confirm_frames": int(so_frame_xac_nhan),
            "corners_px": np.asarray(goc, dtype=float).tolist(), "calib_frame": int(calib_frame_idx),
            "elapsed_sec": round(elapsed, 2), "proc_fps": round(frame_video / elapsed, 2),
            "fallback_note": detector.fallback_note, "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        d = _luu_bo_ket_qua(diem_chan, frame_indices, heat, paths, meta, f"Heatmap — {Path(video_path).stem[:32]} ({HEATMAP_SCOPES[scope]['label']})")
        print(f"Hoàn thành trong {elapsed:.1f}s ({meta['proc_fps']:.2f} FPS)! Đã lưu {meta['detected_samples']}/{len(d)} mẫu ({so_mau_hm} trong lưới {scope}) → {paths['dir']}")
        return {"heat": heat, "diem": d, "paths": paths, "meta": meta, "hm_updates": hm_updates}
    finally:
        th_done = reader.close() if reader is not None else True
        if th_done:
            cap.release()

def _chay_headless(video_path, so_giay=SO_GIAY, che_do="auto", max_players=SO_VDV_TOI_DA, ncc_min=NCC_REF_GIU, so_frame_xac_nhan=SO_FRAME_XAC_NHAN, start_sec=0.0, start_from_calib=False, device="auto", stride_cpu=STRIDE_CPU, heatmap_scope=DEFAULT_HEATMAP_SCOPE, output_dir=OUTPUT_DIR, corners=None, calib_frame=None):
    if corners is None or calib_frame is None:
        raise ValueError("Chế độ --no-show cần truyền ĐỦ cả --corners và --calib-frame.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    try:
        fps, _, _, _ = _doc_thong_tin_video(cap, so_giay=so_giay, start_frame=0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(calib_frame))
        anh_mau = doc_frame(cap)
        if anh_mau is None:
            raise RuntimeError(f"Không đọc được frame hiệu chuẩn {calib_frame}.")
    finally:
        cap.release()
    sf = int(calib_frame) if start_from_calib else int(round(max(0.0, float(start_sec)) * fps))
    return chay_pipeline(video_path, np.float32(corners), anh_mau, int(calib_frame), so_giay, sf, che_do, device, stride_cpu, heatmap_scope, HEATMAP_UPDATE_EVERY, output_dir, max_players, ncc_min, so_frame_xac_nhan)

def _tao_du_lieu_gia():
    """Mô phỏng di chuyển theo lượt cầu (Markov walk) mới mỗi lần chạy — tạo dáng cánh bướm thực tế."""
    rng = np.random.default_rng()
    n = SO_GIAY * 25
    style = rng.choice(["all_round", "net_attack", "defensive"])
    base_x = float(rng.uniform(2.38, 2.82))
    base_y = float(rng.uniform(3.55, 4.10) + (0.28 if style == "defensive" else (-0.22 if style == "net_attack" else 0.0)))
    # 6 vùng mục tiêu: lưới trái/phải, thủ ngang trái/phải, cuối sân trái/phải + bỏ nhỏ giữa
    zones = np.array([
        [0.85, 1.35], [4.33, 1.35],   # 2 góc trên lưới
        [0.72, 3.85], [4.46, 3.85],   # 2 biên thủ ngang
        [0.95, 6.15], [4.23, 6.15],   # 2 góc cuối sân
        [2.60, 1.85],                 # khu vực trước lưới
    ], dtype=float)
    w_map = {
        "all_round":  np.array([0.17, 0.17, 0.14, 0.14, 0.16, 0.16, 0.06]),
        "net_attack": np.array([0.23, 0.23, 0.11, 0.11, 0.10, 0.10, 0.12]),
        "defensive":  np.array([0.10, 0.10, 0.21, 0.21, 0.17, 0.17, 0.04]),
    }
    w = w_map[style].copy()
    bias = float(rng.uniform(0.80, 1.25))  # bất đối xứng thuận tay/trái tay
    w[[0, 2, 4]] *= bias
    w[[1, 3, 5]] *= (2.0 - bias)
    w = np.clip(w, 0.02, None); w /= w.sum()

    pts = []
    pos = np.array([base_x, base_y], dtype=float)
    serve_left = bool(rng.integers(0, 2))

    def move_to(dst, steps, noise=0.055):
        nonlocal pos
        steps = max(2, int(steps))
        t = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, steps))  # tăng/giảm tốc mượt
        d = dst - pos
        perp = np.array([-d[1], d[0]])
        ln = float(np.hypot(perp[0], perp[1]))
        arc = (perp / ln) * float(rng.uniform(-0.18, 0.18)) if ln > 0.4 else np.zeros(2)
        seg = pos + t[:, None] * d + (np.sin(np.linspace(0.0, np.pi, steps))[:, None] * arc) + rng.normal(0.0, noise, (steps, 2))
        pts.append(seg)
        pos = dst.copy()

    def dwell(center, steps, std=0.08):
        nonlocal pos
        steps = max(1, int(steps))
        pts.append(center + rng.normal(0.0, std, (steps, 2)))
        pos = center.copy()

    while sum(len(a) for a in pts) < n:
        # Giao/đỡ cầu gần chữ T
        sv = np.array([2.15 if serve_left else 3.05, float(rng.uniform(2.15, 2.55))]) + rng.normal(0.0, 0.12, 2)
        serve_left = not serve_left
        move_to(sv, rng.integers(8, 15))
        dwell(sv, rng.integers(6, 14), std=0.07)
        move_to(np.array([base_x, base_y]) + rng.normal(0.0, 0.15, 2), rng.integers(7, 13))

        for _ in range(int(rng.integers(6, 17))):
            z_idx = int(rng.choice(len(zones), p=w))
            tgt = zones[z_idx] + rng.normal(0.0, 0.28, 2)
            move_to(tgt, rng.integers(6, 14), noise=0.05)
            dwell(tgt, rng.integers(2, 6), std=0.07)
            # Về thủ tâm sân, lệch nhẹ về phía đối diện cú đánh như VĐV thật
            shade_x = -0.22 if tgt[0] < base_x else 0.22
            base_now = np.array([base_x + shade_x, base_y]) + rng.normal(0.0, 0.22, 2)
            move_to(base_now, rng.integers(7, 15), noise=0.05)
            dwell(base_now, rng.integers(5, 13), std=0.11)
            if sum(len(a) for a in pts) >= n:
                break
        # Nghỉ giữa lượt cầu
        rest = np.array([base_x, base_y]) + rng.normal(0.0, 0.45, 2)
        move_to(rest, rng.integers(8, 16))
        dwell(rest, rng.integers(6, 14), std=0.12)

    out = np.vstack(pts)[:n]
    out[:, 0] = np.clip(out[:, 0], -0.25, RONG_DON + 0.25)
    out[:, 1] = np.clip(out[:, 1], 0.35, DAI_NUA_SAN + 0.20)
    return out

def chay_thu_du_lieu_gia(hien_thi=True, scope=DEFAULT_HEATMAP_SCOPE, output_dir=OUTPUT_DIR):
    out_dir = Path(output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    return tao_heatmap(_tao_du_lieu_gia(), out_dir / f"demo_{scope}_heat.npy", out_dir / f"demo_{scope}_heatmap.png", f"Heatmap thử — dữ liệu giả 10 phút [{HEATMAP_SCOPES[scope]['label']}]", hien_thi, scope)

# ==============================================================================
# PHẦN 6: GUI TKINTER (CẤU HÌNH → HIỆU CHUẨN → LIVE HEATMAP)
# ==============================================================================
class BadmintonHeatmapApp:
    """Ứng dụng desktop mặc định (tkinter/ttk) tự co giãn theo độ phân giải & DPI."""

    def __init__(self, root, initial_args=None):
        self.root = root
        self.root.title(f"Badminton Motion + Heatmap — {TEAM_NAME}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._logo_header = self._icon_photo = None
        if LOGO_PATH.is_file():
            try:
                logo_pil = Image.open(LOGO_PATH).convert("RGBA")
                self._icon_photo = ImageTk.PhotoImage(logo_pil.resize((64, 64), Image.Resampling.LANCZOS))
                self._logo_header = ImageTk.PhotoImage(logo_pil.resize((52, 52), Image.Resampling.LANCZOS))
                self.root.iconphoto(True, self._icon_photo)
            except Exception:
                self._logo_header = self._icon_photo = None

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.win_max_w, self.win_max_h = max(960, sw - 48), max(600, sh - 84)
        self.vid_max_w = min(760, max(500, int(self.win_max_w * 0.57)))
        self.vid_max_h = min(460, max(300, self.win_max_h - 220))
        self.hm_w, self.hm_h = min(430, max(330, self.win_max_w - self.vid_max_w - 72)), self.vid_max_h
        self.cal_max_w, self.cal_max_h = min(960, self.win_max_w - 56), min(540, self.win_max_h - 215)

        self.cap, self.worker, self.poll_id = None, None, None
        self.active_run_id = 0
        self.active_stop_event = self.active_pause_event = None
        self.run_active = False
        self.latest_heat, self.latest_scope = tao_ma_tran(DEFAULT_HEATMAP_SCOPE), DEFAULT_HEATMAP_SCOPE
        self.last_paths, self.last_meta, self._photo_refs = None, {}, {}

        g = lambda k, d: getattr(initial_args, k, d)
        mode_in = g("mode", None) or "run"
        self.var_video = tk.StringVar(value=g("video", "") or VIDEO_PATH)
        self.var_mode = tk.StringVar(value="cut_train" if mode_in in ("cut", "train") else mode_in)
        self.var_seconds = tk.StringVar(value=str(g("seconds", SO_GIAY)))
        self.var_start_sec = tk.StringVar(value=str(g("start_sec", 0.0)))
        self.var_start_from_calib = tk.BooleanVar(value=bool(g("start_from_calib", False)))
        det_init = g("detector", "auto")
        dev_init = g("device", "auto")
        self.var_detector = tk.StringVar(value=DETECTOR_LABELS.get(det_init, DETECTOR_LABELS["auto"]))
        self.var_device = tk.StringVar(value=DEVICE_LABELS.get(dev_init, DEVICE_LABELS["auto"]))
        self.var_stride_cpu = tk.StringVar(value=str(g("stride_cpu", STRIDE_CPU)))
        self.var_update_every = tk.StringVar(value=str(g("update_every", HEATMAP_UPDATE_EVERY)))
        self.var_scope_label = tk.StringVar(value=HEATMAP_SCOPES[g("heatmap_scope", DEFAULT_HEATMAP_SCOPE)]["label"])
        self.var_out_dir = tk.StringVar(value=str(g("output_dir", OUTPUT_DIR)))
        self.var_info = tk.StringVar(value="Chưa chọn video.")
        self.var_warn = tk.StringVar(value="Chọn một file video để kiểm tra FPS và thời lượng.")
        self.var_hint = tk.StringVar(value="")

        self.cli_players = int(g("players", SO_VDV_TOI_DA))
        self.cli_ncc_min = float(g("ncc_min", NCC_REF_GIU))
        self.cli_confirm = int(g("confirm_frames", SO_FRAME_XAC_NHAN))
        self.cli_corners = _parse_corners_arg(g("corners", None))
        self.cli_calib_frame = g("calib_frame", None)

        self.container = ttk.Frame(self.root, padding=UI_THEME["pad"])
        self.container.pack(fill="both", expand=True)
        self._build_launcher()
        if self.var_video.get():
            self._refresh_video_info()

    def _scope_key(self):
        return next((k for k, c in HEATMAP_SCOPES.items() if c["label"] == self.var_scope_label.get()), DEFAULT_HEATMAP_SCOPE)

    def _det_key(self):
        val = self.var_detector.get().strip()
        return next((k for k, v in DETECTOR_LABELS.items() if val == v or val == k), "auto")

    def _dev_key(self):
        val = self.var_device.get().strip()
        return next((k for k, v in DEVICE_LABELS.items() if val == v or val == k), "auto")

    def _open_help_dialog(self):
        win = tk.Toplevel(self.root)
        win.title(f"Giải thích tùy chọn — {TEAM_NAME}")
        win.transient(self.root)
        frm = ttk.Frame(win, padding=14)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Giải thích nhanh các thuật ngữ & tùy chọn", font=UI_THEME["font_section"]).pack(anchor="w", pady=(0, 8))
        info_txt = (
            "1. Bộ phát hiện (Detector)\n"
            "  • auto: Tự ưu tiên FasterRCNN (nếu có weights/), không có thì dùng CNN2Lop.\n"
            "  • rcnn — FasterRCNN-MobileNetV3-320-FPN: Mô hình PHÁT HIỆN ĐỐI TƯỢNG đã huấn\n"
            "    luyện sẵn (pretrained trên MS COCO). KHÔNG phải thư viện pose/skeleton (như MediaPipe).\n"
            "    Nhóm tối ưu cắt ROI quanh sân, rút gọn RPN & channels_last trên CPU.\n"
            "  • cnn — Motion + CNN2Lop: Mạng CNN phân loại 2 lớp (0_nen / 1_vdv) do NHÓM TỰ TRAIN\n"
            "    (4 khối Conv + 2 lớp Linear), kết hợp tách nền chuyển động. Lưu ý: CNN KHÔNG dựa\n"
            "    trên kiến trúc RCNN — chỉ dùng FasterRCNN làm 'teacher' để tự gán nhãn ảnh cắt.\n\n"
            "2. Thiết bị chạy (Device)\n"
            "  • cuda: Tăng tốc bằng card đồ họa rời NVIDIA GPU (cần hỗ trợ CUDA).\n"
            "  • cpu: Chạy hoàn toàn trên CPU (không cần GPU rời).\n"
            "  • auto: Tự chọn CUDA nếu máy có GPU NVIDIA, không có thì chạy CPU.\n\n"
            "3. Stride CPU (Bước nhảy phát hiện trên CPU)\n"
            "  • Stride = 1: Chạy AI nhận diện trên MỌI frame hợp lệ (chính xác tối đa).\n"
            "  • Stride = 2: Chạy AI cách 2 frame (1 frame AI + 1 frame nội suy theo chuyển động\n"
            "    camera & ngoại suy vận tốc). Giúp CPU nhanh ~85–103% GPU (sai số trung vị ~1.6–3.5 cm,\n"
            "    p95 ~10–16 cm). Chỉ áp dụng khi chạy FasterRCNN trên CPU.\n\n"
            "4. Phạm vi heatmap (lưới ô vuông 10 × 10 cm = 0.1 m/ô)\n"
            "  • Chỉ trong sân đơn (67×52 ô): Phủ đúng vạch sân đơn 6.7 × 5.2 m.\n"
            "  • Cả sân + vùng ngoài vạch (72×67 ô): Gồm cả hành lang đánh đôi & mép chạy ngoài\n"
            "    vạch (7.2 × 6.7 m). File diem_chan.npy luôn lưu rộng để đổi chế độ xem lại bất cứ lúc nào."
        )
        txt_wrap = ttk.Frame(frm); txt_wrap.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(txt_wrap, orient="vertical")
        txt = tk.Text(txt_wrap, width=84, height=28, wrap="word", font=UI_THEME["font_body"], relief="groove", bd=1, padx=10, pady=8, bg="#f8fafc", yscrollcommand=sb.set)
        sb.configure(command=txt.yview)
        sb.pack(side="right", fill="y")
        txt.insert("1.0", info_txt)
        txt.configure(state="disabled")
        txt.pack(side="left", fill="both", expand=True)
        ttk.Button(frm, text="Đóng", command=win.destroy, width=10).pack(anchor="e", pady=(10, 0))

    def _mk_field(self, parent, row, col, label, widget_fn):
        ttk.Label(parent, text=label).grid(row=row, column=col * 2, sticky="w", padx=(0, 6), pady=3)
        w = widget_fn(parent)
        w.grid(row=row, column=col * 2 + 1, sticky="ew", pady=3, padx=(0, 14 if col == 0 else 0))
        return w

    def _unbind_cal_keys(self):
        for seq in ("<r>", "<R>", "<BackSpace>", "<Return>", "<Left>", "<Right>", "<Shift-Left>", "<Shift-Right>"):
            try:
                self.root.unbind(seq)
            except Exception:
                pass

    def _clear_container(self):
        self._unbind_cal_keys()
        if self.poll_id is not None:
            try:
                self.root.after_cancel(self.poll_id)
            except Exception:
                pass
            self.poll_id = None
        for w in self.container.winfo_children():
            w.destroy()

    def _release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _center_or_fit(self):
        self.root.update_idletasks()
        w = min(self.win_max_w, max(680, self.root.winfo_reqwidth()))
        h = min(self.win_max_h, max(460, self.root.winfo_reqheight()))
        self.root.geometry(f"{w}x{h}+{max(0, (self.root.winfo_screenwidth() - w) // 2)}+{max(0, (self.root.winfo_screenheight() - h) // 2 - 12)}")

    def _stop_worker(self, ask_msg=None):
        if ask_msg and self.run_active and self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno("Đang xử lý", ask_msg):
                return False
        if self.active_stop_event is not None:
            self.active_stop_event.set()
        if self.active_pause_event is not None:
            self.active_pause_event.clear()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=3.0)
        return True

    def _on_close(self):
        if not self._stop_worker("Tiến trình đang chạy. Dừng an toàn và thoát?"):
            return
        self._release_cap()
        self.root.destroy()

    def _build_launcher(self):
        self.run_active = False
        self.active_run_id += 1
        self._release_cap()
        self._clear_container()
        f = self.container

        # Header với logo & tên nhóm Skibidi Team
        hdr = ttk.Frame(f); hdr.pack(fill="x", pady=(0, 10))
        if self._logo_header is not None:
            ttk.Label(hdr, image=self._logo_header).pack(side="left", padx=(0, 10))
        hdr_txt = ttk.Frame(hdr); hdr_txt.pack(side="left", fill="x", expand=True)
        title_row = ttk.Frame(hdr_txt); title_row.pack(anchor="w")
        ttk.Label(title_row, text="Badminton Motion + Heatmap", font=UI_THEME["font_title"]).pack(side="left")
        tk.Label(title_row, text=f"  {TEAM_NAME}  ", font=UI_THEME["font_small"], fg="#ffffff", bg="#1e3a8a", padx=4, pady=2).pack(side="left", padx=(10, 0))
        gpu = f"CUDA (NVIDIA GPU): {torch.cuda.get_device_name(0)}" if CUDA_CO_SAN else "CPU only"
        ttk.Label(
            hdr_txt, text=f"OpenCV Live Heatmap + Matplotlib PNG  |  {gpu}  |  weights/cnn_vdv.pt: {'Có' if FILE_MODEL.is_file() else 'Chưa có'}",
            font=UI_THEME["font_small"], foreground=UI_THEME["muted_fg"],
        ).pack(anchor="w", pady=(2, 0))

        # 1. Nguồn video
        lf_vid = ttk.LabelFrame(f, text="1. Nguồn video", padding=8)
        lf_vid.pack(fill="x", pady=(0, 6))
        row_v = ttk.Frame(lf_vid); row_v.pack(fill="x")
        self.entry_video = ttk.Entry(row_v, textvariable=self.var_video)
        self.entry_video.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(row_v, text="Chọn video...", command=self._browse_video, width=14).pack(side="right")
        self.lbl_vid_name = ttk.Label(lf_vid, text="", font=UI_THEME["font_small"], foreground=UI_THEME["muted_fg"])
        self.lbl_vid_name.pack(anchor="w", pady=(3, 0))
        ttk.Label(lf_vid, textvariable=self.var_info, font=UI_THEME["font_mono"]).pack(anchor="w", pady=(3, 4))
        self.lbl_warn = tk.Label(lf_vid, textvariable=self.var_warn, justify="left", wraplength=660, fg=UI_THEME["muted_fg"], bg=UI_THEME["ok_bg"], anchor="w", padx=8, pady=5, relief="groove", bd=1, font=UI_THEME["font_small"])
        self.lbl_warn.pack(fill="x")

        # 2. Chế độ
        lf_mode = ttk.LabelFrame(f, text="2. Chế độ", padding=8)
        lf_mode.pack(fill="x", pady=(0, 6))
        mg = ttk.Frame(lf_mode); mg.pack(fill="x")
        mg.columnconfigure(0, weight=1); mg.columnconfigure(1, weight=1)
        for i, (txt, val) in enumerate([
            ("Chạy nhận diện + Live Heatmap", "run"), ("Mở heatmap .npy (chỉ diem_chan / heat)", "heatmap"),
            ("Chạy thử dữ liệu giả (ngẫu nhiên)", "demo"), ("Cắt ảnh & Train lại CNN2Lop", "cut_train"),
        ]):
            ttk.Radiobutton(mg, text=txt, variable=self.var_mode, value=val, command=self._update_hints).grid(row=i // 2, column=i % 2, sticky="w", pady=2)

        # 3. Tham số
        lf_opt = ttk.LabelFrame(f, text="3. Tham số xử lý & xuất file", padding=8)
        lf_opt.pack(fill="x", pady=(0, 8))
        grid = ttk.Frame(lf_opt); grid.pack(fill="x")
        grid.columnconfigure(1, weight=1); grid.columnconfigure(3, weight=1)
        self._mk_field(grid, 0, 0, "Thời lượng (giây, 600=10p):", lambda p: ttk.Entry(p, textvariable=self.var_seconds, width=16)).bind("<FocusOut>", lambda _e: self._refresh_video_info())
        self._mk_field(grid, 0, 1, "Bắt đầu (giây / mm:ss):", lambda p: ttk.Entry(p, textvariable=self.var_start_sec, width=16)).bind("<FocusOut>", lambda _e: self._refresh_video_info())
        self._mk_field(grid, 1, 0, "Bộ phát hiện:", lambda p: ttk.Combobox(p, textvariable=self.var_detector, values=tuple(DETECTOR_LABELS.values()), state="readonly", width=30)).bind("<<ComboboxSelected>>", lambda _e: self._update_hints())
        self._mk_field(grid, 1, 1, "Thiết bị chạy:", lambda p: ttk.Combobox(p, textvariable=self.var_device, values=tuple(DEVICE_LABELS.values()), state="readonly", width=26)).bind("<<ComboboxSelected>>", lambda _e: self._update_hints())
        self._mk_field(grid, 2, 0, "Phạm vi heatmap (ô 10cm):", lambda p: ttk.Combobox(p, textvariable=self.var_scope_label, values=tuple(c["label"] for c in HEATMAP_SCOPES.values()), state="readonly", width=30)).bind("<<ComboboxSelected>>", lambda _e: self._update_hints())
        self._mk_field(grid, 2, 1, "Cập nhật mỗi N valid frame:", lambda p: ttk.Entry(p, textvariable=self.var_update_every, width=26))
        self._mk_field(grid, 3, 0, "Stride CPU (2=tối ưu):", lambda p: ttk.Combobox(p, textvariable=self.var_stride_cpu, values=("1", "2", "3", "4"), state="readonly", width=30)).bind("<<ComboboxSelected>>", lambda _e: self._update_hints())

        def _out_widget(p):
            r = ttk.Frame(p)
            self.entry_out_dir = ttk.Entry(r, textvariable=self.var_out_dir)
            self.entry_out_dir.pack(side="left", fill="x", expand=True, padx=(0, 4))
            ttk.Button(r, text="...", width=3, command=self._browse_out_dir).pack(side="right")
            return r

        self._mk_field(grid, 3, 1, "Thư mục lưu:", _out_widget)
        ttk.Checkbutton(lf_opt, text="Bắt đầu tính thời lượng từ frame chọn 4 góc (bỏ tick = từ mốc 'Bắt đầu')", variable=self.var_start_from_calib).pack(anchor="w", pady=(6, 2))
        ttk.Label(lf_opt, textvariable=self.var_hint, font=UI_THEME["font_small"], foreground=UI_THEME["hint_fg"], wraplength=780).pack(anchor="w")

        btns = ttk.Frame(f); btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Kiểm tra FPS / Độ dài", command=self._refresh_video_info).pack(side="left")
        ttk.Button(btns, text="? Giải thích tùy chọn", command=self._open_help_dialog).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="Thoát", command=self._on_close, width=10).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Tiếp tục ▶", command=self._on_launcher_next, width=14).pack(side="right")

        self._update_hints()
        self.root.minsize(820, 540)
        self._center_or_fit()
        self.root.after(80, lambda: (
            self.entry_video.xview_moveto(1.0) if (self.var_video.get() and self.entry_video.winfo_exists()) else None,
            self.entry_out_dir.xview_moveto(1.0) if (self.var_out_dir.get() and self.entry_out_dir.winfo_exists()) else None,
        ))

    def _update_hints(self):
        notes, mode, det, dev, st = [], self.var_mode.get(), self._det_key(), self._dev_key(), self.var_stride_cpu.get()
        if mode == "heatmap":
            notes.append("⚠ Chỉ mở file diem_chan.npy hoặc heat.npy phục vụ heatmap; các file .npy khác (vd: frame_idx.npy) sẽ không hoạt động.")
        if mode == "cut_train":
            notes.append("⚠ Dùng FasterRCNN làm 'teacher' tự gán nhãn ảnh cắt rồi train CNN2Lop (độc lập, 2 lớp) vào MỘT file weights/cnn_vdv.pt (chọn NO để cộng dồn du_lieu/).")
        if det == "cnn" and not FILE_MODEL.is_file():
            notes.append("⚠ Chưa có 'weights/cnn_vdv.pt' — hãy chạy 'Cắt ảnh & Train lại CNN2Lop' trước.")
        if dev == "cuda" and not CUDA_CO_SAN:
            notes.append("⚠ Máy không có GPU NVIDIA CUDA — hãy đổi sang 'cpu' hoặc 'auto'.")
        if dev == "cpu" and det in ("auto", "rcnn") and st == "1":
            notes.append("ℹ Stride CPU = 1 (nhận diện mọi frame) chậm ~1.5× so với Stride = 2 (chạy AI cách 2 frame + nội suy, nhanh ~85–103% GPU, sai số trung vị ~1.6–3.5cm, p95 ~10–16cm).")
        elif dev == "cuda" or det == "cnn":
            notes.append("ℹ Stride CPU chỉ áp dụng cho FasterRCNN trên CPU (CUDA / CNN luôn stride = 1).")
        if self._scope_key() == "full":
            notes.append("ℹ Lưới 72×67 ô (0.1 m/ô) gồm cả hành lang đánh đôi & mép chạy ngoài vạch sân đơn.")
        self.var_hint.set("  ".join(notes))

    def _browse_video(self):
        chon = filedialog.askopenfilename(title="Chọn video trận đấu cầu lông", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")])
        if chon:
            self.cli_corners = self.cli_calib_frame = None
            self.var_video.set(chon); self._refresh_video_info()
            self.root.after(80, lambda: self.entry_video.xview_moveto(1.0) if self.entry_video.winfo_exists() else None)

    def _browse_out_dir(self):
        if (chon := filedialog.askdirectory(title="Chọn thư mục lưu kết quả")):
            self.var_out_dir.set(chon)
            self.root.after(80, lambda: self.entry_out_dir.xview_moveto(1.0) if self.entry_out_dir.winfo_exists() else None)

    def _parse_cfg(self):
        raw_sec = float(self.var_seconds.get().strip() or SO_GIAY)
        if not math.isfinite(raw_sec) or raw_sec < 1:
            raise ValueError("Thời lượng (giây) phải là số >= 1.")
        raw_upd = float(self.var_update_every.get().strip() or HEATMAP_UPDATE_EVERY)
        if not math.isfinite(raw_upd) or raw_upd < 1:
            raise ValueError("Số frame cập nhật heatmap phải >= 1.")
        return (
            int(round(raw_sec)), _parse_thoi_gian(self.var_start_sec.get()), int(round(raw_upd)),
            max(1, int(float(self.var_stride_cpu.get().strip() or STRIDE_CPU))),
            _giai_quyet_thiet_bi(self._dev_key()),
            Path(self.var_out_dir.get().strip() or str(OUTPUT_DIR)), self._scope_key(),
        )

    def _refresh_video_info(self):
        vp = self.var_video.get().strip()
        if not vp or not Path(vp).is_file():
            self.lbl_vid_name.configure(text="")
            self.var_info.set("Chưa chọn file video hợp lệ.")
            self.var_warn.set("Chọn một file video để kiểm tra FPS và thời lượng.")
            self.lbl_warn.configure(fg=UI_THEME["muted_fg"], bg=UI_THEME["ok_bg"])
            return []
        self.lbl_vid_name.configure(text=f"File: {Path(vp).name}")
        try:
            raw_sec = float(self.var_seconds.get().strip() or SO_GIAY)
            if not math.isfinite(raw_sec) or raw_sec < 1:
                raise ValueError("Thời lượng phải >= 1.")
            so_giay, start_sec = int(round(raw_sec)), _parse_thoi_gian(self.var_start_sec.get())
        except (ValueError, OverflowError) as e:
            self.var_warn.set(f"⚠ Tham số thời gian chưa hợp lệ: {e}")
            self.lbl_warn.configure(fg=UI_THEME["warn_fg"], bg=UI_THEME["warn_bg"])
            return []

        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            self.var_info.set("Không mở được file video.")
            self.var_warn.set("⚠ OpenCV không mở được file này.")
            self.lbl_warn.configure(fg=UI_THEME["warn_fg"], bg=UI_THEME["warn_bg"])
            return []
        try:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps, _, _, _ = _doc_thong_tin_video(cap, so_giay=so_giay, start_frame=0)
            fps, tong, muc_tieu, cb = _doc_thong_tin_video(cap, so_giay=so_giay, start_frame=int(round(start_sec * fps)))
            self.var_info.set(f"{w}x{h} @ {fps:.2f} FPS | {tong:,} frame ({_dinh_dang_thoi_gian(tong / fps if fps > 0 else 0)}) | Mục tiêu {so_giay}s = {muc_tieu:,} frame")
            self.var_warn.set(("⚠ " + "\n⚠ ".join(cb)) if cb else "✓ FPS và thời lượng video đáp ứng đủ mục tiêu.")
            self.lbl_warn.configure(fg=UI_THEME["warn_fg" if cb else "ok_fg"], bg=UI_THEME["warn_bg" if cb else "ok_bg"])
            return cb
        finally:
            cap.release()

    def _on_launcher_next(self):
        mode = self.var_mode.get()
        if mode == "heatmap":
            init_d = Path(self.var_out_dir.get() or str(OUTPUT_DIR))
            p = filedialog.askopenfilename(title="Chọn file diem_chan.npy hoặc heat.npy", initialdir=str(init_d.resolve() if init_d.exists() else BASE_DIR), filetypes=[("NumPy array", "*.npy"), ("All files", "*.*")])
            if p:
                self._open_saved_viewer(npy_path=Path(p))
            return
        if mode == "demo":
            scope, out_dir = self._scope_key(), Path(self.var_out_dir.get().strip() or str(OUTPUT_DIR))
            diem = _tao_du_lieu_gia(); out_dir.mkdir(parents=True, exist_ok=True)
            ht = tao_ma_tran(scope=scope); cap_nhat_heatmap(ht, diem[:, 0], diem[:, 1], scope=scope)
            np.save(out_dir / f"demo_{scope}_heat.npy", ht)
            self._open_saved_viewer(arr_override=diem, title_override=f"Demo 10 phút — {HEATMAP_SCOPES[scope]['label']}")
            return

        vp = self.var_video.get().strip()
        if not vp or not Path(vp).is_file():
            messagebox.showerror("Thiếu video", "Vui lòng chọn file video hợp lệ."); return
        try:
            so_giay, start_sec, update_every, stride_cpu, device_chon, out_dir, scope = self._parse_cfg()
        except (ValueError, OverflowError) as e:
            messagebox.showerror("Tham số không hợp lệ", str(e)); return
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("Đang dọn luồng cũ", "Tiến trình trước đang dừng lại. Đợi vài giây rồi thử lại."); return

        det_chon = self._det_key()
        if det_chon == "cnn" and not FILE_MODEL.is_file():
            messagebox.showerror("Thiếu model", f"Không tìm thấy '{FILE_MODEL}'. Hãy chạy 'Cắt ảnh & Train lại CNN2Lop' trước."); return

        if mode == "cut_train":
            clear_old = False
            if (THU_MUC_DU_LIEU / LOP[0]).exists() and any((THU_MUC_DU_LIEU / LOP[0]).glob("*.jpg")):
                ans = messagebox.askyesnocancel("Dữ liệu du_lieu/ đã tồn tại", "YES: XÓA ảnh cũ trước khi cắt.\nNO: THÊM ảnh mới vào du_lieu/ hiện tại.\nCancel: Hủy.")
                if ans is None:
                    return
                clear_old = bool(ans)
            self.run_cfg = {"mode": "cut_train", "video_path": vp, "so_giay": so_giay, "start_sec": start_sec, "start_from_calib": True, "che_do": "rcnn", "device": device_chon, "stride_cpu": stride_cpu, "update_every": update_every, "output_dir": out_dir, "scope": scope, "clear_existing": clear_old}
            self._build_calibration()
            return

        cb = self._refresh_video_info()
        if cb and not messagebox.askyesno("Cảnh báo FPS / Thời lượng", "\n\n".join(cb) + "\n\nBạn có muốn tiếp tục chạy không?"):
            return
        self.run_cfg = {
            "mode": "run", "video_path": vp, "so_giay": so_giay, "start_sec": start_sec,
            "start_from_calib": bool(self.var_start_from_calib.get()), "che_do": det_chon,
            "device": device_chon, "stride_cpu": stride_cpu, "update_every": update_every,
            "output_dir": out_dir, "scope": scope, "max_players": self.cli_players,
            "ncc_min": self.cli_ncc_min, "confirm_frames": self.cli_confirm,
        }
        if self.cli_corners is not None and self.cli_calib_frame is not None:
            cap_c = cv2.VideoCapture(vp)
            if cap_c.isOpened():
                cap_c.set(cv2.CAP_PROP_POS_FRAMES, int(self.cli_calib_frame))
                anh_m = doc_frame(cap_c)
                self.cal_fps, _, _, _ = _doc_thong_tin_video(cap_c, so_giay=so_giay, start_frame=0)
                cap_c.release()
                if anh_m is not None:
                    self._build_live_view(self.cli_corners, anh_m, int(self.cli_calib_frame))
                    return
            else:
                cap_c.release()
        self._build_calibration()

    def _open_saved_viewer(self, npy_path=None, arr_override=None, title_override=None):
        meta_info = None
        if arr_override is not None:
            arr, name_lbl = np.asarray(arr_override, dtype=float), title_override or "Heatmap"
        else:
            try:
                arr = np.load(npy_path)
            except Exception as e:
                messagebox.showerror("Lỗi mở file", f"Không đọc được '{npy_path.name}':\n{e}"); return
            short_dir = npy_path.parent.name if npy_path.name in ("diem_chan.npy", "heat.npy", "frame_idx.npy") else ""
            name_lbl = f"{short_dir}/{npy_path.name}" if short_dir else npy_path.name
            meta_guess = npy_path.with_name("meta.json") if short_dir else npy_path.with_name(npy_path.name.replace("_diem_chan.npy", "_meta.json").replace("_heat.npy", "_meta.json"))
            if meta_guess.is_file() and meta_guess != npy_path:
                try:
                    meta_info = json.loads(meta_guess.read_text(encoding="utf-8"))
                except Exception:
                    pass
        is_points = (arr.ndim == 2 and arr.shape[1] == 2)
        if not is_points and arr.ndim != 2:
            messagebox.showerror("File .npy không hợp lệ", f"Chỉ hỗ trợ file heatmap (diem_chan.npy dạng (N,2) hoặc heat.npy dạng 2D).\nFile này có kích thước {arr.shape} nên không thể mở."); return

        win = tk.Toplevel(self.root)
        win.title(f"Xem Heatmap — {name_lbl}")
        win.transient(self.root)
        frm = ttk.Frame(win, padding=10); frm.pack(fill="both", expand=True)
        init_sc = self._scope_key() if is_points else _suy_ra_scope_tu_heat(arr)
        var_sc, var_stat = tk.StringVar(value=HEATMAP_SCOPES[init_sc]["label"]), tk.StringVar(value="")

        top = ttk.Frame(frm); top.pack(side="top", fill="x", pady=(0, 6))
        ttk.Label(top, text="Phạm vi hiển thị:").pack(side="left", padx=(0, 6))
        cb = ttk.Combobox(top, textvariable=var_sc, values=tuple(c["label"] for c in HEATMAP_SCOPES.values()), state="readonly" if is_points else "disabled", width=32)
        cb.pack(side="left")
        bot = ttk.Frame(frm); bot.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Label(frm, textvariable=var_stat, font=UI_THEME["font_mono"], wraplength=540, justify="left").pack(side="bottom", anchor="w", pady=(4, 0))
        holder_cv = ttk.Frame(frm); holder_cv.pack(side="top", fill="both", expand=True)
        state = {"fig": None, "heat": None, "scope": init_sc}
        fig_h = min(5.8, max(4.2, (self.win_max_h - 190) / 96.0))

        def cleanup():
            if state["fig"] is not None:
                state["fig"].clear(); state["fig"] = None
            win.destroy()

        def render(*_a):
            key = next((k for k, c in HEATMAP_SCOPES.items() if c["label"] == var_sc.get()), DEFAULT_HEATMAP_SCOPE)
            extra = f"\nMeta: {meta_info.get('detector', '')} [{str(meta_info.get('device', '')).upper()}, s={meta_info.get('stride', '')}] | Frame {meta_info.get('start_frame', '?')}–{meta_info.get('end_frame', '?')} ({meta_info.get('valid_court_sec', '?')}s play, {meta_info.get('proc_fps', '?')} FPS)" if meta_info else ""
            if is_points:
                ht = tao_ma_tran(scope=key)
                n_in = cap_nhat_heatmap(ht, arr[:, 0], arr[:, 1], scope=key)
                fin = np.isfinite(arr[:, 0]); n_fin = int(fin.sum())
                if n_fin:
                    pts = arr[fin]
                    out_s = int(((pts[:, 0] < 0) | (pts[:, 0] >= RONG_DON) | (pts[:, 1] < 0) | (pts[:, 1] >= DAI_NUA_SAN)).sum())
                    var_stat.set(f"Hợp lệ: {n_fin:,}/{len(arr):,} | Trong lưới {key}: {n_in:,} | Ngoài sân đơn: {out_s:,} ({100*out_s/n_fin:.1f}%) | x=[{pts[:,0].min():.2f}, {pts[:,0].max():.2f}] y=[{pts[:,1].min():.2f}, {pts[:,1].max():.2f}]{extra}")
                else:
                    var_stat.set(f"Không có điểm hợp lệ nào trong file.{extra}")
            else:
                ht, key = arr, _suy_ra_scope_tu_heat(arr)
                var_stat.set(f"Ma trận: {arr.shape[0]}×{arr.shape[1]} | Tổng lượt: {int(arr.sum()):,} | Max ô: {int(arr.max()):,}{extra}")
            if state["fig"] is not None:
                state["fig"].clear()
            for child in holder_cv.winfo_children():
                child.destroy()
            short = name_lbl if len(name_lbl) <= 38 else f"{name_lbl[:20]}…{name_lbl[-15:]}"
            fig = _tao_hinh_heatmap_mpl(ht, f"{short}\n[{HEATMAP_SCOPES[key]['label']}]", key)
            fig.set_size_inches(fig_h * 0.93, fig_h); fig.set_dpi(96)
            cv = FigureCanvasTkAgg(fig, master=holder_cv); cv.draw(); cv.get_tk_widget().pack(fill="both", expand=True)
            state["fig"], state["heat"], state["scope"] = fig, ht, key

        def save_png():
            stem_out = (npy_path.parent.name if npy_path.name in ("diem_chan.npy", "heat.npy", "frame_idx.npy") else npy_path.stem) if npy_path else "demo"
            p = filedialog.asksaveasfilename(parent=win, title="Lưu ảnh PNG", defaultextension=".png", initialfile=f"{stem_out}_{state['scope']}.png", filetypes=[("PNG image", "*.png")])
            if p:
                fe = _tao_hinh_heatmap_mpl(state["heat"], f"{name_lbl} [{HEATMAP_SCOPES[state['scope']]['label']}]", state["scope"])
                fe.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.14); fe.clear()
                messagebox.showinfo("Đã lưu", f"Đã lưu:\n{p}", parent=win)

        def open_rec_dir():
            if npy_path is not None and npy_path.parent.exists():
                try:
                    os.startfile(str(npy_path.parent))
                except Exception as e:
                    messagebox.showinfo("Thư mục lưu", f"{npy_path.parent.resolve()}\n({e})", parent=win)

        win.protocol("WM_DELETE_WINDOW", cleanup)
        cb.bind("<<ComboboxSelected>>", render)
        ttk.Button(bot, text="Lưu ảnh PNG...", command=save_png).pack(side="left")
        if npy_path is not None:
            ttk.Button(bot, text="Mở thư mục chứa file", command=open_rec_dir).pack(side="left", padx=(6, 0))
        ttk.Button(bot, text="Đóng", command=cleanup).pack(side="right")
        render()
        return win

    def _build_calibration(self):
        self._release_cap(); self._clear_container()
        self.cap = cv2.VideoCapture(self.run_cfg["video_path"])
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", f"Không mở được video: {self.run_cfg['video_path']}")
            self._build_launcher(); return
        self.cal_fps, self.cal_total, _, _ = _doc_thong_tin_video(self.cap, so_giay=self.run_cfg["so_giay"], start_frame=0)
        init_idx = min(int(round(self.run_cfg["start_sec"] * self.cal_fps)), max(0, self.cal_total - 1)) if self.cal_total > 0 else int(round(self.run_cfg["start_sec"] * self.cal_fps))
        self.cal_points, self.cal_scale, self.cal_frame, self.cal_frame_idx, self.cal_hop_le = [], 1.0, None, init_idx, False

        f = self.container
        btns = ttk.Frame(f); btns.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(btns, text="← Quay lại", command=self._build_launcher).pack(side="left")
        ttk.Button(btns, text="Xóa điểm cuối (Bksp)", command=self._cal_undo_point).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="Bấm lại (R)", command=self._cal_reset_points).pack(side="left", padx=6)
        ttk.Label(btns, text="←/→ (±1s)  Shift+←/→ (±5s)  Chuột phải=Hoàn tác", font=UI_THEME["font_small"], foreground=UI_THEME["muted_fg"]).pack(side="left", padx=6)
        self.btn_cal_ok = ttk.Button(btns, text="Xác nhận & Bắt đầu ▶", command=self._on_cal_confirm, state="disabled")
        self.btn_cal_ok.pack(side="right")

        nav = ttk.Frame(f); nav.pack(side="bottom", fill="x", pady=(8, 4))
        for txt, w_b, dt in [("<< -5s", 7, -5.0), ("< -1s", 6, -1.0), ("+1s >", 6, 1.0), ("+5s >>", 7, 5.0)]:
            ttk.Button(nav, text=txt, width=w_b, command=lambda d=dt: self._cal_seek_delta(d)).pack(side="left", padx=(0, 3 if dt < 5.0 else 8))
        self.var_cal_pos = tk.DoubleVar(value=float(init_idx))
        if self.cal_total > 1:
            self.cal_slider = ttk.Scale(nav, from_=0, to=self.cal_total - 1, orient="horizontal", variable=self.var_cal_pos, command=self._on_cal_slider_move)
            self.cal_slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self.cal_slider.bind("<ButtonRelease-1>", lambda _e: self._cal_load_frame(int(self.var_cal_pos.get())))

        ttk.Label(f, text="Chọn 4 góc nửa sân gần camera:   1. Cột lưới trái  →  2. Cột lưới phải  →  3. Đáy phải  →  4. Đáy trái", font=UI_THEME["font_section"]).pack(side="top", anchor="w")
        self.lbl_cal_status = ttk.Label(f, text="", font=UI_THEME["font_mono"])
        self.lbl_cal_status.pack(side="top", anchor="w", pady=(2, 6))
        cw = ttk.Frame(f); cw.pack(side="top", fill="both", expand=True)
        self.cal_canvas = tk.Canvas(cw, cursor="crosshair", bd=0, highlightthickness=1, highlightbackground="#94a3b8")
        self.cal_canvas.pack(anchor="center")
        self.cal_canvas.bind("<Button-1>", self._on_cal_click)
        self.cal_canvas.bind("<Button-3>", lambda _e: self._cal_undo_point())

        for seq, fn in [
            ("<r>", self._cal_reset_points), ("<R>", self._cal_reset_points), ("<BackSpace>", self._cal_undo_point),
            ("<Return>", lambda: self._on_cal_confirm() if self.cal_hop_le else None),
            ("<Left>", lambda: self._cal_seek_delta(-1.0)), ("<Right>", lambda: self._cal_seek_delta(1.0)),
            ("<Shift-Left>", lambda: self._cal_seek_delta(-5.0)), ("<Shift-Right>", lambda: self._cal_seek_delta(5.0)),
        ]:
            self.root.bind(seq, lambda _e, cb=fn: cb())
        self._cal_load_frame(init_idx)
        self._center_or_fit()

    def _on_cal_slider_move(self, val):
        idx = int(float(val))
        tot_s = _dinh_dang_thoi_gian(self.cal_total / max(self.cal_fps, 1e-6)) if self.cal_total else "?"
        self.lbl_cal_status.configure(text=f"Kéo tới Frame {idx:,} ({_dinh_dang_thoi_gian(idx / max(self.cal_fps, 1e-6))} / {tot_s}) — thả chuột để xem...")

    def _cal_seek_delta(self, delta_sec):
        self._cal_load_frame(self.cal_frame_idx + int(round(delta_sec * self.cal_fps)))

    def _cal_load_frame(self, idx):
        if self.cap is None:
            return
        idx = min(max(0, int(idx)), max(0, self.cal_total - 1)) if self.cal_total > 0 else max(0, int(idx))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        frame = doc_frame(self.cap)
        if frame is None:
            self.var_cal_pos.set(float(self.cal_frame_idx)); return
        self.cal_frame, self.cal_frame_idx = frame, idx
        self.cal_points.clear(); self.var_cal_pos.set(float(idx))
        self._cal_render()

    def _cal_undo_point(self):
        if self.cal_points:
            self.cal_points.pop(); self._cal_render()

    def _cal_reset_points(self):
        if self.cal_frame is not None:
            self.cal_points.clear(); self._cal_render()

    def _on_cal_click(self, ev):
        if self.cal_frame is None or len(self.cal_points) >= 4:
            return
        h, w = self.cal_frame.shape[:2]
        self.cal_points.append((max(0, min(w - 1, int(round(ev.x / max(self.cal_scale, 1e-6))))), max(0, min(h - 1, int(round(ev.y / max(self.cal_scale, 1e-6)))))))
        self._cal_render()

    def _cal_render(self):
        if self.cal_frame is None:
            return
        anh = self.cal_frame.copy()
        for i, p in enumerate(self.cal_points):
            cv2.circle(anh, p, 6, (0, 0, 255), -1); cv2.circle(anh, p, 8, (255, 255, 255), 1)
            cv2.putText(anh, str(i + 1), (p[0] + 10, p[1] + 5), CHU, 0.85, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(anh, str(i + 1), (p[0] + 10, p[1] + 5), CHU, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        self.cal_hop_le = False
        tot_s = _dinh_dang_thoi_gian(self.cal_total / max(self.cal_fps, 1e-6)) if self.cal_total else "?"
        msg = f"Frame {self.cal_frame_idx:,} ({_dinh_dang_thoi_gian(self.cal_frame_idx / self.cal_fps)} / {tot_s})  |  Điểm: {len(self.cal_points)}/4"
        if len(self.cal_points) == 4:
            goc_thu = np.float32(self.cal_points)
            if _goc_hop_le(goc_thu, anh.shape[:2]):
                H_inv = _inv_h(_chuan_h(cv2.findHomography(goc_thu, GOC_SAN)[0]))
                if H_inv is not None:
                    self.cal_hop_le = True
                    _ve_khung_san_len_anh(anh, H_inv, mau=(0, 255, 0), day=2)
                    msg += "  |  ✓ Hợp lệ — bấm Xác nhận hoặc Enter để bắt đầu"
            else:
                msg += "  |  ⚠ 4 điểm chưa đúng thứ tự/hình dạng — bấm R chọn lại"
        self.btn_cal_ok.configure(state="normal" if self.cal_hop_le else "disabled")
        self.lbl_cal_status.configure(text=msg)
        photo, self.cal_scale = _bgr_sang_photo(anh, self.cal_max_w, self.cal_max_h)
        self._photo_refs["calib"] = photo
        self.cal_canvas.configure(width=photo.width(), height=photo.height())
        self.cal_canvas.delete("all"); self.cal_canvas.create_image(0, 0, anchor="nw", image=photo)

    def _on_cal_confirm(self):
        if not self.cal_hop_le or self.cal_frame is None:
            return
        goc, anh_mau, cidx = np.float32(self.cal_points), self.cal_frame.copy(), self.cal_frame_idx
        self._release_cap()
        self._build_train_view(goc, cidx) if self.run_cfg.get("mode") == "cut_train" else self._build_live_view(goc, anh_mau, cidx)

    def _build_train_view(self, goc, calib_idx):
        self._clear_container()
        self.active_run_id += 1
        run_id, cancel_ev = self.active_run_id, threading.Event()
        self.active_stop_event, self.active_pause_event, self.run_active = cancel_ev, None, True
        cfg = dict(self.run_cfg)

        f = self.container
        ttk.Label(f, text="Cắt dữ liệu (Teacher: FasterRCNN) & Train CNN2Lop", font=UI_THEME["font_title"]).pack(anchor="w")
        ttk.Label(f, text=f"Video: {Path(cfg['video_path']).name}  |  Thiết bị: {cfg['device'].upper()}", font=UI_THEME["font_mono"]).pack(anchor="w", pady=(2, 8))
        self.var_train_log = tk.StringVar(value="Đang chuẩn bị...")
        ttk.Label(f, textvariable=self.var_train_log, font=UI_THEME["font_mono"], justify="left", wraplength=740).pack(anchor="w", fill="x", pady=6)
        self.train_prog = ttk.Progressbar(f, mode="indeterminate"); self.train_prog.pack(fill="x", pady=6); self.train_prog.start(15)
        btns = ttk.Frame(f); btns.pack(fill="x", pady=(10, 0))
        ttk.Button(btns, text="Hủy & Về menu chính", command=lambda: (self._stop_worker(), self._build_launcher())).pack(side="right")
        self._center_or_fit()

        def ui_safe(fn):
            if run_id == self.active_run_id:
                try:
                    self.root.after(0, lambda: fn() if (run_id == self.active_run_id and self.container.winfo_exists()) else None)
                except Exception:
                    pass

        def worker():
            try:
                cut_res = cat_du_lieu_train(
                    cfg["video_path"], so_frame_lay=SO_FRAME_LAY, device=cfg["device"],
                    prefix=_rut_gon_ten_file(Path(cfg["video_path"]).stem, 16),
                    clear_existing=bool(cfg.get("clear_existing", False)), goc=goc, calib_frame=calib_idx,
                    cancel_event=cancel_ev,
                    progress_cb=lambda d, t, p, n: ui_safe(lambda s=f"Đang cắt dữ liệu: {d}/{t} frame mẫu | VĐV={p} | nền={n}": self.var_train_log.set(s)),
                )
                ui_safe(lambda s=f"Cắt xong (VĐV={cut_res['pos']}, nền={cut_res['neg']}). Đang train CNN2Lop ({SO_EPOCH} epoch)...": self.var_train_log.set(s))
                tr_res = train_cnn(
                    device=cfg["device"], cancel_event=cancel_ev,
                    progress_cb=lambda ep, te, tl, vl, ba: ui_safe(lambda s=f"Epoch {ep}/{te} | train_loss={tl:.4f} | val_loss={vl:.4f} | bal_acc={ba:.3f}": self.var_train_log.set(s)),
                )
                ui_safe(lambda res=tr_res: (
                    setattr(self, "run_active", False),
                    self.train_prog.stop() if self.train_prog.winfo_exists() else None,
                    self.var_train_log.set(f"HOÀN THÀNH!\nModel: {res['file_model']}\nBest ep={res['best_epoch']} | bal_acc={res['best_balanced_acc']:.3f} | val_loss={res['best_val_loss']:.4f}\nCM={res['confusion_matrix']}"),
                    messagebox.showinfo("Hoàn tất train", f"Đã lưu '{res['file_model']}' (ep={res['best_epoch']}, bal_acc={res['best_balanced_acc']:.3f})."),
                ))
            except Exception as e:
                err_msg = str(e)
                ui_safe(lambda m=err_msg: (
                    setattr(self, "run_active", False),
                    self.train_prog.stop() if self.train_prog.winfo_exists() else None,
                    messagebox.showerror("Train CNN2Lop", m),
                    self._build_launcher(),
                ))

        self.worker = threading.Thread(target=worker, daemon=True)
        self.worker.start()

    def _build_live_view(self, goc, anh_mau, calib_idx):
        self._clear_container()
        self.active_run_id += 1
        run_id = self.active_run_id
        stop_ev, pause_ev, ui_q = threading.Event(), threading.Event(), queue.Queue(maxsize=2)
        self.active_stop_event, self.active_pause_event = stop_ev, pause_ev
        self.run_active, self.last_paths = True, None
        cfg = dict(self.run_cfg)
        start_frame = calib_idx if cfg["start_from_calib"] else int(round(cfg["start_sec"] * self.cal_fps))
        scope = cfg["scope"]
        self.latest_scope, self.latest_heat = scope, tao_ma_tran(scope=scope)
        self.last_meta = {"video_name": Path(cfg["video_path"]).name, "start_frame": start_frame}

        f = self.container
        # Pack thanh dưới TRƯỚC để thanh tiến độ & nút bấm không bao giờ bị cắt ở màn hình scale 125% DPI
        # (Màn 1920x1080 bật Display Scaling 125% trên Windows -> Tkinter chỉ có 1536x864 px logic)
        bottom = ttk.Frame(f); bottom.pack(side="bottom", fill="x", pady=(8, 0))
        self.var_progress = tk.DoubleVar(value=0.0)
        ttk.Progressbar(bottom, variable=self.var_progress, maximum=100.0).pack(fill="x", pady=(0, 4))
        self.var_status_1, self.var_status_2 = tk.StringVar(value="Đang khởi tạo mô hình..."), tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.var_status_1, font=UI_THEME["font_mono"]).pack(anchor="w")
        ttk.Label(bottom, textvariable=self.var_status_2, font=UI_THEME["font_mono"], foreground=UI_THEME["muted_fg"]).pack(anchor="w", pady=(0, 6))
        ctrls = ttk.Frame(bottom); ctrls.pack(fill="x")
        self.btn_pause = ttk.Button(ctrls, text="Tạm dừng", command=self._toggle_pause, width=12); self.btn_pause.pack(side="left")
        ttk.Button(ctrls, text="Lưu Snapshot...", command=self._save_snapshot).pack(side="left", padx=6)
        self.btn_stop = ttk.Button(ctrls, text="Dừng & Xuất kết quả", command=self._stop_run); self.btn_stop.pack(side="left")
        ttk.Button(ctrls, text="Mở thư mục lưu", command=self._open_output_dir).pack(side="left", padx=6)
        ttk.Button(ctrls, text="Về menu chính", command=self._back_to_launcher).pack(side="right")

        top = ttk.Frame(f); top.pack(side="top", fill="both", expand=True, pady=(0, 6))
        # Pack Live Heatmap panel TRƯỚC để video không bao giờ chèn mất cột heatmap
        lf_hm = ttk.LabelFrame(top, text=f"Live Heatmap — {HEATMAP_SCOPES[scope]['label']} (mỗi {cfg['update_every']} frame)", padding=4)
        lf_hm.pack(side="right", fill="y", padx=(8, 0))
        self.live_hm_label = ttk.Label(lf_hm, anchor="center"); self.live_hm_label.pack(expand=True)
        lf_vid = ttk.LabelFrame(top, text="Video nhận diện VĐV", padding=4)
        lf_vid.pack(side="left", fill="both", expand=True)
        self.live_vid_label = ttk.Label(lf_vid, anchor="center"); self.live_vid_label.pack(fill="both", expand=True)
        self._update_live_heatmap(self.latest_heat, 0, 0)
        # Đặt kích thước cửa sổ vừa khít video + heatmap ở 125% DPI (1920x1080 -> 1536x864 px logic)
        fit_w = min(self.win_max_w, self.vid_max_w + self.hm_w + 56)
        fit_h = min(self.win_max_h, max(self.vid_max_h, self.hm_h) + 190)
        self.root.minsize(min(fit_w, 960), min(fit_h, 540))
        self.root.geometry(f"{fit_w}x{fit_h}+{max(0, (self.root.winfo_screenwidth() - fit_w) // 2)}+{max(0, (self.root.winfo_screenheight() - fit_h) // 2 - 12)}")

        def push_ui(payload):
            try:
                ui_q.put_nowait(payload)
            except queue.Full:
                try:
                    ui_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    ui_q.put_nowait(payload)
                except queue.Full:
                    pass

        def worker():
            try:
                res = chay_pipeline(
                    cfg["video_path"], goc, anh_mau, calib_idx, cfg["so_giay"], start_frame,
                    cfg["che_do"], cfg["device"], cfg["stride_cpu"], scope, cfg["update_every"],
                    cfg["output_dir"], cfg.get("max_players", SO_VDV_TOI_DA), cfg.get("ncc_min", NCC_REF_GIU),
                    cfg.get("confirm_frames", SO_FRAME_XAC_NHAN), stop_ev, pause_ev,
                    on_frame=lambda msg: push_ui({"run_id": run_id, **msg}),
                )
                push_ui({"run_id": run_id, "type": "done", **res})
            except Exception as e:
                push_ui({"run_id": run_id, "type": "error", "msg": str(e)})

        self.worker = threading.Thread(target=worker, daemon=True)
        self.worker.start()
        self.poll_id = self.root.after(20, lambda: self._poll_queue(run_id, ui_q))

    def _toggle_pause(self):
        if self.active_pause_event is not None:
            paused = self.active_pause_event.is_set()
            self.active_pause_event.clear() if paused else self.active_pause_event.set()
            self.btn_pause.configure(text="Tạm dừng" if paused else "Tiếp tục")

    def _stop_run(self):
        if self.active_stop_event is not None:
            self.active_stop_event.set()
        if self.active_pause_event is not None:
            self.active_pause_event.clear()
        self.btn_stop.configure(state="disabled")

    def _open_output_dir(self):
        d = Path(self.last_paths["dir"]) if self.last_paths else Path(self.run_cfg.get("output_dir", OUTPUT_DIR))
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(d))
        except Exception as e:
            messagebox.showinfo("Thư mục lưu", f"{d.resolve()}\n({e})")

    def _back_to_launcher(self):
        if self._stop_worker("Dừng tiến trình, lưu kết quả hiện tại rồi quay về menu?"):
            self._build_launcher()

    def _save_snapshot(self):
        scope = self.latest_scope
        p = filedialog.asksaveasfilename(
            title="Lưu ảnh heatmap hiện tại (Matplotlib)", defaultextension=".png",
            initialdir=str(self.run_cfg.get("output_dir", OUTPUT_DIR)),
            initialfile=f"{_rut_gon_ten_file(Path(self.last_meta.get('video_name', 'match')).stem)}_snapshot_{scope}.png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")],
        )
        if p:
            fig = _tao_hinh_heatmap_mpl(self.latest_heat, f"Heatmap Snapshot — {self.last_meta.get('video_name', '')} [{HEATMAP_SCOPES[scope]['label']}]", scope)
            fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.14); fig.clear()
            messagebox.showinfo("Đã lưu", f"Đã lưu ảnh heatmap vào:\n{p}")

    def _update_live_heatmap(self, heat, so_hop_le, so_mau_hm):
        photo_hm, _ = _bgr_sang_photo(_render_heatmap_opencv(heat, self.hm_w, self.hm_h, f"Live Heatmap | {so_hop_le:,} valid frames", so_mau_hm, so_hop_le, self.latest_scope), self.hm_w, self.hm_h)
        self._photo_refs["hm"] = photo_hm
        self.live_hm_label.configure(image=photo_hm)

    def _poll_queue(self, run_id, ui_q):
        if run_id != self.active_run_id:
            return
        keep_polling = True
        try:
            while True:
                msg = ui_q.get_nowait()
                if msg.get("run_id") != run_id:
                    continue
                kind = msg["type"]
                if kind == "frame":
                    photo, _ = _bgr_sang_photo(msg["vis"], self.vid_max_w, self.vid_max_h)
                    self._photo_refs["vid"] = photo
                    self.live_vid_label.configure(image=photo)
                    if msg["hm_dirty"] and msg["heat"] is not None:
                        self.latest_heat = msg["heat"]
                        self._update_live_heatmap(msg["heat"], msg["so_hop_le"], msg["so_mau_hm"])
                    pct = 100.0 * msg["frame_video"] / max(msg["muc_tieu"], 1)
                    self.var_progress.set(min(100.0, pct))
                    fb = " [OFFLINE]" if msg.get("fallback_note") else ""
                    self.var_status_1.set(f"{msg['det']} [{msg['device']}, s={msg['stride']}]{fb}  |  {msg['tt_san']}  |  {msg['frame_video']:,}/{msg['muc_tieu']:,} ({pct:.1f}%)")
                    self.var_status_2.set(f"OK:{msg['so_hop_le']:,}  BQ:{msg['so_bo_qua']:,}  |  In grid:{msg['so_mau_hm']:,}  Out:{msg['so_ngoai_luoi']:,}  |  HM#{msg['hm_updates']}  |  {msg['proc_fps']:.1f} FPS  |  ETA {_dinh_dang_thoi_gian(msg['eta'])}")
                elif kind == "done":
                    keep_polling, self.run_active = False, False
                    self.latest_heat, self.last_paths, self.last_meta = msg["heat"], msg["paths"], msg["meta"]
                    m, p = msg["meta"], msg["paths"]
                    self._update_live_heatmap(msg["heat"], m["valid_court_frames"], m["heatmap_samples"])
                    self.btn_pause.configure(state="disabled"); self.btn_stop.configure(state="disabled")
                    self.var_progress.set(100.0)
                    self.var_status_1.set(f"HOÀN THÀNH trong {m['elapsed_sec']:.1f}s ({m['proc_fps']:.1f} FPS) | Frame {m['start_frame']:,}–{m['end_frame']:,} ({m['valid_court_sec']:.1f}s sân hợp lệ)")
                    self.var_status_2.set(f"OK:{m['valid_court_frames']:,}  BQ:{m['skipped_frames']:,}  |  In grid:{m['heatmap_samples']:,}/{m['detected_samples']:,}  |  Đã lưu: {p['dir']}")
                    viewer_win = self._open_saved_viewer(npy_path=p["diem"])
                    messagebox.showinfo(
                        "Hoàn thành — Đã lưu kết quả",
                        f"Đã lưu 5 file trong thư mục riêng:\n{p['dir'].resolve()}\n\n"
                        "- diem_chan.npy (tọa độ chân theo mét)\n"
                        "- frame_idx.npy (chỉ số frame gốc)\n"
                        "- heat.npy (ma trận lượt đứng)\n"
                        "- heatmap.png (ảnh Matplotlib 150 DPI)\n"
                        "- meta.json (thông số chạy & benchmark)",
                        parent=viewer_win or self.root,
                    )
                elif kind == "error":
                    keep_polling, self.run_active = False, False
                    messagebox.showerror("Lỗi xử lý", msg["msg"]); self._build_launcher()
        except queue.Empty:
            pass
        if keep_polling and run_id == self.active_run_id and self.container.winfo_exists():
            self.poll_id = self.root.after(20, lambda: self._poll_queue(run_id, ui_q))

def main():
    p = argparse.ArgumentParser(description="Badminton Motion + Heatmap (OpenCV Live + Matplotlib Export)")
    p.add_argument("--mode", choices=["run", "heatmap", "demo", "cut", "train", "cut_train"], default=None)
    p.add_argument("--video", default=VIDEO_PATH)
    p.add_argument("--input", default=None, help="File .npy đầu vào cho --mode heatmap")
    p.add_argument("--seconds", type=int, default=SO_GIAY)
    p.add_argument("--start-sec", default="0", help="Giây hoặc mm:ss / h:mm:ss")
    p.add_argument("--start-from-calib", action="store_true")
    p.add_argument("--detector", choices=["auto", "rcnn", "cnn"], default="auto")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--stride-cpu", type=int, default=STRIDE_CPU)
    p.add_argument("--heatmap-scope", choices=list(HEATMAP_SCOPES.keys()), default=DEFAULT_HEATMAP_SCOPE)
    p.add_argument("--update-every", type=int, default=HEATMAP_UPDATE_EVERY)
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--players", type=int, default=SO_VDV_TOI_DA)
    p.add_argument("--ncc-min", type=float, default=NCC_REF_GIU)
    p.add_argument("--confirm-frames", type=int, default=SO_FRAME_XAC_NHAN)
    p.add_argument("--corners", default=None, help="8 số tọa độ sau resize (MAX_CANH_KHUNG=1080): x1,y1,x2,y2,x3,y3,x4,y4")
    p.add_argument("--calib-frame", type=int, default=None)
    p.add_argument("--samples", type=int, default=SO_FRAME_LAY)
    p.add_argument("--prefix", default="")
    p.add_argument("--clear-existing", action="store_true")
    p.add_argument("--neg-per-pos", type=int, default=1)
    p.add_argument("--epochs", type=int, default=SO_EPOCH)
    p.add_argument("--val-prefixes", default=None, help="Tiền tố file validation, cách nhau bằng dấu phẩy")
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    try:
        args.start_sec = _parse_thoi_gian(args.start_sec)
        for nm, val in (("--seconds", args.seconds), ("--samples", args.samples), ("--epochs", args.epochs), ("--confirm-frames", args.confirm_frames), ("--players", args.players), ("--update-every", args.update_every), ("--stride-cpu", args.stride_cpu)):
            if int(val) < 1:
                raise ValueError(f"{nm} phải >= 1 (nhận {val}).")
    except ValueError as e:
        raise SystemExit(f"[LỖI] {e}")

    if args.no_show:
        try:
            corners = _parse_corners_arg(args.corners)
            val_prefs = [x.strip() for x in args.val_prefixes.split(",") if x.strip()] if args.val_prefixes else None
            def _require_video():
                if not args.video or not Path(args.video).is_file():
                    raise ValueError(f"Chế độ --no-show cần --video hợp lệ (không mở hộp thoại GUI). Hiện nhận: '{args.video}'")
                return str(args.video)
            if args.mode in (None, "run"):
                _chay_headless(_require_video(), args.seconds, args.detector, args.players, args.ncc_min, args.confirm_frames, args.start_sec, args.start_from_calib, args.device, args.stride_cpu, args.heatmap_scope, args.output_dir, corners, args.calib_frame)
            elif args.mode in ("cut", "cut_train"):
                if corners is None or args.calib_frame is None:
                    raise ValueError(f"Chế độ --no-show --mode {args.mode} cần cả --corners và --calib-frame.")
                cat_du_lieu_train(_require_video(), so_frame_lay=args.samples, device=args.device, prefix=args.prefix, clear_existing=args.clear_existing, goc=corners, calib_frame=args.calib_frame, neg_per_pos=args.neg_per_pos)
                if args.mode == "cut_train":
                    train_cnn(so_epoch=args.epochs, device=args.device, val_prefixes=val_prefs)
            elif args.mode == "train":
                train_cnn(so_epoch=args.epochs, device=args.device, val_prefixes=val_prefs)
            elif args.mode == "heatmap":
                inp = Path(args.input) if args.input else (Path(args.output_dir) / FILE_DIEM_CHAN.name if (Path(args.output_dir) / FILE_DIEM_CHAN.name).exists() else FILE_DIEM_CHAN)
                if not inp.exists():
                    raise ValueError(f"Không tìm thấy '{inp}'. Truyền --input <file.npy>.")
                out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
                tao_heatmap(np.load(inp), out_dir / f"{inp.stem}_{args.heatmap_scope}_heat.npy", out_dir / f"{inp.stem}_{args.heatmap_scope}_heatmap.png", hien_thi=False, scope=args.heatmap_scope)
            elif args.mode == "demo":
                chay_thu_du_lieu_gia(hien_thi=False, scope=args.heatmap_scope, output_dir=args.output_dir)
        except (ValueError, RuntimeError) as e:
            raise SystemExit(f"[LỖI] {e}")
        return

    root = tk.Tk()
    BadmintonHeatmapApp(root, initial_args=args)
    root.mainloop()

if __name__ == "__main__":
    main()