<p align="center">
  <img src="assets/skibidi_logo.png" width="96" alt="Skibidi Team Logo" />
</p>

<h1 align="center">Badminton Motion + Heatmap — Skibidi Team</h1>

Bài tập nhóm môn **Nhập môn Trí tuệ Nhân tạo (Introduction to AI)** — Theo dõi tọa độ bàn chân vận động viên cầu lông đánh đơn (nửa sân gần camera) từ góc quay truyền hình nghiêng, chiếu **Homography** về tọa độ thực chuẩn **BWF (mét)**, thống kê **10 phút (600 s)** timeline video và vẽ **heatmap vùng hoạt động** trực tiếp.

> Không sử dụng thư viện nhận diện tư thế/khung xương có sẵn (như MediaPipe).

---

## 1. Cấu trúc thư mục

```text
SkibidiTeam_Badminton_Heatmap/
├── badminton_heatmap_final.py        # Chương trình chính (GUI Tkinter + CLI + tự cài thư viện)
├── run_gui.bat                       # Double-click mở nhanh trên Windows
├── assets/
│   └── skibidi_logo.png              # Logo & icon cửa sổ của Skibidi Team
├── weights/
│   ├── fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth  # Pretrained COCO (74.2 MB, chạy offline)
│   └── cnn_vdv.pt                  # CNN2Lop nhóm tự train (0.89 MB, dự phòng)
├── sample_outputs/
│   └── Lee_CW_v_Lin_Dan_10min_cpu_s2/          # Mẫu kết quả chạy thực 10 phút (5 file)
├── docs/
│   └── qua_trinh_train.png                 # Biểu đồ quá trình train CNN2Lop
├── requirements.txt
├── .gitignore
└── README.md
```

*(Thư mục `du_lieu/` và video gốc `.mp4` được loại bỏ để repo nhẹ; người dùng chỉ cần tải thư mục này và chọn video bất kỳ trên máy để chạy.)*

---

## 2. Cài đặt

Yêu cầu **Python 3.10+** (đã kiểm thử trên Python 3.12, Windows 10/11).

### Cách 1 (dễ nhất)
Chỉ cần chạy dòng dưới đây vào Terminal trên máy(hoặc double-click **`run_gui.bat`** trên Windows):
```powershell
python badminton_heatmap_final.py
```
Nếu máy thiếu thư viện (`opencv-python`, `numpy`, `matplotlib`, `Pillow`, `torch`, `torchvision`), chương trình sẽ **liệt kê rõ gói thiếu**, **hỏi xác nhận `[y/N]`** trên terminal, và tự cài bằng đúng `python -m pip` (tự gợi ý **PyTorch bản CPU nhẹ ~200 MB** nếu máy không có GPU NVIDIA).

### Cách 2 (cài thủ công)
```powershell
python -m pip install -r requirements.txt
```
*(Nếu gặp lỗi `pip is not recognized`, luôn dùng **`python -m pip`** hoặc **`py -3 -m pip`** thay cho `pip` để cài đúng vào bản Python đang chạy. Nếu máy có GPU NVIDIA hỗ trợ CUDA, cài bản PyTorch CUDA tại https://pytorch.org/get-started/locally/ — không có GPU rời chương trình vẫn chạy mượt trên CPU.)*

---

## 3. Cách chạy

### A. Giao diện đồ họa (GUI) (khuyến nghị)
```powershell
python badminton_heatmap_final.py
```
Luồng sử dụng:
1. Chọn video `.mp4` → bấm **Kiểm tra FPS / Độ dài** (tự cảnh báo nếu FPS ≠ 30 hoặc clip ngắn hơn mục tiêu 600 s).
2. Chọn chế độ:
   - **Chạy nhận diện + Live Heatmap**: chọn 4 góc nửa sân gần camera (*1. Cột lưới trái → 2. Cột lưới phải → 3. Đáy phải → 4. Đáy trái*) → xem video tracking song song **OpenCV Live Heatmap** (cập nhật mỗi 15 valid frames) → kết thúc tự mở ảnh Matplotlib hoàn chỉnh.
   - **Mở heatmap `.npy` (chỉ `diem_chan.npy` / `heat.npy`)**: mở lại kết quả đã lưu và đổi qua lại phạm vi *Chỉ trong sân đơn (67×52 ô)* ↔ *Cả sân + vùng ngoài vạch (72×67 ô)* không cần chạy lại video.
   - **Chạy thử dữ liệu giả (ngẫu nhiên)**: mô phỏng lượt cầu Markov tạo heatmap dáng cánh bướm mới mỗi lần chạy.
   - **Cắt ảnh & Train lại CNN2Lop**: dùng FasterRCNN làm *teacher* tự gán nhãn ảnh cắt và train lại vào duy nhất `weights/cnn_vdv.pt`.
3. Bấm **`? Giải thích tùy chọn`** trong giao diện để xem giải thích ngắn về `rcnn`, `cnn`, `CUDA/CPU`, `Stride CPU`, và lưới `67×52 / 72×67 ô`.

### B. Chạy dòng lệnh (no GUI)
```powershell
# Lưu ý: --corners là tọa độ SAU KHI resize cạnh dài về MAX_CANH_KHUNG=1080
python badminton_heatmap_final.py --no-show `
  --video "duong_dan\match.mp4" `
  --seconds 600 --start-from-calib --calib-frame 600 `
  --corners "282.96,324.47,785.64,324.94,947.10,550.14,115.65,551.56" `
  --detector rcnn --device cpu --stride-cpu 2 --heatmap-scope singles
```

---

## 4. Cấu trúc 5 file xuất ra mỗi lần chạy

Mỗi lần chạy tạo một thư mục riêng `outputs/<record_id>/`:

| File | Nội dung |
|---|---|
| `diem_chan.npy` | Mảng `(N, 2)` `float64` tọa độ bàn chân `(x, y)` theo mét (gốc `(0,0)` tại biên đơn trái gặp lưới; `NaN` khi sân hợp lệ nhưng mất dấu VĐV). |
| `frame_idx.npy` | Mảng `(N,)` `int32` lưu số thứ tự frame gốc tương ứng từng dòng trong `diem_chan.npy`. |
| `heat.npy` | Ma trận `int32` đếm thô (`67×52` sân đơn hoặc `72×67` cả sân + vùng ngoài vạch, mỗi ô `0.1 × 0.1 m`). |
| `heatmap.png` | Ảnh Matplotlib 150 DPI đã làm mượt Gaussian + nội suy bicubic. |
| `meta.json` | Thông số tái lập: FPS, phạm vi frame, số valid frames, detector, thiết bị, stride, tốc độ xử lý. |

---

## 5. Điểm nổi bật về hiệu năng (đo thực tế trên RTX 3050 Laptop & CPU i7-13620H)

- **Chạy đầy đủ 10 phút (`600 s`, `18,000` frame) trên CPU `stride=2`** (`sample_outputs/`):
  - Hoàn thành trong **`401.5 s` (`44.83 FPS` — nhanh hơn `1.49×` thời gian thực)**.
  - **`5,391 / 18,000`** frame sân hợp lệ (`179.7 s` bóng sống), nhận diện **`5,389 / 5,391` (`99.96%`)**.
- **Trên 4 trận đấu ngoài** (`japan_open_2024`, `rally_demo`, `rally_demo1`, `tracknet_test`): `CPU stride=2` đạt **`27.69–29.78 FPS` (`95.7%–102.8%` tốc độ RTX 3050 CUDA)**, recall **`100.0%`**, sai số vị trí trung vị **`1.6–3.5 cm`** (p95 **`10–16 cm`**).
- **Offline 100%:** Cả hai bộ trọng số đã nằm trong `weights/` — chương trình ưu tiên đọc file cục bộ, không cần Internet khi chấm bài.

<p align="center">
  <img src="sample_outputs/Lee_CW_v_Lin_Dan_10min_cpu_s2/heatmap.png" width="460" alt="Sample 10-minute heatmap" />
</p>

---

## 6. Lưu ý trung thực về `weights/cnn_vdv.pt` (`Motion+CNN2Lop`)

- `cnn_vdv.pt` là mô hình **dự phòng nhẹ 2 lớp** (4 khối Conv + 2 lớp Linear, tự huấn luyện trên giải London 2011 với FasterRCNN làm *teacher* gán nhãn).
- Dù biểu đồ [`docs/qua_trinh_train.png`](docs/qua_trinh_train.png) đạt `val_acc ≈ 1.000` trên ảnh cắt cùng giải đấu, khi gặp giải khác góc/nền (`tracknet_test.mp4`), recall thực tế giảm xuống `19.0%` do *domain shift* (so với `66.1–78.1%` trên 4 clip còn lại và `100.0%` của FasterRCNN). Vì vậy `rcnn` luôn là chế độ chính.
