# Hệ thống nhận diện và đếm phương tiện giao thông

Đồ án chuyên ngành xây dựng ứng dụng web nhận diện và đếm phương tiện đi qua đường IN/OUT theo hướng được thiết lập.

Hệ thống hỗ trợ ba loại phương tiện: **xe máy, ô tô và xe tải**.

## Chức năng

- Tải video từ máy tính, hỗ trợ MP4, AVI, MOV và MKV, tối đa 500 MB.
- Chuyển video về bản nhẹ, giữ tỷ lệ khung hình và không chủ động giảm FPS.
- Vẽ đường IN, OUT hoặc cả hai trên khung hình đầu tiên.
- Đảo hướng đếm của từng đường.
- Nhận diện và đếm phương tiện cắt đường theo hướng quy định.
- Hiển thị hình ảnh xử lý bằng luồng MJPEG.
- Tạm dừng và tiếp tục xử lý, giữ nguyên số đếm.
- Thống kê số lượng từng loại phương tiện theo IN/OUT.
- Xuất bảng số đếm và danh sách lượt qua đường dưới dạng CSV.

Hai đường hoạt động độc lập. Đường chưa được thiết lập không phát sinh số đếm. Hệ thống không ghi video kết quả.

## Công nghệ sử dụng

- Python
- Ultralytics YOLO26s
- OpenCV
- Flask
- NumPy và SciPy
- PyTorch
- FFmpeg thông qua imageio-ffmpeg
- HTML, CSS và JavaScript

Hệ thống sử dụng GPU NVIDIA khi PyTorch truy cập được CUDA; nếu không sẽ chạy bằng CPU.

## Cấu trúc dự án

```text
DoAnChuyenNganh/
├── app.py
├── counter.py
├── templates/
│   └── index.html
├── requirements.txt
├── .gitignore
└── README.md
```

Các thư mục sau được chương trình tự tạo khi chạy:

| Thư mục | Nội dung |
|---|---|
| uploads | Video đầu vào đã chuyển đổi |
| previews | Ảnh đầu tiên để thiết lập đường đếm |
| configs | Thông tin video và cấu hình đường đếm |
| results | Kết quả thống kê từng lượt xử lý |
| temp | Dữ liệu tạm khi tải video |

Video, môi trường Python và trọng số mô hình không được đưa vào repository.

## Cài đặt trên Windows

### 1. Tải mã nguồn

```powershell
git clone https://github.com/httlam1902/DoAnChuyenNganh.git
cd DoAnChuyenNganh
```

Nếu repository đang để Private, tài khoản GitHub cần được cấp quyền truy cập.

### 2. Tạo môi trường Python

```powershell
py -m venv .venv
```

### 3. Cài thư viện

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Các lệnh gọi trực tiếp Python trong `.venv`, không cần kích hoạt môi trường.

### 4. Kiểm tra GPU

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Nếu máy có GPU NVIDIA nhưng kết quả là `CUDA: False`, cần cài bản PyTorch hỗ trợ CUDA phù hợp với máy.

### 5. Khởi động ứng dụng

```powershell
.\.venv\Scripts\python.exe app.py
```

Mở trình duyệt tại:

```text
http://127.0.0.1:5000
```

Giữ terminal mở trong suốt quá trình sử dụng.

Mô hình `yolo26s.pt` sẽ được tải tự động khi cần nếu chưa có trong thư mục dự án. Lần chạy đầu cần kết nối Internet.

## Cách sử dụng

1. Chọn video và nhấn **Tải video lên**.
2. Đợi chương trình chuyển video về bản nhẹ và hiển thị ảnh đầu tiên.
3. Chọn IN hoặc OUT, bấm hai điểm trên ảnh để vẽ đường.
4. Nhấn **Đảo hướng** nếu cần thay đổi hướng đếm.
5. Nhấn **Lưu cấu hình**.
6. Nhấn **Bắt đầu đếm**.
7. Sử dụng **Tạm dừng / Tiếp tục** khi cần kiểm tra.
8. Sau khi hoàn thành, tải bảng số đếm hoặc danh sách lượt qua đường CSV.

Chương trình chỉ xử lý một lượt đếm tại một thời điểm. Khi hiện “Đã tạm dừng”, chương trình đã dừng đọc khung mới. Đóng ứng dụng sẽ kết thúc lượt xử lý; chức năng tiếp tục không khôi phục lượt đếm sau khi khởi động lại.

## Nguyên lý đếm

- YOLO nhận diện và phân loại phương tiện trong từng khung hình.
- Chương trình ghép vị trí phương tiện giữa các khung liên tiếp dựa trên loại xe, khoảng cách và độ chồng khung.
- Điểm đại diện là tâm cạnh dưới của khung nhận diện.
- Một lượt được tính khi điểm đại diện cắt đoạn đường đã vẽ, sang phía được chỉ định và đáp ứng điều kiện xác nhận chuyển động.
- Xe đi ngược hướng quy định không được tính cho đường đó.

Phần ghép vị trí là liên kết đối tượng ngắn hạn theo thời gian để xác định hướng và hạn chế đếm lặp; hệ thống không cung cấp chức năng nhận dạng danh tính hoặc hiển thị hành trình xe.

## Cấu hình nhận diện

Thông số mặc định trong `app.py`:

```python
MODEL_IMAGE_SIZE = 640
MODEL_CONFIDENCE = 0.20
```

Mô hình sử dụng:

```text
yolo26s.pt
```

Có thể tăng kích thước nhận diện để thử cải thiện phát hiện xe nhỏ, nhưng thời gian xử lý có thể tăng. Sau khi đổi thông số, cần khởi động lại ứng dụng và lưu lại cấu hình đường đếm.

## Kết quả đầu ra

Mỗi lượt xử lý được lưu trong:

```text
results/<ma_luot_xu_ly>/
```

Gồm:

- `counts.csv`: số lượng từng loại phương tiện theo IN/OUT.
- `events.csv`: khung hình, thời điểm, đường đếm và loại phương tiện của mỗi lượt được tính.
- `summary.json`: trạng thái và thống kê của lượt xử lý.

Trong các tệp dữ liệu:

| Nhãn | Phương tiện |
|---|---|
| car | Ô tô |
| motorcycle | Xe máy |
| truck | Xe tải |

## Giới hạn hiện tại

- Có thể đếm thiếu hoặc thừa khi phương tiện che khuất nhau, nhận diện bị mất hoặc ghép vị trí sai.
- Video bị rung, góc quay khó và phương tiện quá nhỏ có thể làm giảm độ chính xác.
- Chuyển video về độ phân giải thấp có thể làm mất chi tiết xe ở xa.
- Khi nhận diện bị gián đoạn, bộ đếm có thể bỏ qua lượt qua đường để hạn chế suy đoán sai.
- Tốc độ hiển thị phụ thuộc phần cứng, FPS video và thời gian xử lý; không bảo đảm đạt tốc độ video gốc.
- Mô hình đang dùng trọng số huấn luyện sẵn, chưa được huấn luyện bổ sung riêng cho dữ liệu của đề tài.
- Cần đối chiếu với số đếm thủ công để đánh giá độ chính xác.

## Tác giả

**Hà Thanh Trường Lam**

GitHub: https://github.com/httlam1902

Dự án phục vụ học tập và thực hiện đồ án chuyên ngành.
