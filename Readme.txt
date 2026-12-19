
HỆ THỐNG PHÁT HIỆN VÀ ĐẾM PHƯƠNG TIỆN GIAO THÔNG
TRONG KHU VỰC QUY ĐỊNH

Sinh viên: Hà Thanh Trường Lam
MSSV: 110123119
Lớp: DA23TTC

1. GIỚI THIỆU

Hệ thống sử dụng YOLO26, OpenCV và Flask để phát hiện,
phân loại và đếm phương tiện giao thông qua đường IN/OUT
trên giao diện website.

2. YÊU CẦU MÔI TRƯỜNG

- Đã cài đặt Python.
- Có kết nối Internet để tải thư viện và mô hình YOLO.
- Khuyến nghị sử dụng GPU NVIDIA hỗ trợ CUDA.

3. HƯỚNG DẪN CÀI ĐẶT VÀ KHỞI CHẠY

Bước 1: Tải mã nguồn từ GitHub và giải nén.

Bước 2: Mở Terminal hoặc PowerShell tại thư mục Src.

Bước 3: Tạo môi trường Python ảo.

    python -m venv .venv

Bước 4: Cài đặt các thư viện cần thiết.

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Bước 5: Khởi chạy chương trình.

    .\.venv\Scripts\python.exe app.py

Bước 6: Mở trình duyệt và truy cập địa chỉ:

    http://127.0.0.1:5000

4. HƯỚNG DẪN SỬ DỤNG

Bước 1: Chọn và tải video giao thông lên website.

Bước 2: Chờ hệ thống xử lý và hiển thị ảnh xem trước.

Bước 3: Vẽ đường đếm IN và OUT tại vị trí cần thống kê.

Bước 4: Điều chỉnh hướng đếm và lưu cấu hình.

Bước 5: Nhấn Bắt đầu để thực hiện nhận diện và đếm
phương tiện.

Bước 6: Theo dõi kết quả thống kê xe máy, ô tô và xe tải.
Có thể tạm dừng hoặc tiếp tục trong quá trình xử lý.

Bước 7: Xem kết quả và tải dữ liệu thống kê CSV
sau khi xử lý hoàn tất.

5. LƯU Ý

- Mô hình YOLO được tải tự động nếu chưa có.
- Nên sử dụng video có góc quay rõ ràng, ít che khuất.
- GPU NVIDIA giúp tăng tốc độ xử lý video khi đã
  cài đặt PyTorch hỗ trợ CUDA.
- Nhấn Ctrl + C tại Terminal để dừng chương trình.
