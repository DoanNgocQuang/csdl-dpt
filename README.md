# Web tìm kiếm ảnh cây — phiên bản khớp báo cáo phần 2–4

Ứng dụng Flask tìm kiếm ảnh cây bằng **vector gốc từ Colab** và công thức tương đồng đã dùng trong báo cáo. Ảnh mới tải lên được tách nền bằng BiRefNet và Mask2Former trước khi trích đặc trưng; ảnh và vector trong kho được giữ nguyên.

## Chạy trên Windows (PowerShell)

Yêu cầu Python 3.12/3.13, kết nối internet để cài thư viện lần đầu.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app run --host 127.0.0.1 --port 5000
```

Mở http://127.0.0.1:5000

**Không chạy** `flask import-images` trên CSDL này: nó sẽ trích lại vector và làm mất tính tái lập. File `instance/trees.db` đã có sẵn 610 bộ vector Colab chuẩn. Muốn dựng lại CSDL từ nguồn tham chiếu, chạy `python import_colab.py` (kiểm tra SHA-256 từng file ảnh). Trường hợp chạy lệnh từ thư mục khác, hãy `cd` vào thư mục `BTL_CSDLDPT` trước.

## Các trang

- **Tìm kiếm /**: Upload JPG/PNG → tách nền → chuẩn hóa 512×512 → trích HSV/HOG/GLCM → tìm trên **488 ảnh Database** hoặc **610 ảnh (demo)**. Hiển thị ảnh trước/sau tách nền, Top-5 và điểm từng đặc trưng. Kho vẫn dùng vector gốc; kết quả truy vấn mới không phải phép đo Precision@5 trong báo cáo.
- **Kho ảnh /kho-anh**: 610 ảnh thật của 10 loài, duyệt và lọc theo loài.
- **Đánh giá /danh-gia**: 122 ảnh Query vs 488 ảnh Database, cố định danh sách và thứ tự từ Colab, Precision@5 = **25,57377049% (156/610)**. Các kết quả riêng: HSV 20,00%; HOG 24,7541%; GLCM 23,7705%.

## Điểm kỹ thuật

- Đặc trưng: **HSV 288**, **HOG 34.596**, **GLCM 48**. Trọng số kết hợp 0,3 / 0,4 / 0,3.
- Tất cả BLOB gốc đã lưu trong SQLite và không bị tính lại khi khởi động web.
- Ảnh mới được kiểm tra định dạng/kích thước, sửa hướng EXIF rồi tách nền ở kích thước gốc. Kết quả RGBA được ghép lên nền đen, resize giữ tỷ lệ và căn giữa khung 512×512 trước khi trích đặc trưng bằng OpenCV + scikit-image. Model được nạp khi có truy vấn hợp lệ đầu tiên và dùng lại cho các truy vấn sau.
- Metadata có `split_type` và `row_index` để lưu rõ phân tập và thứ tự từ notebook; SHA-256 đã kiểm chứng với bộ ảnh đính kèm.
- Hai chế độ trên dùng chung ảnh và vector; chỉ thay tập ứng viên được tìm.

## Tách nền ảnh cây

`core/tree_segmentation.py` kết hợp hai model để lấy đủ gốc, thân và tán:

1. **BiRefNet-General** chọn cây chính và cho viền lá/cành mịn, nhưng có thể mất gốc, tán hoặc lấy nhầm vật nổi bật khác.
2. **Mask2Former Swin-L (ADE20K)** nhận biết vùng "tree", nhưng gộp cả cây phía sau.
3. **`core/tree_fusion.py`** bù phần tán và gốc bị thiếu, bỏ người, thú, nhà, bảng hiệu, trời và hạn chế bụi cây hai bên thân. Khi BiRefNet chọn nhầm vật khác hoặc cắt dở cây, bước này che phần không phải cây rồi chạy BiRefNet lần hai (183/610 ảnh của bộ dữ liệu).

Khi tách cả thư mục, ảnh kết quả lưu dạng PNG nền trong suốt 512×512, cây căn giữa và cạnh dài chiếm khoảng 90% khung (`vision.center_tree`). Khi trích đặc trưng, cây được ghép lên nền đen.

### CPU và GPU

Mặc định `auto`: dùng GPU NVIDIA nếu môi trường hỗ trợ, nếu không thì tự chuyển sang CPU. Dùng `--device cpu` hoặc `--device cuda` để chọn cố định.

| Môi trường | Thiết bị | Thời gian đo trên máy này (ảnh 512×512, chưa tính nạp model) |
|---|---|---|
| `.venv` (`requirements.txt`) | CPU | khoảng 30 giây/ảnh; khoảng 1 phút nếu phải chạy lần hai |
| `.qa/birefnet-gpu` (`onnxruntime-gpu` 1.26 + CUDA 12) | RTX 3050 4 GB | khoảng 1,4 giây/ảnh; khoảng 2 giây nếu phải chạy lần hai |

```powershell
# Một ảnh: ghi mask, cutout và ảnh so sánh vào .qa/birefnet/<tên-ảnh>/
.\.venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "D:\anh\cay.jpg"
# Cả thư mục, bỏ qua ảnh đã có kết quả
.\.qa\birefnet-gpu\Scripts\python.exe -X utf8 segment_folder.py <nguồn> <đích>
# Chạy web bằng GPU
.\.qa\birefnet-gpu\Scripts\python.exe -X utf8 -m flask --app core.app run --host 127.0.0.1 --port 5000
```

### File model

Các model nằm trong `.qa/birefnet-cache/` và không đi kèm mã nguồn:

- BiRefNet cho CPU (khoảng 928 MB): tự tải khi chạy lần đầu.
- `mask2former-ade/tree-semantic.onnx` (CPU, bắt buộc) và `tree-semantic-fp16.onnx` (GPU): tạo bằng `export_tree_model.py`, hoặc chép từ máy đã có. Thiếu file này thì chức năng tách nền báo lỗi.
- `gpu/birefnet-896-fp16.onnx` (GPU): bản xuất riêng, cần chép từ máy đã có. Thiếu file này thì chương trình chạy bằng CPU.

Để xử lý nhiều ảnh trong cùng chương trình, tạo một `TreeSegmenter` rồi dùng lại:

```python
from core.tree_segmentation import TreeSegmenter, load_image

segmenter = TreeSegmenter()  # device="auto"
result = segmenter.segment(load_image("anh.jpg"))
result.cutout.save("cay.png")
```

Module giữ kích thước, sửa hướng EXIF và giữ các vùng vốn trong suốt của ảnh. Khi tán cây chính lẫn vào cây phía sau, kết quả vẫn có thể dính một phần cây nền. `Dataset_CSDLDPT_512_tach_nen/` là bản tách nền của 610 ảnh để xem và dùng riêng; **kho tìm kiếm vẫn dùng ảnh gốc và vector Colab**. Trang đánh giá và CLI `evaluate` đo trên vector gốc, không phản ánh chất lượng của luồng truy vấn có tách nền.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app evaluate
```

**Chú ý:** Mốc 25,57% là kết quả trung bình của 122 ảnh truy vấn trong phép chia cố định. Truy vấn một ảnh mới không có Precision@5 cố định. Kết quả thời gian xử lý cũng có thể khác theo máy.

## Các file quan trọng

Năm module xử lý chính nằm trong thư mục `core/`:

- `core/app.py`: routes Flask và chọn phạm vi tìm kiếm.
- `core/catalog.py`: truy vấn SQLite, tính điểm cosine và đánh giá split chuẩn.
- `core/vision.py`: trích HSV, HOG, GLCM cho ảnh tải lên.
- `core/tree_segmentation.py`: tách cây khỏi nền trên CPU/GPU, có API dùng lại model và lệnh xuất ảnh so sánh.
- `core/tree_fusion.py`: kết hợp mask của hai model.

Các tài nguyên và công cụ hỗ trợ nằm ở thư mục gốc:

- `instance/trees.db`: CSDL đã chuyển từ bộ vector gốc.
- `reference/colab_trees.db`: CSDL tham chiếu để dựng lại/đối chiếu.
- `import_colab.py`: chuyển từ CSDL gốc sang lược đồ Flask, xác thực file ảnh.
- `segment_folder.py`: tách nền cả thư mục.
- `export_tree_model.py`: tạo model nhận biết cây dạng ONNX.
- `templates/`, `static/`: giao diện được giữ lại.
