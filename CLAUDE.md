# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Ứng dụng Flask tìm kiếm ảnh cây (bài tập lớn môn CSDL đa phương tiện). Trả lời người dùng bằng tiếng Việt. Giao diện, thông báo lỗi, tài liệu và phần lớn comment đều là tiếng Việt; văn bản mới hiển thị cho người dùng cũng phải là tiếng Việt. Tài liệu đầy đủ nằm trong `README.md`.

## Lệnh thường dùng

Chạy bằng PowerShell tại thư mục gốc. Dùng Python 3.12 hoặc 3.13 và chỉ rõ phiên bản: `py` không kèm phiên bản có thể chọn bản mới hơn, chưa được hỗ trợ.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 import_colab.py      # tạo instance/trees.db nếu chưa có
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app run --host 127.0.0.1 --port 5000
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app evaluate   # Precision@5; ghi đè báo cáo đã lưu

# Test (unittest; dự án không cấu hình linter)
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m unittest tests.test_search.SearchTests.test_empty_mask_does_not_search_black_image

# Tách nền: một ảnh, hoặc cả thư mục (bỏ qua ảnh đã có kết quả)
.\.venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "path\to\image.jpg"
.\.venv\Scripts\python.exe -X utf8 segment_folder.py <source> <output> --limit 5
```

Muốn dùng GPU, thay `.venv` bằng `.qa\birefnet-gpu` (có `onnxruntime-gpu`). `TreeSegmenter(device="auto")` tự chuyển sang CPU nếu thiếu CUDA hoặc file model GPU.

Cần giữ `-X utf8` vì đường dẫn và nội dung in ra có tiếng Việt.

`instance/` bị gitignore và có thể không tồn tại, dù README nói đã có sẵn. `Catalog` tự tạo CSDL rỗng khi thiếu file mà không báo lỗi, nên kho ảnh trống hoặc `tests/test_system.py` lỗi thường là do chưa chạy `import_colab.py`. `test_search.py` không cần CSDL thật hay model.

`.qa/` là thư mục nháp bị gitignore, chứa cache model, virtualenv và các thử nghiệm (hàng nghìn file). Loại nó khỏi các lệnh tìm kiếm đệ quy. Test tạo thư mục tạm trong đó.

## Kiến trúc

Luồng truy vấn (`POST /` trong `core/app.py`): `vision.decode` kiểm tra ảnh → `TreeSegmenter.segment` tách nền → `vision.prepare` ghép lên nền đen và đưa về 512×512 → `vision.extract` trả về (HSV 288, HOG 34596, GLCM 48) → `catalog.Index.search` lấy Top-5 theo cosine có trọng số (0,3 / 0,4 / 0,3).

- Vector trong kho đến từ bản xuất Colab (`reference/colab_trees.db`), không phải do code này trích ra. `import_colab.py` chép nguyên BLOB (float32) vào `instance/trees.db` sau khi kiểm tra SHA-256 của từng ảnh.
- Chỉ ảnh truy vấn được tách nền; 610 ảnh trong kho và vector của chúng thì không. `evaluate` chỉ so các vector đã lưu nên không đo chất lượng luồng upload.
- `images.split_type` là `query` (122) hoặc `database` (488); `row_index` giữ thứ tự của Colab. Phạm vi tìm `database` dùng 488 ảnh, `all` dùng cả 610.
- `TreeSegmenter` chạy BiRefNet (viền mịn, cây chính) và Mask2Former ADE20K (vùng "tree"), rồi `core/tree_fusion.py` kết hợp hai mask. Khi BiRefNet chọn nhầm vật hoặc cắt dở cây (183/610 ảnh), `fuse` che phần không phải cây và gọi BiRefNet lần hai qua tham số `segment`, nên những ảnh đó lâu gần gấp đôi trên CPU. Các ngưỡng trong đó được chỉnh bằng mắt trên ảnh khó; đổi ngưỡng thì phải xem lại ảnh kết quả, test chỉ kiểm tra hình giả lập.
- CPU dùng BiRefNet 1024 qua rembg (khoảng 30 giây/ảnh); GPU dùng bản 896 fp16 riêng (khoảng 1,4 giây/ảnh) vì bản của rembg tràn bộ nhớ GPU 4 GB. Hai đường cho mask gần giống nhau, không trùng từng pixel.
- Model nằm trong `.qa/birefnet-cache/`, chỉ BiRefNet CPU tự tải; file Mask2Former do `export_tree_model.py` tạo. Model chỉ nạp khi có truy vấn hợp lệ đầu tiên, giữ trong `app.extensions["tree_segmenter"]` và chạy dưới khóa. Test mock `core.app.TreeSegmenter`.
- `TREE_DATASET` và `TREE_DATABASE` (hoặc `create_app(dataset, database)`) thay đường dẫn mặc định.

## Điều phải giữ nguyên

- Benchmark phải đúng 156/610 (Precision@5 = 25,57377049%). `import_colab.py` và `tests/test_system.py` đều kiểm tra con số này, và nó khớp với báo cáo. Đổi trọng số, cách chuẩn hóa, thứ tự dòng hoặc cách sắp xếp đều có thể làm sai lệch.
- Không trích lại vector của kho. Lệnh `flask import-images` bị chặn có chủ đích; `catalog.import_dataset` là code cũ không còn được gọi, chạy nó sẽ xóa vector Colab và phân tập.
- `vision.extract` phải giữ đúng tham số và thứ tự của bộ xuất Colab, nếu không vector truy vấn sẽ không còn so sánh được với vector đã lưu.
- Nếu tách nền lỗi (503) hoặc mặt nạ rỗng (422), yêu cầu phải thất bại; không được chuyển sang tìm bằng ảnh chưa tách nền.
- Ảnh upload chỉ được xử lý trong bộ nhớ, không bao giờ ghi vào kho.
