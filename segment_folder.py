"""Tách cây khỏi nền hàng loạt (CPU hoặc GPU) và lưu PNG trong suốt 512×512, cây căn giữa."""

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from core.tree_segmentation import DEFAULT_THREADS, DEVICES, TreeSegmenter, load_image
from core.vision import center_tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Thư mục ảnh JPEG hoặc PNG.")
    parser.add_argument("output", type=Path, help="Thư mục kết quả riêng.")
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="auto (mặc định) dùng GPU nếu có, không thì CPU.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--limit", type=int, help="Số ảnh mới tối đa để chạy thử.")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        parser.error(f"Không tìm thấy thư mục ảnh: {source}")
    if source == output or source in output.parents or output in source.parents:
        parser.error("Chọn hai thư mục riêng biệt, không lồng nhau.")
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads và --limit phải lớn hơn hoặc bằng 1.")

    jobs = {}
    for image in sorted(source.rglob("*")):
        if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            destination = output / image.relative_to(source).with_suffix(".png")
            if destination in jobs:
                parser.error(f"Hai ảnh trùng tên đầu ra: {destination}")
            jobs[destination] = image
    if not jobs:
        parser.error("Thư mục không có ảnh JPEG hoặc PNG.")

    pending = [(image, path) for path, image in jobs.items() if not path.is_file()]
    skipped = len(jobs) - len(pending)
    print(f"Tìm thấy {len(jobs)} ảnh, đã có {skipped} ảnh kết quả.", flush=True)
    if not pending:
        return 0
    if args.limit is not None:
        pending = pending[:args.limit]

    print("Đang nạp model...", flush=True)
    segmenter = TreeSegmenter(args.threads, device=args.device)
    print(f"Chạy trên {segmenter.device.upper()}.", flush=True)
    started = perf_counter()
    failed = 0
    warnings = 0
    for index, (image, destination) in enumerate(pending, 1):
        relative = image.relative_to(source)
        try:
            loaded = load_image(image)
        except (OSError, ValueError) as error:
            print(f"Không đọc được {relative} ({error})", file=sys.stderr, flush=True)
            failed += 1
            continue

        result = segmenter.segment(loaded)
        try:
            tree = center_tree(result.cutout)
        except ValueError:
            print(f"Không tách được cây trong {relative}", file=sys.stderr, flush=True)
            failed += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            tree.save(temporary, format="PNG")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        if result.mask.getextrema() == (255, 255):
            print(f"Cần kiểm tra mặt nạ đồng nhất của {relative}", file=sys.stderr, flush=True)
            warnings += 1
        if index == 1 or index % 10 == 0 or index == len(pending):
            print(f"[{index}/{len(pending)}] {relative} ({result.inference_seconds:.2f}s)",
                  flush=True)

    print(f"Đã lưu {len(pending) - failed} ảnh mới tại {output}. "
          f"Lỗi {failed}, mặt nạ đồng nhất {warnings}. "
          f"Thời gian {perf_counter() - started:.1f}s.", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
