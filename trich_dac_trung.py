"""Trích HSV, HOG, GLCM của mọi ảnh đã tách nền rồi lưu vào CSDL.

Chạy: .\\.venv\\Scripts\\python.exe -X utf8 trich_dac_trung.py
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from core.app import DEFAULT_DATA, DEFAULT_DATABASE
from core.catalog import Catalog, evaluate, species_name
from core.vision import decode, extract, prepare_tree


def trich_anh(path: Path):
    """Đọc một ảnh PNG nền trong suốt, trả về mã băm và 3 vector."""
    data = path.read_bytes()
    cutout = decode(data)
    image, mask = prepare_tree(cutout, cutout.getchannel("A"))
    return sha256(data).hexdigest(), cutout.size, extract(image, mask=mask)


def luu_csdl(catalog: Catalog, root: Path, paths, results):
    """Thay toàn bộ ảnh và vector trong một giao dịch: lỗi giữa chừng thì CSDL giữ nguyên."""
    with catalog.write() as db:
        nguon = {row[0]: row[1:] for row in db.execute("SELECT Tree_ID, Source, Original_Name FROM images")}
        db.execute("DELETE FROM images")  # vector bị xoá theo nhờ khoá ngoại ON DELETE CASCADE
        for number, (path, (digest, size, vectors)) in enumerate(zip(paths, results, strict=True), 1):
            db.execute(
                "INSERT INTO images VALUES (?, ?, ?, ?, ?, 'PNG', ?, ?, ?, 'database', ?)",
                (path.stem, path.name, species_name(path.parent.name), *size,
                 path.relative_to(root).as_posix(), *nguon.get(path.stem, (None, None)), number),
            )
            db.execute(
                "INSERT INTO image_features VALUES (?, ?, ?, ?, ?)",
                (path.stem, digest, *(vector.tobytes() for vector in vectors)),
            )


def main():
    paths = sorted(DEFAULT_DATA.glob("*/*.png"))
    if not paths:
        raise SystemExit("Không tìm thấy ảnh đã tách nền.")
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(trich_anh, paths, chunksize=8))
    catalog = Catalog(DEFAULT_DATABASE)
    luu_csdl(catalog, DEFAULT_DATA, paths, results)
    report = evaluate(catalog, stratified=True)
    print(f"Đã lưu {len(paths)} ảnh vào {DEFAULT_DATABASE.name}")
    for method, score in zip(report["methods"], report["overall"], strict=True):
        print(f"Precision@5 {method}: {score:.2%}")


if __name__ == "__main__":
    main()
