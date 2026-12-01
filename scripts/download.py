"""Fetch the official attachments pinned in data/metadata/sources.csv."""
import argparse
import csv
import hashlib
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/metadata/sources.csv"


def verify(path, row):
    if path.stat().st_size == int(row["bytes"]):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]:
                return
    raise ValueError(f"크기/SHA-256 불일치: {path.name}")


def fetch(row, check_only=False):
    path = ROOT / row["relative_path"]
    if path.exists() or check_only:
        verify(path, row)
        return "검증"
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Referer": row["source_page"]}
    if row["method"] == "POST":
        req = Request(row["post_url"], data=row["post_form"].encode("ascii"), headers=headers)
    else:
        req = Request(row["download_url"], headers=headers)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        for attempt in range(3):
            try:
                with urlopen(req, timeout=120) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
                verify(temporary, row)
                break
            except (URLError, TimeoutError, OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return "확보"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="로컬 원본의 크기·해시만 검산")
    parser.add_argument("--period", help="해당 월에 필요한 자료만 선택 (YYYYMM)")
    args = parser.parse_args()
    with SOURCES.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.period:
        rows = [row for row in rows if row["period"].split("-")[0] <= args.period
                <= row["period"].split("-")[-1]]
    if not rows:
        parser.error("선택한 기간의 파일이 없습니다.")
    for row in rows:
        print(fetch(row, args.check_only), row["original_filename"], flush=True)


if __name__ == "__main__":
    main()
