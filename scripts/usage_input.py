"""Supply a readable copy of the one published CSV with broken field delimiters."""
import csv
import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

METADATA = Path(__file__).resolve().parents[1] / "data/metadata"


@contextmanager
def usage_input(path):
    # Gate byte offsets on both the published name and the exact source version.
    if path.name != "서울특별시 공공자전거 이용정보(시간대별)_2312.csv":
        yield path
        return
    with (METADATA / "sources.csv").open(encoding="utf-8", newline="") as f:
        source = next(r for r in csv.DictReader(f) if r["original_filename"] == path.name)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"{path.name}: 원본 해시가 달라 구분자 보정 위치를 적용할 수 없습니다.")
    with TemporaryDirectory() as tmp:
        view = Path(tmp) / path.name
        with (METADATA / "csv_repairs.csv").open(encoding="utf-8", newline="") as rules, \
                path.open("rb") as original, view.open("wb") as dest:
            for rule in csv.DictReader(rules):
                remaining = int(rule["line_start"]) - original.tell()
                if remaining < 0:
                    raise ValueError("보정 위치 순서 오류")
                while remaining:
                    block = original.read(min(remaining, 1 << 20))
                    if not block:
                        raise ValueError("보정 위치 이전에 파일 종료")
                    dest.write(block)
                    remaining -= len(block)
                line = original.readline()
                pos = int(rule["quote_position"])
                if hashlib.sha256(line).hexdigest() != rule["line_sha256"] or line[pos:pos+2] != b',"':
                    raise ValueError(f"원본 {rule['line']}행 확인 필요")
                dest.write(line[:pos] + b'"' + line[pos:])
            shutil.copyfileobj(original, dest)
        yield view
