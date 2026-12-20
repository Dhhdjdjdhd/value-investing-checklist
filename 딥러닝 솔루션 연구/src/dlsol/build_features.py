"""특징·정답 파일 생성 (작업자 A, 2단계).

    py -3.12 src/dlsol/build_features.py [u1 u2]

data/panel_<u>.parquet -> data/feat_<u>.parquet (date, ticker, f_* float32), data/label_<u>.parquet (date, ticker, y5, y5_rank)
메모리를 아끼려고 특징은 연도 단위로 계산해 이어 쓴다(행 묶음 = 1년, date 오름차순 → 날짜 필터로 빨리 읽힌다).
"""
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dlsol import features as F  # noqa: E402
from dlsol.lock import run_lock  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"


def build(u):
    t0 = time.time()
    panel = pd.read_parquet(DATA / f"panel_{u}.parquet")
    lab = F.make_labels(panel)
    lab["date"] = lab["date"].astype("datetime64[ns]")
    lab["ticker"] = lab["ticker"].astype(str)
    lab.to_parquet(DATA / f"label_{u}.parquet", index=False)
    print(u, "label", len(lab), "y5 있는 행", int(lab.y5.notna().sum()), round(time.time() - t0), "초", flush=True)

    tmp, out = DATA / f"feat_{u}.parquet.tmp", DATA / f"feat_{u}.parquet"
    writer, n = None, 0
    for y in sorted(panel["date"].dt.year.unique()):
        f = F.alpha158(panel, start=f"{y}-01-01", end=f"{y}-12-31")
        f["date"] = f["date"].astype("datetime64[ns]")
        f["ticker"] = f["ticker"].astype(str)
        tb = pa.Table.from_pandas(f, preserve_index=False)
        writer = writer or pq.ParquetWriter(tmp, tb.schema, compression="zstd")
        writer.write_table(tb)
        n += len(f)
        print(u, y, len(f), round(time.time() - t0), "초", flush=True)
    writer.close()
    tmp.replace(out)
    assert n == len(panel)
    print(u, "feat", n, "행", round(out.stat().st_size / 2 ** 20), "MB", flush=True)


if __name__ == "__main__":
    with run_lock("A(8c)", "Alpha158 특징·정답 생성"):
        for u in sys.argv[1:] or ["u1", "u2"]:
            build(u)
