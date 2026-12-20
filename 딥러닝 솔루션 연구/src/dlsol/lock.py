"""공통지침 4번: 무거운 작업은 한 번에 하나. results/run.lock 과 남은 메모리 확인."""
import ctypes
import time
from contextlib import contextmanager
from pathlib import Path

from .data import RESULTS

LOCK = RESULTS / "run.lock"
MIN_FREE_MB = 1500


def free_mb():
    """남은 물리 메모리(MB). 윈도우 API 직접 호출(추가 패키지 없이)."""
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 20
    except Exception:
        return float("nan")


@contextmanager
def run_lock(owner, task, path=LOCK, min_free_mb=MIN_FREE_MB):
    """잠금이 이미 있거나 메모리가 모자라면 시작하지 않고 예외. 끝나면(실패해도) 잠금을 지운다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fm = free_mb()
    if fm == fm and fm < min_free_mb:
        raise RuntimeError(f"남은 메모리 {fm:.0f}MB < {min_free_mb}MB: 기다렸다 다시 실행")
    try:
        with open(path, "x", encoding="utf-8") as f:   # 이미 있으면 FileExistsError
            f.write(f"{owner} | {task} | {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    except FileExistsError:
        raise RuntimeError(f"잠금이 있음({path}): {path.read_text(encoding='utf-8').strip()}") from None
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
