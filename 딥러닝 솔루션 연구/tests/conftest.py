"""pytest 공용 설정: src 를 경로에 넣어 `import dlsol` 이 되게 한다."""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
