"""부트스트랩 차이가 난수 소비 순서 때문인지 확인 (작업자 A).

1) 독립 루프(복제마다 Sharpe 직접 계산)를 엔진과 같은 난수 배치 모양(seed 0, 250개씩 (m, nb))으로 소비 → 엔진과 정확히 같아야 함
2) 독립 함수를 seed 20개로 돌린 분포 안에 엔진 값이 들어오는지
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import verify_engine as V  # noqa: E402
from verify_stats import boot_prob, boot_mean, sharpe  # noqa: E402
from dlsol.lock import run_lock  # noqa: E402
from dlsol.metrics import bootstrap_mean_ci, bootstrap_sharpe_prob  # noqa: E402


def boot_prob_englayout(a, b, block=20, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    T = len(a)
    k = int(np.ceil(T / block))
    wins = 0
    for i in range(0, n, 250):
        S = rng.integers(0, T, (min(250, n - i), k))
        for starts in S:
            idx = ((starts[:, None] + np.arange(block)) % T).ravel()[:T]
            wins += sharpe(a[idx]) > sharpe(b[idx])
    return wins / n


def boot_mean_englayout(x, block=4, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    T = len(x)
    k = int(np.ceil(T / block))
    S = rng.integers(0, T, (n, k))
    m = np.array([x[((s[:, None] + np.arange(block)) % T).ravel()[:T]].mean() for s in S])
    return dict(lo=float(np.quantile(m, 0.05)), hi=float(np.quantile(m, 0.95)), p_pos=float((m > 0).mean()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}
    with run_lock("A", "부트스트랩 난수 순서 확인(검증용 신호, 성적 계산 없음)"):
        for u in ("u1", "u2"):
            close = V.load_panel(u)
            cal = close.index
            g = V.grid(cal, V.windows(cal))
            for name in ("mom", "rnd"):
                pr = pd.read_parquet(V.OUT / f"pred_{name}_{u}.parquet")
                pw = pr.pivot(index="date", columns="ticker", values="pred").reindex(index=cal, columns=close.columns)
                top, _ = V.simulate(close, pw, g, 0.001)
                ew, _ = V.simulate(close, pw, g, 0.001, baseline=True)
                a, b = top.to_numpy(), ew.to_numpy()
                e = bootstrap_sharpe_prob(top, ew)["prob"]
                same = boot_prob_englayout(a, b)
                ps = [boot_prob(a, b, seed=s) for s in range(20)]
                r = dict(eng=e, ind_englayout_seed0=same, ind_seeds_min=min(ps), ind_seeds_max=max(ps),
                         ind_seeds_mean=float(np.mean(ps)), ind_seeds_sd=float(np.std(ps, ddof=1)))
                out[f"{name}_{u}"] = r
                print(name, u, r, flush=True)
        ic = np.random.default_rng(5).standard_normal(150) * 0.05 + 0.01
        out["mean_ci"] = dict(eng=bootstrap_mean_ci(ic), ind_englayout_seed0=boot_mean_englayout(ic))
        print(out["mean_ci"], flush=True)
    (V.OUT / "boot_rng_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
