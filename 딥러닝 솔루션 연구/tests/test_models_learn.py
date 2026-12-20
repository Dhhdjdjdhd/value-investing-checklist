"""모델 시험: 네 모델이 합성 데이터에 심은 신호를 배우는지, 구조가 설계서 4절과 같은지, 씨앗 재현성.

딥러닝 두 개는 이 PC 에서 몇 분 걸린다. 다른 세션이 무거운 작업 중이면(results/run.lock) 끝난 뒤에 돌릴 것.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from dlsol.data import DataSource
from dlsol.metrics import mean_ic
from dlsol.models import make
from dlsol.models.deep import GRUNet, PatchTSTNet
from dlsol.models.tabular import LGB_PARAMS, rank_by_date
from dlsol.synth import make_synth


@pytest.fixture(scope="module")
def syn():
    """30종목 × 4년. 2010~2012 학습, 2013 상반기 검증, 2013 하반기 테스트(사이에 6거래일 이상 비움)."""
    panel, feat, label = make_synth(n_tickers=30, start="2010-01-01", end="2013-12-31", seed=21, beta=0.006)
    return panel, feat, label


def split(src):
    fit = src.frame("2010-06-01", "2012-12-14").dropna(subset=["y5_rank"])
    valid = src.frame("2013-01-02", "2013-06-14").dropna(subset=["y5_rank"])
    test = src.frame("2013-07-01", "2013-12-31").dropna(subset=["y5_rank"])
    return fit, valid, test


@pytest.mark.parametrize("name,kw,floor", [
    ("ridge", {}, 0.15),
    ("lgb", {"min_child_samples": 100}, 0.15),       # 합성 표본(약 2만 행)이 작아 잎 최소만 줄임. 실제 실행은 1000
    ("gru", {"max_epochs": 4}, 0.05),
    ("patchtst", {"max_epochs": 4}, 0.05),
])
def test_model_learns_planted_signal(syn, name, kw, floor):
    panel, feat, label = syn
    kind = "tab" if name in ("ridge", "lgb") else "seq"
    src = DataSource("syn", kind, panel=panel, feat=feat, label=label)
    fit, valid, test = split(src)
    m = make(name, src, **kw)(0)
    m.fit(fit, valid)
    p = m.predict(test)
    assert len(p) == len(test) and np.isfinite(p).all()
    ic = mean_ic(test.assign(pred=p), "pred", "y5")
    print(f"{name}: 테스트 IC {ic:.3f} {m.info}")
    assert ic > floor
    if kind == "seq":
        assert 1 <= m.info["best_epoch"] <= m.info["epochs"] <= 4 and m.info["valid_ic"] > floor


def test_seq_model_seed_reproducible_and_nan_for_short_history(syn):
    panel, feat, label = syn
    src = DataSource("syn", "seq", panel=panel, feat=feat, label=label)
    fit, valid, _ = split(src)
    early = src.frame("2010-01-01", "2010-02-26")            # 이력 60행 미만 구간
    ps = []
    for seed in (0, 0, 1):
        m = make("gru", src, max_epochs=1, max_batches=3)(seed)
        m.fit(fit, valid)
        ps.append(m.predict(valid))
        assert np.isnan(m.predict(early)).all()
    np.testing.assert_array_equal(ps[0], ps[1])
    assert not np.allclose(ps[0], ps[2])


def test_architectures_match_design():
    g = GRUNet()
    assert (g.rnn.input_size, g.rnn.hidden_size, g.rnn.num_layers, g.rnn.dropout) == (6, 64, 2, 0.1)
    p = PatchTSTNet()
    assert p.n_patch == 12 and p.patch == 10 and p.stride == 5
    assert p.embed.in_features == 10 and p.embed.out_features == 64 and p.embed.bias is None
    assert len(p.encoder.layers) == 2 and p.encoder.layers[0].self_attn.num_heads == 4
    assert p.encoder.layers[0].linear1.out_features == 256 and p.drop.p == 0.2
    assert p.proj.in_features == 6 * 64 * 12
    x = torch.randn(5, 60, 6)
    assert g(x).shape == (5,) and p(x).shape == (5,)
    assert LGB_PARAMS["n_estimators"] == 300 and LGB_PARAMS["learning_rate"] == 0.05 and LGB_PARAMS["min_child_samples"] == 1000


def test_patchtst_is_channel_independent_until_head():
    """한 채널만 바꾸면 인코더 출력에서 그 채널 몫만 바뀐다(채널끼리 섞이는 곳은 마지막 Linear 뿐)."""
    p = PatchTSTNet().eval()
    feats = {}
    p.head_drop.register_forward_hook(lambda m, i, o: feats.__setitem__("z", o.detach().clone()))
    x = torch.randn(3, 60, 6)
    p(x)
    a = feats["z"].reshape(3, 6, -1)
    x2 = x.clone()
    x2[:, :, 2] += 1.0
    p(x2)
    b = feats["z"].reshape(3, 6, -1)
    same = [bool(torch.allclose(a[:, c], b[:, c], atol=1e-6)) for c in range(6)]
    assert same == [True, True, False, True, True, True]


def test_rank_by_date():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 4 + ["2020-01-03"] * 3),
                       "f_a": [3.0, 1.0, np.nan, 2.0, 10.0, 30.0, 20.0], "f_b": [np.nan] * 4 + [5.0, 5.0, 7.0]})
    r = rank_by_date(df, ["f_a", "f_b"])
    np.testing.assert_allclose(r[:, 0], [0.5, -0.5, 0.0, 0.0, -0.5, 0.5, 0.0])   # 결측은 가운데(0)
    np.testing.assert_allclose(r[:, 1], [0, 0, 0, 0, -0.25, -0.25, 0.5])         # 전부 결측인 날은 0, 동점은 평균 순위
