"""시퀀스 딥러닝 모델: gru, patchtst (설계서 4절) 와 공통 학습 루프.

입력: SeqStore 의 원시 60일 × 6채널 창. 목표: y5_rank 에 대한 MSE.
공통 학습(설계서 고정값): AdamW, 학습률 1e-3, 배치 1024, 최대 20에폭, 검증 IC 로 조기 종료(인내 3),
씨앗 고정, torch.set_num_threads(8)(공통지침 4항, 2026-12-20 인계 후. 원 PC 2). 설계서에 없는 것: weight_decay 는 torch 기본값(0.01),
기울기 자르기 1.0(3차 lab_seq 와 같음).

GRU     : qlib `_refs/qlib/qlib/contrib/model/pytorch_gru.py` GRUModel 과 같은 구조
          (nn.GRU -> 마지막 시점 은닉 -> Linear(은닉, 1)). 은닉 64, 2층, 드롭아웃 0.1.
PatchTST: Time-Series-Library `_refs/Time-Series-Library/models/PatchTST.py`(분류 경로)와
          `layers/Embed.py` PatchEmbedding, `layers/Transformer_EncDec.py` EncoderLayer 를 읽고 옮겨 썼다.
          채널 독립: [B, 60, 6] -> 채널마다 따로 [B*6, 60] -> 끝에 보폭만큼 마지막 값 복제 채움(65)
          -> 길이 10, 보폭 5 패치 12개 -> Linear(10, 64, 편향 없음) + 사인 위치 임베딩 -> 드롭아웃
          -> 인코더 2층(헤드 4, 은닉 256 = 4×64, 사후 정규화 LayerNorm, GELU) -> BatchNorm1d
          -> [B, 6 × 64 × 12] 평탄화 -> 드롭아웃 -> Linear -> 점수 1개.
          원본과 다른 점: (1) 원본은 입력을 창별 평균·표준편차로 다시 정규화하지만, 여기서는 SeqStore 가
          이미 창 안에서 정규화하므로 하지 않는다(다시 하면 변동성 크기 정보가 사라진다).
          (2) 인코더 층은 torch 의 nn.TransformerEncoderLayer 를 썼다(원본 EncoderLayer 와 같은 계산 순서:
          어텐션 → 더하기 → LayerNorm → 1×1 변환 2개 → 더하기 → LayerNorm).
학습 루프 출처: 3차 연구 `차트 아록리즘 분석/src/lab_seq.py` SeqModel.fit.
"""
import math
import time

import numpy as np
import torch
from torch import nn

from ..metrics import mean_ic

torch.set_num_threads(8)   # 공통지침 4항(인계 후 8, 원 PC 2)

LR = 1e-3
BATCH = 1024
MAX_EPOCHS = 20
PATIENCE = 3
GRAD_CLIP = 1.0


class GRUNet(nn.Module):
    def __init__(self, c=6, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(c, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden, 1)

    def forward(self, x):                 # x [B, L, C]
        out, _ = self.rnn(x)
        return self.fc_out(out[:, -1]).squeeze(-1)


class PatchTSTNet(nn.Module):
    def __init__(self, c=6, seq_len=60, patch=10, stride=5, d=64, heads=4, layers=2, dropout=0.2):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.pad = nn.ReplicationPad1d((0, stride))
        self.n_patch = (seq_len + stride - patch) // stride + 1            # 60 -> 12
        self.embed = nn.Linear(patch, d, bias=False)
        pe = torch.zeros(self.n_patch, d)
        pos = torch.arange(self.n_patch).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * -(math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.BatchNorm1d(d)
        self.head_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(c * d * self.n_patch, 1)

    def forward(self, x):                 # x [B, L, C]
        B, _, C = x.shape
        z = self.pad(x.permute(0, 2, 1))                                   # [B, C, L+stride]
        z = z.unfold(-1, self.patch, self.stride)                          # [B, C, P, patch]
        z = z.reshape(B * C, self.n_patch, self.patch)                     # 채널 독립
        z = self.drop(self.embed(z) + self.pe)
        z = self.encoder(z)                                                # [B*C, P, d]
        z = self.norm(z.transpose(1, 2))                                   # [B*C, d, P]
        z = self.head_drop(z.reshape(B, -1))                               # [B, C*d*P]
        return self.proj(z).squeeze(-1)


NETS = {"gru": GRUNet, "patchtst": PatchTSTNet}


def predict_net(net, store, g, bs=4096):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(g), bs):
            out.append(net(torch.from_numpy(store.gather(g[i:i + bs]))).numpy())
    return np.concatenate(out) if out else np.empty(0, dtype="float32")


class SeqModel:
    """실행기 규약(fit/predict)에 맞춘 시퀀스 모델. store: SeqStore."""
    kind = "seq"

    def __init__(self, arch, store, seed=0, lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                 max_batches=None, verbose=False, **net_kw):
        self.name, self.arch, self.store, self.seed = arch, arch, store, seed
        self.lr, self.batch, self.max_epochs, self.patience = lr, batch, max_epochs, patience
        self.max_batches, self.verbose, self.net_kw = max_batches, verbose, net_kw   # max_batches: 속도 측정용
        self.info = {}

    def _valid_ic(self, valid, vg):
        ok = vg >= 0
        p = np.full(len(valid), np.nan)
        p[ok] = predict_net(self.net, self.store, vg[ok])
        return mean_ic(valid.assign(pred=p), "pred", "y5")

    def fit(self, train, valid):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        g = self.store.locate(train)
        y = train["y5_rank"].to_numpy("float32")
        ok = g >= 0
        g, y = g[ok], y[ok]
        vg = self.store.locate(valid)
        self.net = NETS[self.arch](**self.net_kw)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        best, best_state, bad, secs, ics = -np.inf, None, 0, [], []
        for ep in range(self.max_epochs):
            t0 = time.time()
            self.net.train()
            perm = rng.permutation(len(g))
            for k, i in enumerate(range(0, len(perm), self.batch)):
                if self.max_batches is not None and k >= self.max_batches:
                    break
                b = perm[i:i + self.batch]
                if len(b) < 2:            # BatchNorm 은 표본 1개로 학습할 수 없다
                    continue
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.net(torch.from_numpy(self.store.gather(g[b]))), torch.from_numpy(y[b]))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP)
                opt.step()
            ic = self._valid_ic(valid, vg)
            secs.append(round(time.time() - t0, 1))
            ics.append(round(float(ic), 4))
            if self.verbose:
                print(f"    {self.arch} 씨앗{self.seed} 에폭{ep + 1} 검증IC={ic:+.4f} {secs[-1]}초", flush=True)
            if ic > best:                 # NaN 은 개선으로 치지 않는다
                best, bad = ic, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.info = {"epochs": len(ics), "best_epoch": int(np.argmax(ics)) + 1 if best_state is not None else 0,
                     "valid_ic": float(best) if best_state is not None else float("nan"),
                     "train_samples": int(len(g)), "epoch_sec": secs}

    def predict(self, df):
        g = self.store.locate(df)
        ok = g >= 0
        out = np.full(len(df), np.nan)
        if ok.any():
            out[ok] = predict_net(self.net, self.store, g[ok])
        return out
