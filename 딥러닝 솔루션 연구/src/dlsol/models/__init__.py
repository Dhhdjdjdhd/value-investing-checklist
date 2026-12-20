"""모델 등록부 (설계서 4절). make(name, source) 는 seed -> 모델 을 만드는 함수를 준다."""

KIND = {"ridge": "tab", "lgb": "tab", "gru": "seq", "patchtst": "seq"}
DEFAULT_SEEDS = {"ridge": (0,), "lgb": (0,), "gru": (0, 1, 2), "patchtst": (0, 1, 2)}
ENS_MEMBERS = ("lgb", "gru", "patchtst")


def make(name, source, **kw):
    """source: DataSource(시퀀스 모델은 source.seqstore 를 쓴다). kw 는 모델 생성자에 그대로."""
    if name == "ridge":
        from .tabular import RidgeModel
        return lambda seed: RidgeModel(seed, **kw)
    if name == "lgb":
        from .tabular import LGBModel
        return lambda seed: LGBModel(seed, **kw)
    if name in ("gru", "patchtst"):
        from .deep import SeqModel
        return lambda seed: SeqModel(name, source.seqstore, seed, **kw)
    raise ValueError(f"모르는 모델: {name}")
