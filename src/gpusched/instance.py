"""Đọc instance bài toán từ data/processed/instances/*.csv."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .utils import DATA


@dataclass
class Instance:
    name: str
    r: np.ndarray      # thời điểm đến (giây, tương đối đầu cửa sổ)
    p: np.ndarray      # thời lượng chạy (giây)
    g: np.ndarray      # nhu cầu GPU (đơn vị %, 100 = 1 GPU)
    cap: int           # năng lực cụm (đơn vị %)
    meta: dict = field(default_factory=dict)
    job_id: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.r.shape[0])

    def with_cap(self, cap: int) -> "Instance":
        cap = int(max(cap, self.g.max()))
        return Instance(self.name, self.r, self.p, self.g, cap, {**self.meta, "cap_pct": cap}, self.job_id)

    def with_p(self, p_new: np.ndarray, tag: str = "") -> "Instance":
        return Instance(self.name + tag, self.r, np.asarray(p_new, np.int64), self.g, self.cap, dict(self.meta),
                        self.job_id)

    def lower_bound_avg_jct_h(self) -> float:
        """Cận dưới tầm thường: mọi job không phải chờ -> JCT_j = p_j."""
        return float(self.p.mean()) / 3600


def manifest() -> pd.DataFrame:
    return pd.read_csv(DATA / "instances_manifest.csv")


def load_instance(name: str) -> Instance:
    man = manifest().set_index("name")
    df = pd.read_csv(DATA / "instances" / f"{name}.csv")
    meta = man.loc[name].to_dict()
    return Instance(
        name=name,
        r=df["r"].to_numpy(np.int64),
        p=df["p"].to_numpy(np.int64),
        g=df["g"].to_numpy(np.int64),
        cap=int(meta["cap_pct"]),
        meta=meta,
        job_id=df["job_id"].to_numpy(),
    )


def instances_of(split: str, n: int | None = None) -> list[str]:
    man = manifest()
    sel = man[man["split"] == split]
    if n is not None:
        sel = sel[sel["n"] == n]
    return sel["name"].tolist()
