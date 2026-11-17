"""İşlenmiş veriyi yükleme ve (bağlam modeli için) pencere kurma.

Pencereler diske yazılmaz: çerçeve matrisi bir kez (mümkünse ekran kartı belleğine) yüklenir,
her batch için pencere indeksleri anlık hesaplanır. Pencere yalnızca GEÇMİŞ çerçeveleri içerir
ve kendi segmentinin dışına taşmaz; taşan konumlar sıfır + maske olur.
"""

import json
from pathlib import Path

import numpy as np
import torch

from common import PROJECT_ROOT


class ProcessedData:
    def __init__(self, proc_dir="data/processed", part="train", device="cpu", max_rows=None):
        d = Path(proc_dir)
        if not d.is_absolute():
            d = PROJECT_ROOT / d
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        p = d / part
        X = np.load(p / "X.npy")
        self.y = np.load(p / "y.npy").astype(np.int64)
        self.split = np.load(p / "split.npy")
        self.segment = np.load(p / "segment.npy")
        self.episode = np.load(p / "episode.npy")
        self.time_epoch = np.load(p / "time_epoch.npy")
        if max_rows:   # yalnızca hızlı kod denemesi için
            X, self.y, self.split, self.segment, self.episode, self.time_epoch = (
                a[:max_rows] for a in (X, self.y, self.split, self.segment, self.episode, self.time_epoch))
        self.n, self.n_features = X.shape
        self.device = torch.device(device)
        self.X = torch.from_numpy(np.ascontiguousarray(X)).to(self.device)
        self.y_t = torch.from_numpy(self.y).to(self.device)
        # her çerçevenin kendi segmentinin başlangıç indeksi (pencere sınırı için)
        seg = self.segment
        starts = np.zeros(self.n, dtype=np.int64)
        change = np.flatnonzero(np.diff(seg) != 0) + 1
        bounds = np.concatenate([[0], change])
        for a, b in zip(bounds, np.append(change, self.n)):
            starts[a:b] = a
        self.seg_start = torch.from_numpy(starts).to(self.device)

    def indices(self, split_code):
        return np.flatnonzero(self.split == split_code)

    def frames(self, idx):
        """Tek çerçeve girdisi: (B, F)."""
        return self.X[idx]

    def windows(self, idx, W):
        """Bağlam girdisi: (B, W, F) ve geçerlilik maskesi (B, W). Son konum = çerçevenin kendisi."""
        offs = torch.arange(-W + 1, 1, device=self.device)
        pos = idx.unsqueeze(1) + offs.unsqueeze(0)                  # (B, W)
        valid = pos >= self.seg_start[idx].unsqueeze(1)
        pos = torch.where(valid, pos, idx.unsqueeze(1))
        Xw = self.X[pos] * valid.unsqueeze(-1).to(self.X.dtype)
        return Xw, valid


def batch_iterator(indices, batch_size, shuffle, generator=None, device="cpu"):
    idx = torch.as_tensor(indices, dtype=torch.long)
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=generator)]
    idx = idx.to(device)
    for s in range(0, len(idx), batch_size):
        yield idx[s:s + batch_size]
