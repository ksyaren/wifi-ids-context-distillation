"""Modeller.

SadiaCNN: Sadia ve ark. (2024) Tablo 6 yapısı birebir korunarak uyarlandı:
  Conv1D(32, çekirdek 3, same) → MaxPool(4) → Dropout → Conv1D(64, çekirdek 3, same) → MaxPool(2)
  → Dropout → Flatten → Dense(256) → Dropout → Dense(sınıf sayısı).
  Tabloda olmayan seçimlerimiz: ReLU etkinleştirme, dropout oranı (ayardan).
  Girdi: tek çerçevenin özellik vektörü 1 kanallı bir dizi gibi okunur (B, F, 1), Sadia'daki gibi.
DNN3 ve LSTMNet: Sadia'nın DNN(3) ve RNN-LSTM modellerinin ayrıntıları elimizde olmadığı için
  kendi tasarımımız (makalede böyle belirtilecek).
ContextTransformer: bağlam modeli (yalnızca eğitimde kullanılır).
TemporalCNN: kısa geçmişe (W çerçeve, ör. 16) bakan hafif zamansal model; sahada çalışacak model adayı.
  Nedensel (yalnızca geçmişe bakan) genişletilmiş 1B evrişimler zaman ekseninde; parametre sayısı
  tek çerçeve CNN'iyle aynı düzeyde tutulur (~78k) ki karşılaştırma kapasite farkına dayanmasın.
"""

import torch
import torch.nn as nn


class SadiaCNN(nn.Module):
    def __init__(self, n_features, n_classes=4, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(4), nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(dropout),
        )
        L = (n_features // 4) // 2
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * L, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):                    # x: (B, F)
        return self.head(self.features(x.unsqueeze(1)))


class DNN3(nn.Module):
    def __init__(self, n_features, n_classes=4, dropout=0.2, hidden=(256, 128, 64)):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DNNWindow(nn.Module):
    """DNN3 ile aynı gizli katmanlar; girdi = W çerçevelik pencerenin düzleştirilmiş hali (+ geçerlilik kanalı).
    Kısa geçmişin faydasının mimariden bağımsız olup olmadığını sınamak için (E08)."""

    def __init__(self, n_features, window, n_classes=4, dropout=0.2, hidden=(256, 128, 64)):
        super().__init__()
        self.net = DNN3(window * (n_features + 1), n_classes, dropout, hidden)

    def forward(self, xw, valid):            # xw: (B, W, F), valid: (B, W) bool
        v = valid.to(xw.dtype).unsqueeze(-1)
        return self.net(torch.cat([xw * v, v], dim=-1).flatten(1))


class LSTMNet(nn.Module):
    """Tek çerçevenin özellik listesini dizi gibi okur (Sadia'daki RNN-LSTM yaklaşımı)."""

    def __init__(self, n_features, n_classes=4, dropout=0.2, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        return self.head(h[-1])


class TemporalCNN(nn.Module):
    """Pencere (B, W, F) + geçerlilik maskesi (B, W) → son çerçevenin 4 sınıf logiti.
    Kanallar = özellikler (+1 geçerlilik kanalı), evrişim zaman ekseninde ve nedensel (sol dolgu).
    Genişleme 1, 2, 4 → alıcı alan 1 + 2·(1+2+4) = 15 çerçeve (W=16 ile uyumlu).
    Çıktı: son konumun temsili + geçerli konumların ortalaması → küçük sınıflandırıcı."""

    def __init__(self, n_features, window, n_classes=4, channels=96, dropout=0.2, dilations=(1, 2, 4)):
        super().__init__()
        self.window = window
        self.convs = nn.ModuleList()
        self.pads = []
        c_in = n_features + 1
        for d in dilations:
            self.convs.append(nn.Conv1d(c_in, channels, kernel_size=3, dilation=d))
            self.pads.append(2 * d)
            c_in = channels
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * channels, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, n_classes))

    def forward(self, xw, valid):            # xw: (B, W, F), valid: (B, W) bool
        v = valid.to(xw.dtype).unsqueeze(-1)
        h = torch.cat([xw * v, v], dim=-1).transpose(1, 2)        # (B, F+1, W)
        for conv, p in zip(self.convs, self.pads):
            h = self.drop(torch.relu(conv(nn.functional.pad(h, (p, 0)))))
            h = h * v.transpose(1, 2)                              # geçersiz konumları sıfırda tut
        last = h[:, :, -1]
        mean = h.sum(-1) / v.sum(1).clamp_min(1.0)
        return self.head(torch.cat([last, mean], dim=1))


class LSTMWindow(nn.Module):
    """Çerçeveleri ZAMAN içinde sırayla okuyan LSTM: her adım = bir çerçevenin özellikleri (+ geçerlilik kanalı).
    Pencere yalnızca geçmiş çerçevelerden (aynı segment); çıktı = son adımın (mevcut çerçevenin) gizli durumu.
    Gizli boyut 128 → ~86k parametre (TCN16 79k, tek çerçeve CNN 73k ile aynı düzey)."""

    def __init__(self, n_features, window, n_classes=4, dropout=0.2, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(n_features + 1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, xw, valid):            # xw: (B, W, F), valid: (B, W) bool
        v = valid.to(xw.dtype).unsqueeze(-1)
        out, _ = self.lstm(torch.cat([xw * v, v], dim=-1))
        return self.head(out[:, -1])


class ContextTransformer(nn.Module):
    """Pencere (B, W, F) → son çerçevenin 4 sınıf logiti. Pre-LN Transformer encoder,
    öğrenilen konum gömmesi, geçersiz (segment dışı) konumlar maskelenir."""

    def __init__(self, n_features, window, n_classes=4, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, xw, valid):            # xw: (B, W, F), valid: (B, W) bool
        h = self.inp(xw) + self.pos[:, : xw.shape[1]]
        h = self.enc(h, src_key_padding_mask=~valid)
        return self.head(self.norm(h[:, -1]))


def build_model(cfg, n_features):
    m = cfg["model"]
    t = m["type"]
    if t == "cnn":
        return SadiaCNN(n_features, dropout=m.get("dropout", 0.2))
    if t == "dnn3":
        return DNN3(n_features, dropout=m.get("dropout", 0.2))
    if t == "lstm":
        return LSTMNet(n_features, dropout=m.get("dropout", 0.2), hidden=m.get("hidden", 64))
    if t == "lstm_win":
        return LSTMWindow(n_features, m["window"], dropout=m.get("dropout", 0.2), hidden=m.get("hidden", 128))
    if t == "dnn_win":
        return DNNWindow(n_features, m["window"], dropout=m.get("dropout", 0.2))
    if t == "tcn":
        return TemporalCNN(n_features, m["window"], channels=m.get("channels", 96), dropout=m.get("dropout", 0.2))
    if t == "context":
        return ContextTransformer(n_features, m["window"], d_model=m.get("d_model", 64),
                                  n_heads=m.get("n_heads", 4), n_layers=m.get("n_layers", 2),
                                  dim_ff=m.get("dim_ff", 128), dropout=m.get("dropout", 0.1))
    raise ValueError(t)


def param_table(model):
    rows = [(n, tuple(p.shape), p.numel()) for n, p in model.named_parameters()]
    return rows, sum(r[2] for r in rows)
