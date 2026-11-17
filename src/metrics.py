"""Değerlendirme ölçütleri (çerçeve bazında ve saldırı dilimi/epizot bazında)."""

import numpy as np

from common import CLASSES


def confusion(y, pred, k=4):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def frame_metrics(y, prob, classes=CLASSES):
    """y: gerçek etiket (N,), prob: 4 sınıf olasılığı (N, 4).
    Çok sınıflı ve ikili (saldırı/normal) ölçütleri döndürür."""
    prob = np.asarray(prob, dtype=np.float32)
    pred = prob.argmax(1)
    k = len(classes)
    cm = confusion(y, pred, k)
    n = cm.sum()
    out = {"accuracy": float(np.trace(cm) / n)}
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = n - tp - fp - fn
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[f"{c}_precision"] = float(p)
        out[f"{c}_recall"] = float(r)              # tespit oranı
        out[f"{c}_f1"] = float(f)
        out[f"{c}_far"] = float(fp / (fp + tn)) if fp + tn else 0.0   # yanlış alarm oranı
        out[f"{c}_support"] = int(cm[i, :].sum())
        f1s.append(f)
    out["macro_f1"] = float(np.mean(f1s))
    # ikili: saldırı olasılığı = 1 - P(normal)
    attack_true = y != 0
    attack_pred = (1.0 - prob[:, 0]) > 0.5
    tp = int((attack_true & attack_pred).sum())
    fn = int((attack_true & ~attack_pred).sum())
    fp = int((~attack_true & attack_pred).sum())
    tn = int((~attack_true & ~attack_pred).sum())
    out["binary_detection_rate"] = tp / (tp + fn) if tp + fn else 0.0
    out["binary_far"] = fp / (fp + tn) if fp + tn else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    r = out["binary_detection_rate"]
    out["binary_f1"] = 2 * p * r / (p + r) if p + r else 0.0
    out["confusion"] = cm.tolist()
    return out


def slice_metrics(y, pred, segment, episode, time_epoch, classes=CLASSES):
    """Her (segment, sınıf, epizot) saldırı dilimi için: çerçeve sayısı, yakalanan oran,
    fark edildi mi, ilk doğru alarma kadar gecikme (çerçeve ve ms).
    Gecikme, o dilimdeki ilk saldırı çerçevesinden itibaren sayılır."""
    rows = []
    for c in range(1, len(classes)):
        m_c = y == c
        if not m_c.any():
            continue
        keys = np.unique(np.stack([segment[m_c], episode[m_c]], 1), axis=0)
        for seg, ep in keys:
            idx = np.flatnonzero(m_c & (segment == seg) & (episode == ep))
            hit = pred[idx] == c
            any_alarm = pred[idx] != 0          # türü yanlış da olsa saldırı alarmı
            first = int(np.argmax(hit)) if hit.any() else None
            rows.append({
                "class": classes[c], "segment": int(seg), "episode": int(ep),
                "frames": int(len(idx)),
                "recall": float(hit.mean()),
                "attack_alarm_rate": float(any_alarm.mean()),
                "detected": bool(hit.any()),
                "delay_frames": first,
                "delay_ms": float((time_epoch[idx[first]] - time_epoch[idx[0]]) * 1000) if first is not None else None,
            })
    return rows
