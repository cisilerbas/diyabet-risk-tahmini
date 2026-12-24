"""Eğitilmiş modelle risk tahmini ve tahminin açıklanması."""
import pandas as pd

from .veri import SUTUNLAR


def risk(model, X):
    return model.predict_proba(X[SUTUNLAR].astype(float))[:, 1]


def etkiler(model, hasta, medyan):
    """Her değer tek tek tipik (medyan) değerle değiştirilir; riskin ne kadar
    oynadığı o değerin etkisidir. Neden-sonuç değil, modelin davranışını gösterir."""
    satirlar = [dict(hasta)]
    dolu = [s for s in SUTUNLAR if not pd.isna(hasta[s])]
    satirlar += [{**hasta, s: medyan[s]} for s in dolu]
    r = risk(model, pd.DataFrame(satirlar))
    return {s: float(r[0] - v) for s, v in zip(dolu, r[1:])}
