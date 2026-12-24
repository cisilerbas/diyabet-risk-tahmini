"""Çalıştırmak için:  python test_proje.py"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from diyabet.egitim import TOHUM, esik_sec, olcumler, yukle_ya_da_egit
from diyabet.tahmin import etkiler, risk
from diyabet.veri import SUTUNLAR, hasta_dosyasi_oku, yukle

DUSUK = dict(gebelik=1, glikoz=90, tansiyon=66, deri_kalinligi=20, insulin=60, vki=22.0, soygecmis=0.2, yas=23)
YUKSEK = dict(gebelik=7, glikoz=185, tansiyon=88, deri_kalinligi=38, insulin=250, vki=41.0, soygecmis=1.0, yas=52)


def test_veri_kitaptaki_gibi():
    X, y = yukle()
    assert len(X) == 768 and (y == 0).sum() == 500
    assert X["glikoz"].isna().sum() == 5 and X["insulin"].isna().sum() == 374
    assert X["gebelik"].isna().sum() == 0 and (X["gebelik"] == 0).sum() == 111


def test_olcumler_ve_esik():
    y, p = [0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9]
    o = olcumler(y, p, 0.5)
    assert (o["dp"], o["yn"], o["yp"], o["dn"]) == (1, 1, 1, 1)
    assert esik_sec(y, np.array(p), 1.0) == 0.4 and esik_sec(y, np.array(p), 0.5) == 0.9


def test_kayitli_sonuc_modelle_ayni():
    model, s = yukle_ya_da_egit()
    X, y = yukle()
    _, Xt, _, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=TOHUM)
    p = risk(model, Xt)
    assert np.allclose(p, s["test"]["olasilik"]) and np.isclose(roc_auc_score(yt, p), s["test"]["auc"])
    assert s["test"]["auc"] > 0.75
    assert s["secilen"] == max(s["karsilastirma"], key=lambda k: k["auc"])["model"]


def test_tahmin_mantikli():
    model, s = yukle_ya_da_egit()
    a, b = risk(model, pd.DataFrame([DUSUK, YUKSEK]))
    assert a < s["esik"] < b
    bos = {c: float("nan") for c in SUTUNLAR}
    assert np.isfinite(risk(model, pd.DataFrame([bos]))).all()
    e = etkiler(model, {**YUKSEK, "insulin": float("nan")}, s["medyan"])
    assert "insulin" not in e and max(e, key=e.get) == "glikoz"


def test_dosya_okuma():
    bas = ";".join(SUTUNLAR)
    h = hasta_dosyasi_oku((bas + "\n1;90;0;;;22,5;0,2;23\n").encode("utf-8-sig"), "a.csv")
    assert h.loc[0, "vki"] == 22.5 and h.loc[0, ["tansiyon", "insulin"]].isna().all()
    for kotu in ("yas;glikoz\n1;2\n", bas + "\n1;abc;70;;;22;0,2;23\n", bas + "\n1;-5;70;;;22;0,2;23\n", bas + "\n"):
        try:
            hasta_dosyasi_oku(kotu.encode(), "a.csv")
        except ValueError:
            continue
        raise AssertionError("hatalı dosya kabul edildi: " + kotu)


def test_arayuz():
    a = AppTest.from_file("uygulama.py", default_timeout=90).run()
    assert not a.exception
    risk_metni = lambda: a.metric[0].value
    for ornek, uyari in ((1, False), (3, True)):
        secenekler = a.selectbox(key="ornek").options
        a.selectbox(key="ornek").select(secenekler[ornek]).run()
        assert not a.exception and bool(a.error) == uyari, (ornek, risk_metni())
    a.selectbox(key="ornek").select(secenekler[0]).run()       # boş form
    assert not a.exception and any("glikoz" in i.value for i in a.info)
    a.number_input(key="g-glikoz").set_value(150).run()        # yalnızca glikoz
    assert not a.exception and risk_metni().startswith("%")
    a.slider[0].set_value(95).run()
    assert not a.exception


def test_toplu_tahmin_arayuzu():
    a = AppTest.from_file("uygulama.py", default_timeout=90).run()
    ham = (";".join(SUTUNLAR) + "\n1;90;66;20;60;22,0;0,2;23\n7;185;88;;;41,0;1,0;52\n").encode("utf-8-sig")
    a.file_uploader[0].upload("h.csv", ham, "text/csv").run()
    assert not a.exception
    m = {k.label: k.value for k in a.metric}
    assert m["Kişi sayısı"] == "2" and m["Eşiğin üstünde"] == "1"
    a.file_uploader[0].set_value(("h.csv", b"a;b\n1;2\n", "text/csv")).run()
    assert not a.exception and any("okunamadı" in e.value for e in a.error)


if __name__ == "__main__":
    for isim, f in list(globals().items()):
        if isim.startswith("test_"):
            f()
            print("geçti:", isim)
