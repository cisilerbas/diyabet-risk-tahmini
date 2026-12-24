"""Veri setinin okunması ve temizlenmesi."""
import io
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
HEDEF = "diyabet"

# sütun: (ekrandaki ad, birim, açıklama)
OZELLIKLER = {
    "gebelik": ("Gebelik sayısı", "", "Toplam gebelik sayısı"),
    "glikoz": ("Glikoz", "mg/dL", "Şeker yükleme testinde 2. saatteki plazma glikozu"),
    "tansiyon": ("Küçük tansiyon", "mmHg", "Diyastolik kan basıncı"),
    "deri_kalinligi": ("Deri kalınlığı", "mm", "Üst kolun arkasındaki deri kıvrımı"),
    "insulin": ("İnsülin", "µU/mL", "Şeker yükleme testinde 2. saatteki serum insülini"),
    "vki": ("Vücut kitle indeksi", "kg/m²", "Kilo (kg) / boyun karesi (m²)"),
    "soygecmis": ("Soygeçmiş puanı", "", "Ailedeki diyabet öyküsünden hesaplanan puan (veri setinde 0,08-2,42)"),
    "yas": ("Yaş", "yıl", "Yaş"),
}
SUTUNLAR = list(OZELLIKLER)
# Bu ölçümler sıfır olamaz; veri setinde 0, "ölçülmedi" anlamına gelir.
SIFIR_OLAMAZ = ["glikoz", "tansiyon", "deri_kalinligi", "insulin", "vki"]


def ad(sutun):
    return OZELLIKLER[sutun][0]


def sifirlari_eksik_yap(X):
    X = X.copy()
    X[SIFIR_OLAMAZ] = X[SIFIR_OLAMAZ].replace(0, np.nan)
    return X


def yukle():
    """(X, y) döndürür. Eksikler NaN bırakılır; doldurma model içinde yapılır."""
    df = pd.read_csv(KOK / "veri" / "diyabet.csv")
    return sifirlari_eksik_yap(df[SUTUNLAR].astype(float)), df[HEDEF].astype(int)


def hasta_dosyasi_oku(ham, dosya_adi):
    """Kullanıcının CSV/Excel dosyasını modelin beklediği tabloya çevirir."""
    if dosya_adi.lower().endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(ham))
    else:
        try:
            metin = ham.decode("utf-8-sig")
        except UnicodeDecodeError:
            metin = ham.decode("cp1254")
        ilk = metin.split("\n", 1)[0]
        df = pd.read_csv(io.StringIO(metin), sep=max(";\t,", key=ilk.count), dtype=str)
    df.columns = [str(s).strip().lower() for s in df.columns]
    if not df.columns.is_unique:
        raise ValueError("aynı ada sahip sütunlar var")
    eksik = [s for s in SUTUNLAR if s not in df.columns]
    if eksik:
        raise ValueError("şu sütunlar yok: " + ", ".join(eksik))
    if df.empty:
        raise ValueError("dosyada hasta satırı yok")
    sonuc = pd.DataFrame(index=df.index)
    for s in SUTUNLAR:
        metin = df[s].astype("string").str.strip().str.replace(",", ".", regex=False)
        sayi = pd.to_numeric(metin, errors="coerce").astype(float)
        bozuk = metin.notna() & (metin != "") & sayi.isna()
        if bozuk.any():
            raise ValueError(f"'{s}' sütununda sayı olmayan değer var: {metin[bozuk].iloc[0]}")
        if (sayi < 0).any() or np.isinf(sayi).any():
            raise ValueError(f"'{s}' sütununda geçersiz değer var")
        sonuc[s] = sayi
    return sifirlari_eksik_yap(sonuc).reset_index(drop=True)
