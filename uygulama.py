"""Diyabet Risk Tahmini - Streamlit arayüzü.   Çalıştır:  streamlit run uygulama.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from diyabet.egitim import HEDEF_DUYARLILIK, olcumler, yukle_ya_da_egit
from diyabet.tahmin import etkiler, risk
from diyabet.veri import OZELLIKLER, SUTUNLAR, ad, hasta_dosyasi_oku, yukle

st.set_page_config("Diyabet Risk Tahmini", "🩺", layout="wide")
MAVI, TURUNCU, GRI, MUREKKEP, IZGARA = "#257de0", "#f47230", "#b7c3d1", "#17212e", "#e4eaf1"
AYAR = {"displayModeBar": False}
TAM = {"gebelik", "glikoz", "tansiyon", "deri_kalinligi", "insulin", "yas"}
UST_SINIR = {"gebelik": 25, "glikoz": 600, "tansiyon": 200, "deri_kalinligi": 120,
             "insulin": 1500, "vki": 90, "soygecmis": 3, "yas": 110}
ORNEKLER = {
    "Boş form": {},
    "Örnek 1: genç, değerler normal": dict(gebelik=1, glikoz=92, tansiyon=66, vki=23.5, soygecmis=0.25, yas=24),
    "Örnek 2: orta yaş, sınırda": dict(gebelik=3, glikoz=126, tansiyon=76, vki=31.0, soygecmis=0.40, yas=38),
    "Örnek 3: yüksek glikoz ve VKİ": dict(gebelik=6, glikoz=172, tansiyon=84, vki=38.5, soygecmis=0.70, yas=51),
}


def tr(x, b=2):
    return f"{x:.{b}f}".replace(".", ",")


def yuzde(x):
    return f"%{100 * x:.0f}"


def grafik(fig, yukseklik, **k):
    fig.update_layout(height=yukseklik, margin=dict(l=8, r=8, t=8, b=8), separators=",.",
                      font=dict(size=14, color=MUREKKEP), plot_bgcolor="#fff", paper_bgcolor="#fff", **k)
    fig.update_xaxes(gridcolor=IZGARA, zerolinecolor=GRI)
    fig.update_yaxes(gridcolor=IZGARA, zerolinecolor=GRI)
    st.plotly_chart(fig, width="stretch", config=AYAR)


@st.cache_resource(show_spinner="Modeller eğitiliyor, yaklaşık yarım dakika sürer…")
def model_getir():
    return yukle_ya_da_egit()


@st.cache_data
def veri_getir():
    return yukle()


model, s = model_getir()
esik = s["esik"]

st.title("Diyabet Risk Tahmini")
st.write(f"Ölçüm değerlerinden diyabet olasılığını tahmin eder. Altı algoritma karşılaştırıldı, "
         f"en başarılısı kullanılıyor: **{s['secilen'].lower()}**.")
st.warning("Bu uygulama eğitim amaçlıdır, tıbbi teşhis koymaz. Sağlığınızla ilgili kararlar için doktora başvurun.",
           icon=":material/info:")
s_risk, s_toplu, s_model, s_veri, s_yontem = st.tabs(
    ["Risk hesapla", "Toplu tahmin", "Model başarımı", "Veri", "Yöntem"])

# ---------------------------------------------------------------- risk hesapla
with s_risk:
    sol, sag = st.columns([5, 6], gap="large")
    with sol:
        st.subheader("Ölçümler")

        def ornegi_doldur():
            for c in SUTUNLAR:
                v = ORNEKLER[st.session_state.ornek].get(c)
                st.session_state[f"g-{c}"] = v if v is None or c in TAM else float(v)

        if "ornek" not in st.session_state:
            st.session_state.ornek = list(ORNEKLER)[2]
            ornegi_doldur()
        st.selectbox("Hazır örnek", ORNEKLER, key="ornek", on_change=ornegi_doldur)
        st.caption("Bilmediğiniz ölçümü boş bırakın. Yerine eğitim verisinin ortanca değeri kullanılır.")
        hasta, alanlar = {}, st.columns(2)
        for i, (c, (isim, birim, aciklama)) in enumerate(OZELLIKLER.items()):
            alt = 0 if c in ("gebelik", "soygecmis") else 1
            tam = c in TAM
            with alanlar[i % 2]:
                hasta[c] = st.number_input(
                    f"{isim} ({birim})" if birim else isim, key=f"g-{c}", help=aciklama, placeholder="Bilinmiyor",
                    min_value=alt if tam else float(alt), max_value=UST_SINIR[c] if tam else float(UST_SINIR[c]),
                    step=1 if tam else (0.1 if c == "vki" else 0.01), format="%d" if tam else
                    ("%.1f" if c == "vki" else "%.2f"))
        hasta = {c: float("nan") if v is None else float(v) for c, v in hasta.items()}

    with sag:
        st.subheader("Sonuç")
        eksik = [c for c in SUTUNLAR if pd.isna(hasta[c])]
        if pd.isna(hasta["glikoz"]):
            st.info("Sonuç için en azından glikoz değerini girin. Tahminde en çok ağırlığı olan ölçüm odur.")
        else:
            r = float(risk(model, pd.DataFrame([hasta]))[0])
            yuksek = r >= esik
            st.metric("Tahmin edilen diyabet olasılığı", yuzde(r))
            renk = TURUNCU if yuksek else MAVI
            st.html(f'<div style="position:relative;height:14px;border-radius:7px;background:#e4eaf1;margin:2px 0 34px">'
                    f'<div style="width:{100 * r:.1f}%;height:100%;border-radius:7px;background:{renk}"></div>'
                    f'<div style="position:absolute;left:{100 * esik:.1f}%;top:-4px;height:22px;width:2px;background:{MUREKKEP}"></div>'
                    f'<div style="position:absolute;left:{100 * esik:.1f}%;top:20px;transform:translateX(-50%);'
                    f'font-size:13px;white-space:nowrap">eşik {yuzde(esik)}</div></div>')
            if yuksek:
                st.error(f"**Eşiğin üstünde.** Model bu kişiyi riskli grupta sayıyor. "
                         f"Eşik, hastaların en az {yuzde(HEDEF_DUYARLILIK)} kadarını yakalamak için düşük tutuldu.",
                         icon=":material/warning:")
            else:
                st.success("**Eşiğin altında.** Model bu kişiyi riskli grupta saymıyor. "
                           "Bu sonuç hastalık olmadığı anlamına gelmez.", icon=":material/check_circle:")
            disarida = [ad(c) for c in SUTUNLAR if c not in eksik
                        and not s["en_az"][c] <= hasta[c] <= s["en_cok"][c]]
            if disarida:
                st.info("Eğitim verisinde görülmemiş kadar uç değer: " + ", ".join(disarida)
                        + ". Bu tahmine daha az güvenin.")

            e = etkiler(model, hasta, s["medyan"])
            t = pd.Series(e).sort_values(key=abs)
            st.markdown("**Hangi değer riski ne kadar değiştiriyor?**")
            fig = go.Figure(go.Bar(
                x=t.values * 100, y=[ad(c) for c in t.index], orientation="h", width=0.6,
                marker=dict(color=[TURUNCU if v > 0 else MAVI for v in t], cornerradius=4),
                text=["0" if abs(v) < 0.0005 else f"{v * 100:+.1f}".replace(".", ",") for v in t], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:+.1f} puan<extra></extra>"))
            m = max(abs(t).max() * 130, 1)
            fig.update_xaxes(range=[-m, m], visible=False)
            fig.update_yaxes(ticksuffix="  ", showgrid=False)
            fig.add_vline(x=0, line_color=GRI, line_width=1)
            grafik(fig, 50 + 34 * len(t))
            st.caption("Turuncu riski artırır, mavi azaltır (yüzde puan). Her değer tek tek ortanca değerle "
                       "değiştirilerek hesaplandı. Neden-sonuç ilişkisi göstermez.")
            if eksik:
                st.caption("Boş bırakılanlar: " + ", ".join(ad(c) for c in eksik) + ".")

# ---------------------------------------------------------------- toplu tahmin
with s_toplu:
    st.write("Birden çok kişinin ölçümlerini CSV ya da Excel dosyasıyla yükleyin. "
             "Bilinmeyen ölçümleri boş bırakabilirsiniz.")
    sablon = pd.DataFrame([{c: o.get(c) for c in SUTUNLAR} for o in list(ORNEKLER.values())[1:]])
    st.download_button("Örnek dosyayı indir", sablon.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "hasta_sablonu.csv", "text/csv")
    dosya = st.file_uploader("Hasta dosyası", ["csv", "xlsx"])
    if dosya:
        try:
            h = hasta_dosyasi_oku(dosya.getvalue(), dosya.name)
        except Exception as hata:
            st.error(f"Dosya okunamadı: {hata}. Örnek dosyadaki sütun adlarını kullanın.")
        else:
            r = risk(model, h)
            sonuc = h.copy()
            sonuc.insert(0, "satir", range(1, len(h) + 1))
            sonuc["risk_yuzde"] = (100 * r).round(1)
            sonuc["sonuc"] = ["eşiğin üstünde" if v >= esik else "eşiğin altında" for v in r]
            a, b = st.columns(2)
            a.metric("Kişi sayısı", len(h))
            b.metric("Eşiğin üstünde", int((r >= esik).sum()))
            if h["glikoz"].isna().any():
                st.info(f"{int(h['glikoz'].isna().sum())} satırda glikoz yok. O satırların tahmini çok daha zayıftır.")
            st.dataframe(sonuc.rename(columns={**{c: ad(c) for c in SUTUNLAR}, "satir": "Satır", "sonuc": "Sonuç",
                                               "risk_yuzde": "Risk (%)"}), hide_index=True, width="stretch")
            st.download_button("Sonuçları indir", sonuc.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                               "risk_sonuclari.csv", "text/csv")

# ---------------------------------------------------------------- model başarımı
with s_model:
    st.subheader("Algoritmaların karşılaştırılması")
    k = pd.DataFrame(s["karsilastirma"])
    sol, sag = st.columns([3, 2], gap="large")
    with sol:
        t = k[::-1]
        fig = go.Figure(go.Scatter(
            x=t["auc"], y=t["model"], mode="markers",
            marker=dict(size=13, color=[MAVI if m == s["secilen"] else GRI for m in t["model"]]),
            error_x=dict(type="data", array=t["auc_ss"], color=GRI, thickness=2, width=0),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="ROC AUC (çapraz doğrulama ortalaması ± standart sapma)", tickformat=".2f")
        fig.update_yaxes(ticksuffix="  ", showgrid=False)
        grafik(fig, 330)
    with sag:
        st.dataframe(pd.DataFrame({"Algoritma": k["model"], "ROC AUC": k["auc"].map(lambda v: tr(v, 3)),
                                   "Doğruluk": k["dogruluk"].map(yuzde)}), hide_index=True, width="stretch")
        st.caption("ROC AUC, rastgele seçilen bir hastaya sağlıklı birinden daha yüksek risk verilme olasılığıdır. "
                   "0,5 yazı tura, 1 kusursuz demektir. Çizgiler çakışıyorsa aradaki fark belirgin değildir.")

    st.subheader("Seçilen modelin test sonucu")
    te = s["test"]
    st.write(f"Model, seçim sırasında hiç kullanılmayan {s['test_n']} kişide denendi. ROC AUC **{tr(te['auc'], 3)}** "
             f"(%95 güven aralığı {tr(te['auc_aralik'][0])} ile {tr(te['auc_aralik'][1])}).")
    e2 = st.slider("Karar eşiği (%)", 5, 95, round(100 * esik),
                   help="Yalnızca bu sekmedeki sayıları değiştirir. Uygulamanın kullandığı eşik sabit kalır.") / 100
    # Kaydırıcı uygulamanın eşiğindeyken yuvarlanmamış değer kullanılır.
    o = olcumler(te["y"], te["olasilik"], esik if round(100 * esik) == round(100 * e2) else e2)
    for kutu, (isim, anahtar, yardim) in zip(st.columns(4), [
            ("Duyarlılık", "duyarlilik", "Hastaların ne kadarı yakalandı"),
            ("Özgüllük", "ozgulluk", "Sağlıklıların ne kadarı doğru ayrıldı"),
            ("Kesinlik", "kesinlik", "Riskli denilenlerin ne kadarı gerçekten hasta"),
            ("Doğruluk", "dogruluk", "Bütün kararların ne kadarı doğru")]):
        kutu.metric(isim, yuzde(o[anahtar]), help=yardim)
    st.write(f"{o['dp'] + o['yn']} hastanın {o['dp']} tanesi yakalandı, {o['yn']} tanesi kaçırıldı. "
             f"{o['dn'] + o['yp']} sağlıklı kişinin {o['yp']} tanesine yanlış alarm verildi.")
    sol, sag = st.columns(2, gap="large")
    with sol:
        st.markdown("**ROC eğrisi**")
        yp, dp, _ = roc_curve(te["y"], te["olasilik"])
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRI, width=1, dash="dot"), hoverinfo="skip")
        fig.add_scatter(x=yp, y=dp, mode="lines", line=dict(color=MAVI, width=2),
                        hovertemplate="Yanlış alarm %{x:.0%}<br>Duyarlılık %{y:.0%}<extra></extra>")
        fig.add_scatter(x=[1 - o["ozgulluk"]], y=[o["duyarlilik"]], mode="markers+text", text=["seçili eşik"],
                        textposition="bottom right", marker=dict(size=12, color=TURUNCU, line=dict(color="#fff", width=2)),
                        hovertemplate="Seçili eşik<extra></extra>")
        fig.update_xaxes(title="Yanlış alarm oranı", tickformat=".0%", range=[-0.02, 1.02])
        fig.update_yaxes(title="Duyarlılık", tickformat=".0%", range=[-0.02, 1.04])
        grafik(fig, 360, showlegend=False)
    with sag:
        st.markdown("**Modelin en çok yararlandığı ölçümler**")
        t = pd.Series(s["onem"]).sort_values()
        fig = go.Figure(go.Bar(x=t.values, y=[ad(c) for c in t.index], orientation="h", width=0.6,
                               marker=dict(color=MAVI, cornerradius=4),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Karıştırılınca AUC'deki düşüş", tickformat=".2f")
        fig.update_yaxes(ticksuffix="  ", showgrid=False)
        grafik(fig, 360)

# ---------------------------------------------------------------- veri
with s_veri:
    X, y = veri_getir()
    st.write(f"Pima Indians Diabetes veri seti: {len(y)} kişi, {int(y.sum())} tanesi diyabetli ({yuzde(y.mean())}). "
             "Hepsi 21 yaş ve üstü Pima yerlisi kadın.")
    c = st.selectbox("İncelenecek ölçüm", SUTUNLAR, index=1, format_func=ad)
    fig = go.Figure()
    adim = (X[c].max() - X[c].min()) / 25
    for deger, isim, renk in ((0, "Diyabet yok", MAVI), (1, "Diyabet var", TURUNCU)):
        fig.add_histogram(x=X.loc[y == deger, c], name=isim, histnorm="percent", opacity=0.6,
                          marker=dict(color=renk, line=dict(color="#fff", width=1)),
                          xbins=dict(start=X[c].min(), end=X[c].max() + adim, size=adim),
                          hovertemplate="%{x}: grubun %{y:.1f}%<extra>" + isim + "</extra>")
    fig.update_xaxes(title=ad(c) + (f" ({OZELLIKLER[c][1]})" if OZELLIKLER[c][1] else ""), showgrid=False)
    fig.update_yaxes(title="Grup içindeki yüzde")
    grafik(fig, 360, barmode="overlay", legend=dict(orientation="h", y=1.12, x=0))
    st.dataframe(pd.DataFrame({
        "Ölçüm": [ad(c) for c in SUTUNLAR], "Eksik": X.isna().sum().values,
        "Ortanca, diyabet yok": [tr(v) for v in X[y == 0].median()],
        "Ortanca, diyabet var": [tr(v) for v in X[y == 1].median()]}), hide_index=True, width="stretch")

# ---------------------------------------------------------------- yöntem
with s_yontem:
    st.markdown(f"""
**1. Temizlik.** Glikoz, tansiyon, deri kalınlığı, insülin ve VKİ sıfır olamaz. Bu sütunlardaki sıfırlar "ölçülmedi" sayıldı.
İnsülin değerlerinin neredeyse yarısı bu yüzden eksik.

**2. Ayırma.** Verinin %20'si ({s['test_n']} kişi) test için ayrıldı ve model seçilene kadar kullanılmadı.

**3. Karşılaştırma.** Altı algoritma, {s['egitim_n']} kişilik eğitim verisinde 3 kez tekrarlanan 5 katlı çapraz doğrulama ile
denendi. Her birinin birkaç farklı ayarı sınandı. Eksikleri doldurma ve ölçekleme her katta yeniden hesaplandı, böylece
doğrulama verisinden eğitime bilgi sızmadı.

**4. Eşik.** Hasta birini kaçırmak, sağlıklı birine yanlış alarm vermekten daha ciddi sayıldı. Eşik, eğitim verisinde
hastaların en az {yuzde(HEDEF_DUYARLILIK)} kadarını yakalayacak şekilde {yuzde(esik)} seçildi.

**5. Test.** Seçilen model ayrılan veride bir kez ölçüldü.

**Sınırlar**
- Veri tek bir topluluktan ve yalnızca kadınlardan geliyor. Erkeklerde ve başka topluluklarda sonuç güvenilir değildir.
- 768 kişi az bir sayıdır, bu yüzden test sonucunun güven aralığı geniştir.
- Model ilişkileri öğrenir, nedenleri göstermez.

**Kaynaklar.** Caner Erden, *Python ile Veri Madenciliği*, Bölüm 13. Veri: Smith ve ark. (1988), Pima Indians Diabetes Database.
""")
