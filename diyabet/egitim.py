"""Algoritmaların karşılaştırılması ve en iyisinin eğitilmesi.

Çalıştırmak için:  python -m diyabet.egitim

Yöntem
  1. Verinin %20'si test için ayrılır ve seçim bitene kadar kullanılmaz.
  2. Her algoritmanın ayarları, eğitim verisinde çapraz doğrulama ile seçilir.
  3. Ortalama ROC AUC değeri en yüksek algoritma kazanır.
  4. Karar eşiği de yalnızca eğitim verisinden belirlenir.
  5. Kazanan model test verisinde bir kez ölçülür.
"""
import json

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .veri import KOK, SUTUNLAR, yukle

TOHUM = 42
HEDEF_DUYARLILIK = 0.80
MODEL_YOLU = KOK / "model" / "model.joblib"
SONUC_YOLU = KOK / "model" / "sonuclar.json"


def adaylar():
    """ad: (boru hattı, denenecek ayarlar). Doldurma ve ölçekleme boru hattının
    içindedir; böylece doğrulama verisinden eğitime bilgi sızmaz."""
    def boru(model):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    return {
        "Lojistik regresyon": (boru(LogisticRegression(max_iter=2000)),
                               {"logisticregression__alpha": [0.1, 1, 10, 100]}),
        "Karar ağacı": (boru(DecisionTreeClassifier(random_state=TOHUM)),
                        {"decisiontreeclassifier__max_depth": [3, 4, 5],
                         "decisiontreeclassifier__min_samples_leaf": [5, 15, 30]}),
        "Rastgele orman": (boru(RandomForestClassifier(300, random_state=TOHUM)),
                           {"randomforestclassifier__max_depth": [4, 8],
                            "randomforestclassifier__min_samples_leaf": [3, 10]}),
        "Gradyan artırma": (boru(GradientBoostingClassifier(random_state=TOHUM, subsample=0.8)),
                            {"gradientboostingclassifier__n_estimators": [60, 120],
                             "gradientboostingclassifier__learning_rate": [0.03, 0.08],
                             "gradientboostingclassifier__max_depth": [2, 3]}),
        "Destek vektör makinesi": (boru(CalibratedClassifierCV(SVC(), cv=3)),
                                   {"calibratedclassifiercv__estimator__C": [0.1, 1, 10]}),
        "K en yakın komşu": (boru(KNeighborsClassifier()),
                             {"kneighborsclassifier__n_neighbors": [11, 21, 35]}),
    }


def esik_sec(y, olasilik, hedef=HEDEF_DUYARLILIK):
    """Hastaların en az `hedef` kadarını yakalayan en yüksek eşik."""
    _, duyarlilik, esikler = roc_curve(y, olasilik, drop_intermediate=False)
    return float(esikler[np.argmax(duyarlilik >= hedef)])


def olcumler(y, olasilik, esik):
    y, t = np.asarray(y), np.asarray(olasilik) >= esik
    dp, yn = int((t & (y == 1)).sum()), int((~t & (y == 1)).sum())
    yp, dn = int((t & (y == 0)).sum()), int((~t & (y == 0)).sum())
    return {"dp": dp, "yn": yn, "yp": yp, "dn": dn,
            "dogruluk": (dp + dn) / len(y),
            "duyarlilik": dp / max(dp + yn, 1), "ozgulluk": dn / max(dn + yp, 1),
            "kesinlik": dp / max(dp + yp, 1)}


def guven_araligi(y, olasilik, tekrar=1000):
    """ROC AUC için %95 bootstrap güven aralığı."""
    y, olasilik, r = np.asarray(y), np.asarray(olasilik), np.random.default_rng(TOHUM)
    d = []
    while len(d) < tekrar:
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            d.append(roc_auc_score(y[i], olasilik[i]))
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def egit(bildir=print):
    X, y = yukle()
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=TOHUM)
    katlar = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=TOHUM)

    tablo, modeller = [], {}
    for isim, (boru, ayar) in adaylar().items():
        a = GridSearchCV(boru, ayar, scoring={"auc": "roc_auc", "dogruluk": "accuracy"},
                         refit="auc", cv=katlar, n_jobs=4).fit(Xe, ye)
        i, c = a.best_index_, a.cv_results_
        modeller[isim] = a.best_estimator_
        tablo.append({"model": isim, "auc": float(c["mean_test_auc"][i]),
                      "auc_ss": float(c["std_test_auc"][i]),
                      "dogruluk": float(c["mean_test_dogruluk"][i]),
                      "ayarlar": {k.split("__")[-1]: v for k, v in a.best_params_.items()}})
        bildir(f"{isim}: AUC {tablo[-1]['auc']:.3f}")
    tablo.sort(key=lambda s: -s["auc"])
    model = modeller[tablo[0]["model"]]

    # Eşik: eğitim verisinde, her örneğin modeli kendisini görmeden yaptığı tahminle
    ic = cross_val_predict(model, Xe, ye, method="predict_proba",
                           cv=StratifiedKFold(5, shuffle=True, random_state=TOHUM))[:, 1]
    esik = esik_sec(ye, ic)

    p = model.predict_proba(Xt)[:, 1]
    onem = permutation_importance(model, Xt, yt, scoring="roc_auc", n_repeats=30, random_state=TOHUM)
    sonuc = {
        "surum": sklearn.__version__, "secilen": tablo[0]["model"], "karsilastirma": tablo,
        "esik": esik, "egitim_n": len(ye), "test_n": len(yt),
        "test": {"auc": float(roc_auc_score(yt, p)), "auc_aralik": guven_araligi(yt, p),
                 "brier": float(brier_score_loss(yt, p)), "y": yt.tolist(), "olasilik": p.tolist()},
        "onem": dict(zip(SUTUNLAR, onem.importances_mean.tolist())),
        "medyan": Xe.median().to_dict(), "en_az": Xe.min().to_dict(), "en_cok": Xe.max().to_dict(),
    }
    MODEL_YOLU.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_YOLU)
    SONUC_YOLU.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return model, sonuc


def yukle_ya_da_egit():
    """Kayıtlı modeli açar; yoksa ya da scikit-learn sürümü değiştiyse yeniden eğitir."""
    if MODEL_YOLU.exists() and SONUC_YOLU.exists():
        sonuc = json.loads(SONUC_YOLU.read_text(encoding="utf-8"))
        if sonuc.get("surum") == sklearn.__version__:
            return joblib.load(MODEL_YOLU), sonuc
    return egit(bildir=lambda _: None)


if __name__ == "__main__":
    _, s = egit()
    o = olcumler(s["test"]["y"], s["test"]["olasilik"], s["esik"])
    print(f"\nSeçilen: {s['secilen']}, eşik {s['esik']:.3f}")
    print(f"Test AUC {s['test']['auc']:.3f} {s['test']['auc_aralik']}")
    print({k: round(v, 3) for k, v in o.items()})
