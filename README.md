# Diyabet Risk Tahmini

Ölçüm değerlerinden diyabet olasılığını tahmin eden, altı makine öğrenmesi algoritmasını karşılaştıran Python uygulaması.
Kaynak konu: Caner Erden, *Python ile Veri Madenciliği*, Bölüm 13.

> Eğitim amaçlıdır, tıbbi teşhis koymaz.

## Çalıştırma

- **VS Code:** Klasörü açın, Run and Debug bölümündeki yeşil düğmeye basın.
- **Mac:** Terminalde proje klasöründe `bash calistir.command` yazın.
- **Windows:** `calistir.bat` dosyasına çift tıklayın.

Uygulama `http://localhost:8502` adresinde açılır.

## Sonuçlar

Çapraz doğrulama (614 kişi, 3 kez tekrarlanan 5 kat):

| Algoritma | ROC AUC |
|---|---|
| Lojistik regresyon (seçilen) | 0,844 |
| Gradyan artırma | 0,838 |
| Rastgele orman | 0,837 |
| K en yakın komşu | 0,835 |
| Destek vektör makinesi | 0,833 |
| Karar ağacı | 0,793 |

İlk beş algoritmanın farkı küçüktür. Ayrılan 154 kişilik test verisinde seçilen model:
ROC AUC 0,810 (%95 güven aralığı 0,74-0,87), duyarlılık %81, özgüllük %68, doğruluk %73.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `diyabet/veri.py` | Veriyi okur, temizler, yüklenen hasta dosyalarını denetler |
| `diyabet/egitim.py` | Algoritmaları karşılaştırır, en iyisini ve eşiği seçer, kaydeder |
| `diyabet/tahmin.py` | Risk hesabı ve tahminin açıklaması |
| `uygulama.py` | Streamlit arayüzü |
| `test_proje.py` | Testler: `python test_proje.py` |
| `model/` | Eğitilmiş model ve ölçüm sonuçları |

Modeli yeniden eğitmek için: `python -m diyabet.egitim`

## Kitaptan farkı

Kitap eksik değerleri bütün verinin ortalamasıyla baştan doldurur ve üç özellik kullanır. Burada doldurma, bilgi sızıntısını
önlemek için her katta yalnızca eğitim kısmından hesaplanır ve sekiz özelliğin hepsi kullanılır.
