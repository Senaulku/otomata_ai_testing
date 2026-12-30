"""Karar ağacını eğitir, gürültü testlerini tekrarlı olarak yapar ve sonuçları kaydeder."""

import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from gurultu import SENARYOLAR, boz
from otomat import Otomat

ORANLAR = [round(0.1 * i, 1) for i in range(11)]
TEKRAR = 200      # her ayar için rastgele çekiliş sayısı
BOLUNME = 100     # farklı eğitim/test bölünmesi sayısı
BOYUTLAR = [50, 100, 200, 350, 500, 712]  # veri yeterli mi: kullanılan eğitim yolcusu sayısı


def veri_oku():
    df = pd.read_csv('train.csv')[['Survived', 'Pclass', 'Sex', 'Age']]
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Pclass'] = df['Pclass'].astype(int)
    return df[['Pclass', 'Sex', 'Age']], df['Survived']


def egit(X, y, tohum, boyut=None):
    """Veriyi böler ve ağacı eğitir. Ortalama yaş yalnızca eğitim bölümünden hesaplanır."""
    X_eg, X_te, y_eg, y_te = train_test_split(X, y, test_size=0.2, random_state=tohum)
    X_eg, y_eg = X_eg.iloc[:boyut], y_eg.iloc[:boyut]
    ort_yas = float(X_eg['Age'].mean())
    X_eg, X_te = X_eg.fillna({'Age': ort_yas}), X_te.fillna({'Age': ort_yas})
    model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_eg, y_eg)
    return model, X_te, y_te, ort_yas


def main():
    X, y = veri_oku()
    model, X_test, y_test, ort_yas = egit(X, y, tohum=42)
    otomat = Otomat(model)
    print(f"Model eğitildi. Kabul durumları: {otomat.F}, dil: {otomat.dil()}")

    karar0, durum0 = model.predict(X_test), model.apply(X_test)
    satirlar = []
    for s in SENARYOLAR:
        for oran in ORANLAR:
            olcum = []
            for t in range(TEKRAR):
                Z = boz(X_test, s, oran, t).fillna({'Age': ort_yas})
                karar = model.predict(Z)
                olcum.append(((karar == y_test).mean(), (model.apply(Z) != durum0).sum(),
                              (karar != karar0).sum()))
            d, durum, degisen = np.array(olcum).T
            satirlar.append({'senaryo': s, 'oran': oran, 'dogruluk': d.mean(),
                             'alt': np.percentile(d, 5), 'ust': np.percentile(d, 95),
                             'baska_durum': durum.mean(), 'karar_degisen': degisen.mean()})
        print(f"  {SENARYOLAR[s]} tamam")
    sonuc = pd.DataFrame(satirlar)

    # Bulgular bu eğitim/test bölünmesine mi özgü?
    bolunme = []
    for t in range(BOLUNME):
        m, X_te, y_te, ort = egit(X, y, tohum=t)
        r = {'temiz': (m.predict(X_te) == y_te).mean()}
        for s in SENARYOLAR:
            r[s] = (m.predict(boz(X_te, s, 0.5, t).fillna({'Age': ort})) == y_te).mean()
        bolunme.append(r)
    bolunme = pd.DataFrame(bolunme)

    # Daha çok veri doğruluğu artırır mı?
    ogrenme = {}
    for b in BOYUTLAR:
        d = [egit(X, y, t, b)[:3] for t in range(BOLUNME)]
        ogrenme[b] = float(np.mean([(m.predict(X_te) == y_te).mean() for m, X_te, y_te in d]))
        print(f"  {b} eğitim yolcusu: doğruluk %{100 * ogrenme[b]:.1f}")

    sonuc.round(4).to_csv('sonuclar.csv', index=False)
    with open('model_artifacts.pkl', 'wb') as f:
        pickle.dump({'model': model, 'X_test': X_test, 'y_test': y_test, 'ort_yas': ort_yas,
                     'sonuc': sonuc, 'bolunme': bolunme, 'ogrenme': ogrenme, 'tekrar': TEKRAR}, f)
    print("Kaydedildi: model_artifacts.pkl, sonuclar.csv")


if __name__ == '__main__':
    main()
