"""Girdileri bozan senaryolar. Eğitim betiği ve arayüz aynı fonksiyonları kullanır."""

import numpy as np

TOHUM = 42
EKSIK_YAS = 29  # kayıp yaşın yerine yazılan değer, veri setindeki ortalamaya (29,7) yakın

SENARYOLAR = {
    'Age': 'Yaş: rastgele sapma',
    'Sex': 'Cinsiyet: değeri ters çevirme',
    'Pclass': 'Bilet sınıfı: rastgele değer',
    'Epsilon_Loss': 'Yaş bilgisinin kaybı (ε)',
    'All_Combined': 'Yaş, cinsiyet ve sınıf birlikte',
}


def _secilen_satirlar(n, oran):
    np.random.seed(TOHUM)
    return np.random.rand(n) < oran


def yas_sapmasi(X, oran):
    X = X.copy()
    if oran > 0:
        np.random.seed(TOHUM)
        X['Age'] = X['Age'] + oran * np.random.randn(len(X)) * X['Age']
    return X


def cinsiyet_ters(X, oran):
    X = X.copy()
    if oran > 0:
        m = _secilen_satirlar(len(X), oran)
        X.loc[m, 'Sex'] = 1 - X.loc[m, 'Sex']
    return X


def sinif_rastgele(X, oran):
    X = X.copy()
    if oran > 0:
        m = _secilen_satirlar(len(X), oran)
        X.loc[m, 'Pclass'] = np.random.choice([1, 2, 3], size=len(X))[m]
    return X


def yas_kaybi(X, oran):
    X = X.copy()
    if oran > 0:
        X.loc[_secilen_satirlar(len(X), oran), 'Age'] = np.nan
    return X


def boz(X, senaryo, oran):
    """Bozulmuş veriyi döndürür. Kayıp yaşlar NaN olarak kalır."""
    if senaryo == 'Age':
        return yas_sapmasi(X, oran)
    if senaryo == 'Sex':
        return cinsiyet_ters(X, oran)
    if senaryo == 'Pclass':
        return sinif_rastgele(X, oran)
    if senaryo == 'Epsilon_Loss':
        return yas_kaybi(X, oran)
    if senaryo == 'All_Combined':
        return sinif_rastgele(cinsiyet_ters(yas_sapmasi(X, oran), oran), oran)
    raise ValueError(f'Bilinmeyen senaryo: {senaryo}')


def model_girdisi(X):
    """Kayıp yaşları doldurur; model yalnızca bu haliyle çalışır."""
    return X.fillna({'Age': EKSIK_YAS})
