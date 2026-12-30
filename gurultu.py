"""Girdileri bozan senaryolar. Eğitim betiği ve arayüz aynı fonksiyonları kullanır."""

import numpy as np

SENARYOLAR = {
    'Age': 'Yaş sapması',
    'Sex': 'Cinsiyet hatası',
    'Pclass': 'Bilet sınıfı hatası',
    'Epsilon_Loss': 'Yaş bilgisinin kaybı',
    'All_Combined': 'Üçü birlikte',
}


def yas_sapmasi(X, oran, rng):
    """Yaşa, oranla büyüyen rastgele bir sapma ekler. Yaş sıfırın altına inmez."""
    X = X.copy()
    X['Age'] = (X['Age'] * (1 + oran * rng.standard_normal(len(X)))).clip(lower=0)
    return X


def cinsiyet_hatasi(X, oran, rng):
    """Seçilen yolcularda cinsiyeti ters çevirir."""
    X = X.copy()
    m = rng.random(len(X)) < oran
    X.loc[m, 'Sex'] = 1 - X.loc[m, 'Sex']
    return X


def sinif_hatasi(X, oran, rng):
    """Seçilen yolculara 1, 2 veya 3. sınıfı rastgele atar."""
    X = X.copy()
    m = rng.random(len(X)) < oran
    X.loc[m, 'Pclass'] = rng.integers(1, 4, size=int(m.sum()))
    return X


def yas_kaybi(X, oran, rng):
    """Seçilen yolcuların yaşını siler."""
    X = X.copy()
    X.loc[rng.random(len(X)) < oran, 'Age'] = np.nan
    return X


def boz(X, senaryo, oran, tohum=0):
    """Bozulmuş veriyi döndürür. Kayıp yaşlar NaN olarak kalır."""
    rng = np.random.default_rng(tohum)
    if oran == 0:
        return X.copy()
    if senaryo == 'All_Combined':
        return sinif_hatasi(cinsiyet_hatasi(yas_sapmasi(X, oran, rng), oran, rng), oran, rng)
    return {'Age': yas_sapmasi, 'Sex': cinsiyet_hatasi,
            'Pclass': sinif_hatasi, 'Epsilon_Loss': yas_kaybi}[senaryo](X, oran, rng)
