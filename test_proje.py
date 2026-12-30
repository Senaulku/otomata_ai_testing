"""Çalıştırma: python -m pytest -q"""

import numpy as np
import pytest

from gurultu import SENARYOLAR, boz
from model_egitim import egit, veri_oku
from otomat import Otomat


@pytest.fixture(scope='module')
def kurulum():
    model, X_test, y_test, ort = egit(*veri_oku(), tohum=42)
    return model, X_test, y_test, ort, Otomat(model)


def test_otomat_modelle_ayni_karari_verir(kurulum):
    model, X, _, ort, o = kurulum
    for s in SENARYOLAR:
        Z = boz(X, s, 0.7, 1).fillna({'Age': ort})
        otomat_karari = [int(o.kabul(o.yuru(r)[0])) for r in Z.to_dict('records')]
        assert otomat_karari == model.predict(Z).tolist()


def test_otomat_modelle_ayni_durumda_biter(kurulum):
    model, X, _, _, o = kurulum
    assert [o.yuru(r)[1][-1] for r in X.to_dict('records')] == model.apply(X).tolist()


def test_bicimsel_tanim(kurulum):
    o = kurulum[-1]
    assert len(o.Q) == 15 and o.F == [3, 11, 13]
    assert o.dil() == ['EEE', 'HEH', 'HHE']


@pytest.mark.parametrize('kelime', ['', 'E', 'EE', 'EEH', 'HEHE', 'EEEE', 'X'])
def test_dilde_olmayan_kelimeler_reddedilir(kurulum, kelime):
    assert not kurulum[-1].kabul(kelime)


@pytest.mark.parametrize('senaryo', SENARYOLAR)
def test_gurultu_sifirken_veri_degismez(kurulum, senaryo):
    X = kurulum[1]
    assert boz(X, senaryo, 0.0).equals(X)


@pytest.mark.parametrize('senaryo', SENARYOLAR)
def test_gurultu_asil_veriyi_bozmaz_ve_tekrarlanabilir(kurulum, senaryo):
    X = kurulum[1]
    kopya = X.copy()
    assert boz(X, senaryo, 0.5, 3).equals(boz(X, senaryo, 0.5, 3))
    assert X.equals(kopya)


def test_gurultu_sinirlari(kurulum):
    X = kurulum[1]
    assert (boz(X, 'Sex', 1.0)['Sex'] == 1 - X['Sex']).all()
    assert boz(X, 'Epsilon_Loss', 1.0)['Age'].isna().all()
    assert set(boz(X, 'Pclass', 1.0)['Pclass']) <= {1, 2, 3}
    assert (boz(X, 'Age', 1.0)['Age'] >= 0).all()


def test_temiz_dogruluk(kurulum):
    model, X, y, _, _ = kurulum
    assert np.isclose((model.predict(X) == y).mean(), 0.8045, atol=1e-3)
