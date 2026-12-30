"""Eğitilmiş karar ağacını sonlu otomata çevirir.

Durumlar ağacın düğümleri, alfabe {E, H} yani sorulara verilen evet/hayır cevaplarıdır.
Üç harften uzun ya da eksik kelimeler reddedilir.
"""

import numpy as np

OZELLIKLER = ['Pclass', 'Sex', 'Age']


class Otomat:
    def __init__(self, model):
        t = model.tree_
        self.Q = list(range(t.node_count))
        self.q0 = 0
        self.yapraklar = [i for i in self.Q if t.children_left[i] == -1]
        self.F = [i for i in self.yapraklar if np.argmax(t.value[i]) == 1]
        self.gecis, self.soru = {}, {}
        for i in self.Q:
            if i not in self.yapraklar:
                self.gecis[i, 'E'] = int(t.children_left[i])
                self.gecis[i, 'H'] = int(t.children_right[i])
                self.soru[i] = (OZELLIKLER[t.feature[i]], float(t.threshold[i]))

    def yuru(self, yolcu):
        """Yolcunun kelimesini ve geçtiği durumları döndürür."""
        q, kelime, yol = self.q0, '', [self.q0]
        while q in self.soru:
            ozellik, esik = self.soru[q]
            harf = 'E' if yolcu[ozellik] <= esik else 'H'
            q = self.gecis[q, harf]
            kelime += harf
            yol.append(q)
        return kelime, yol

    def kabul(self, kelime):
        """Kelime otomatın dilinde mi?"""
        q = self.q0
        for harf in kelime:
            q = self.gecis.get((q, harf))
            if q is None:
                return False
        return q in self.F

    def dil(self):
        """Kabul edilen bütün kelimeler."""
        kelimeler, sirada = [], [(self.q0, '')]
        while sirada:
            q, w = sirada.pop()
            if q in self.F:
                kelimeler.append(w)
            for harf in 'EH':
                if (q, harf) in self.gecis:
                    sirada.append((self.gecis[q, harf], w + harf))
        return sorted(kelimeler)
