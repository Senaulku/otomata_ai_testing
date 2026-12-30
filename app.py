import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score

from gurultu import EKSIK_YAS, SENARYOLAR, boz, model_girdisi

MAVI, KIRMIZI, GRI, YESIL = '#1F5F8B', '#C8443C', '#9AA7B3', '#2E7D5B'
CINSIYET = {0: 'erkek', 1: 'kadın'}

st.set_page_config(page_title="Otomata ile sağlamlık testi", page_icon="🧭", layout="wide")


@st.cache_resource
def yukle():
    with open('model_artifacts.pkl', 'rb') as f:
        return pickle.load(f)


def yuzde(x, basamak=1):
    return f"%{x * 100:.{basamak}f}".replace('.', ',')


def yas_yaz(v):
    return 'ε (kayıp)' if pd.isna(v) else f"{v:.0f}"


try:
    a = yukle()
except FileNotFoundError:
    st.error("Model dosyası yok. Önce terminalde `python model_egitim.py` komutunu çalıştırın.")
    st.stop()

clf, X_test, y_test, F = a['model'], a['X_test'], a['y_test'], a['F']
agac = clf.tree_

# ------------------------------------------------------------------ ayarlar
with st.sidebar:
    st.header("Test ayarları")
    senaryo = st.selectbox("Hangi bilgi bozulsun?", list(SENARYOLAR), format_func=SENARYOLAR.get)
    oran = st.slider("Gürültü oranı", 0.0, 1.0, 0.2, step=0.1)
    st.caption("0: veri temiz. 1: en yüksek bozulma. Yaş sapmasında oran, sapmanın büyüklüğüdür; "
               "diğerlerinde bozulan yolcuların beklenen payıdır.")

X_boz = boz(X_test, senaryo, oran)
X_model = model_girdisi(X_boz)
tahmin0, tahmin1 = clf.predict(X_test), clf.predict(X_model)
son0, son1 = clf.apply(X_test), clf.apply(X_model)
temiz, simdi = accuracy_score(y_test, tahmin0), accuracy_score(y_test, tahmin1)
taban = max(y_test.mean(), 1 - y_test.mean())
n = len(y_test)

# ------------------------------------------------------------------ başlık
st.title("Yapay zekâ bozuk veriye ne kadar dayanır?")
st.write("Titanic verisiyle eğitilen karar ağacını sonlu otomat gibi okuyoruz. "
         "Soldan bir bilgiyi bozun, doğruluğun ve yolcuların izlediği yolun nasıl değiştiğini görün.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Temiz veride doğruluk", yuzde(temiz), border=True, height='stretch')
k2.metric("Bu ayarda doğruluk", yuzde(simdi), border=True, height='stretch',
          delta=f"{(simdi - temiz) * 100:+.1f} puan".replace('.', ',') if simdi != temiz else None)
k3.metric("Başka durumda biten yolcu", f"{int((son0 != son1).sum())} / {n}", border=True, height='stretch')
k4.metric("Kararı değişen yolcu", f"{int((tahmin0 != tahmin1).sum())} / {n}", border=True, height='stretch')

sekme1, sekme2, sekme3 = st.tabs(["Dayanıklılık", "Otomat", "Yolcular"])

# ------------------------------------------------------------------ 1. dayanıklılık
with sekme1:
    st.subheader("Gürültü arttıkça doğruluk")
    egri = pd.DataFrame([
        {'Gürültü oranı': o, 'Doğruluk': d, 'Senaryo': SENARYOLAR[s], 'secili': s == senaryo}
        for s, dizi in a['results'].items() for o, d in zip(a['noise_levels'], dizi)
    ])
    x = alt.X('Gürültü oranı:Q', scale=alt.Scale(domain=[0, 1]), 
              axis=alt.Axis(format='.1f', grid=False, values=a['noise_levels'], title='Gürültü oranı'))
    yy = alt.Y('Doğruluk:Q', scale=alt.Scale(domain=[0.2, 0.9]), axis=alt.Axis(format='.0%', title='Doğruluk'))
    ipucu = ['Senaryo', alt.Tooltip('Gürültü oranı:Q', format='.1f'), alt.Tooltip('Doğruluk:Q', format='.1%')]
    diger = alt.Chart(egri[~egri.secili]).mark_line(color=GRI, opacity=0.55, strokeWidth=1.5).encode(
        x=x, y=yy, detail='Senaryo', tooltip=ipucu)
    secili = alt.Chart(egri[egri.secili]).mark_line(
        color=KIRMIZI, strokeWidth=3, point=alt.OverlayMarkDef(color=KIRMIZI, size=55)).encode(x=x, y=yy, tooltip=ipucu)
    simdiki = alt.Chart(pd.DataFrame({'x': [oran]})).mark_rule(color=MAVI, strokeWidth=2, strokeDash=[6, 4]).encode(
        x=alt.X('x:Q', title='Gürültü oranı'))
    esik = alt.Chart(pd.DataFrame({'y': [taban]})).mark_rule(color='#5B6875', strokeDash=[2, 3]).encode(
        y=alt.Y('y:Q', title='Doğruluk'))
    esik_yazi = alt.Chart(pd.DataFrame({'x': [0.0], 'y': [taban], 't': [f"Herkese “öldü” demek: {yuzde(taban)}"]})
                          ).mark_text(align='left', dx=6, dy=11, color='#5B6875', fontSize=12).encode(
        x='x:Q', y='y:Q', text='t:N')
    st.altair_chart((diger + secili + esik + esik_yazi + simdiki).properties(height=360), width='stretch')
    st.caption(f"Kırmızı: seçili senaryo ({SENARYOLAR[senaryo]}). Gri: diğer senaryolar. Mavi kesikli çizgi: "
               "seçtiğiniz oran. Çizgilerin üstüne gelince değerler görünür.")

    sol, sag = st.columns(2, gap="large")
    with sol:
        st.subheader("Doğru ve yanlış kararlar")
        satirlar = []
        for ad, t in (('Temiz veri', tahmin0), ('Bozuk veri', tahmin1)):
            for etiket, m in (('Doğru', t == y_test.values),
                              ('Yanlış: öldü, “kurtuldu” dendi', (t == 1) & (y_test.values == 0)),
                              ('Yanlış: kurtuldu, “öldü” dendi', (t == 0) & (y_test.values == 1))):
                satirlar.append({'Veri': ad, 'Karar': etiket, 'Yolcu': int(m.sum())})
        karar = pd.DataFrame(satirlar)
        sira = ['Doğru', 'Yanlış: öldü, “kurtuldu” dendi', 'Yanlış: kurtuldu, “öldü” dendi']
        karar['no'] = karar['Karar'].map(sira.index)
        st.altair_chart(alt.Chart(karar).mark_bar(size=34).encode(
            y=alt.Y('Veri:N', sort=['Temiz veri', 'Bozuk veri'], title=None, scale=alt.Scale(padding=0.3)),
            x=alt.X('Yolcu:Q', title='Yolcu sayısı', scale=alt.Scale(domain=[0, n], nice=False)),
            color=alt.Color('Karar:N', sort=sira, scale=alt.Scale(domain=sira, range=[YESIL, KIRMIZI, '#E3A43B']),
                            legend=alt.Legend(orient='top', direction='vertical', title=None, labelLimit=320)),
            order='no:Q', tooltip=['Veri', 'Karar', 'Yolcu']).properties(height=280), width='stretch')
    with sag:
        st.subheader("Model hangi bilgiye bakıyor?")
        onem = pd.DataFrame({'Bilgi': ['Bilet sınıfı', 'Cinsiyet', 'Yaş'], 'Önem': clf.feature_importances_})
        cubuk = alt.Chart(onem).encode(
            y=alt.Y('Bilgi:N', sort='-x', title=None),
            x=alt.X('Önem:Q', axis=alt.Axis(format='.0%', title='Özellik önemi'), scale=alt.Scale(domain=[0, 0.8])))
        st.altair_chart((cubuk.mark_bar(color=MAVI, size=30)
                         + cubuk.mark_text(align='left', dx=5, color='#1B2733').encode(
                             text=alt.Text('Önem:Q', format='.0%'))).properties(height=190), width='stretch')
        st.write("En çok cinsiyete bakıyor. Bu yüzden doğruluk en hızlı bu bilgi bozulduğunda düşüyor.")

# ------------------------------------------------------------------ 2. otomat
def kosul(i):
    esik_degeri = agac.threshold[i]
    ozellik = ['Pclass', 'Sex', 'Age'][agac.feature[i]]
    if ozellik == 'Sex':
        return 'Erkek mi?'
    if ozellik == 'Pclass':
        return f'Bilet sınıfı ≤ {int(np.floor(esik_degeri))} mi?'
    return f'Yaş ≤ {esik_degeri:.1f} mi?'.replace('.', ',')


def otomat_ciz(yol0, yol1):
    def kenar_rengi(i, j):
        k0 = i in yol0 and j in yol0
        k1 = i in yol1 and j in yol1
        if k0 and k1:
            return '#1B2733', 3
        return (MAVI, 3) if k0 else (KIRMIZI, 3) if k1 else ('#C3CCD5', 1.2)

    s = ['digraph {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;',
         'node [fontname="Arial", fontsize=12, color="#8C99A6", fillcolor="white", style=filled];',
         'edge [fontname="Arial", fontsize=11, fontcolor="#5B6875"];',
         'basla [shape=point, width=0.12, color="#1B2733"]; basla -> 0 [color="#1B2733"];']
    for i in range(agac.node_count):
        yaprak = agac.children_left[i] == -1
        kabul = f"q_{i}" in F
        etiket = f"q{i}\\n" + (('kurtuldu' if kabul else 'öldü') if yaprak else kosul(i))
        bicim = ('doublecircle' if kabul else 'circle') if yaprak else 'box'
        ek = ''
        if i in yol0 or i in yol1:
            renk = '#1B2733' if i in yol0 and i in yol1 else MAVI if i in yol0 else KIRMIZI
            ek = f', color="{renk}", penwidth=2.5'
        dolgu = '#E4F1EA' if kabul else '#F3F6F9' if yaprak else 'white'
        s.append(f'{i} [label="{etiket}", shape={bicim}, fillcolor="{dolgu}"{ek}];')
        if not yaprak:
            for j, yazi in ((agac.children_left[i], 'evet'), (agac.children_right[i], 'hayır')):
                renk, kalinlik = kenar_rengi(i, j)
                s.append(f'{i} -> {j} [label=" {yazi}", color="{renk}", penwidth={kalinlik}];')
    return '\n'.join(s + ['}'])


with sekme2:
    st.subheader("Yolcunun otomattaki yolu")
    st.write("Her şekil bir durum. Yolcu q0’dan girer, kutularda bir bilgisine bakılır ve yolu bir çemberde biter. "
             "Çift çember kabul durumudur: model “kurtuldu” der.")
    degisen = [i for i in range(n) if son0[i] != son1[i]]
    yalniz = st.toggle("Yalnızca yolu değişen yolcular", value=True, disabled=not degisen)
    liste = degisen if yalniz and degisen else list(range(n))
    i = st.selectbox("Yolcu seçin", liste, format_func=lambda k: (
        f"Yolcu {k + 1}: {CINSIYET[X_test['Sex'].iloc[k]]}, {X_test['Age'].iloc[k]:.0f} yaş, "
        f"{X_test['Pclass'].iloc[k]}. sınıf"))
    if not degisen:
        st.info("Bu ayarda hiçbir yolcunun yolu değişmiyor. Gürültü oranını artırın.")

    def yol(X, k):
        return set(clf.decision_path(X.iloc[[k]]).indices)

    grafik, bilgi = st.columns([5, 2], gap="medium")
    with grafik:
        st.graphviz_chart(otomat_ciz(yol(X_test, i), yol(X_model, i)), width='stretch')
        st.caption("Siyah: ortak yol. Mavi: temiz veriyle izlenen yol. Kırmızı: bozuk veriyle sapılan yol.")
    with bilgi:
        sonuc = {0: 'öldü', 1: 'kurtuldu'}
        o, b = X_test.iloc[i], X_boz.iloc[i]
        st.table(pd.DataFrame({
            'Temiz': [f"{o.Age:.0f}", CINSIYET[int(o.Sex)], f"{o.Pclass:.0f}", f"q{son0[i]}", sonuc[tahmin0[i]]],
            'Bozuk': [yas_yaz(b.Age), CINSIYET[int(b.Sex)], f"{b.Pclass:.0f}", f"q{son1[i]}", sonuc[tahmin1[i]]],
        }, index=['Yaş', 'Cinsiyet', 'Sınıf', 'Son durum', 'Karar']))
        st.write(f"Gerçekte: **{sonuc[int(y_test.iloc[i])]}**")
        if pd.isna(b.Age):
            st.caption(f"Kayıp yaş yerine {EKSIK_YAS} kullanıldı.")

# ------------------------------------------------------------------ 3. yolcular
with sekme3:
    st.subheader("Test kümesindeki yolcular")
    tablo = pd.DataFrame({
        'Yolcu': np.arange(1, n + 1),
        'Yaş': [f"{v:.0f}" for v in X_test['Age']],
        'Bozuk yaş': [yas_yaz(v) for v in X_boz['Age']],
        'Cinsiyet': X_test['Sex'].map(CINSIYET).values,
        'Bozuk cinsiyet': X_boz['Sex'].map(CINSIYET).values,
        'Sınıf': X_test['Pclass'].values,
        'Bozuk sınıf': X_boz['Pclass'].values,
        'Son durum': [f"q{x} → q{z}" if x != z else f"q{x}" for x, z in zip(son0, son1)],
        'Karar': np.where(tahmin1 == 1, 'kurtuldu', 'öldü'),
        'Gerçek': np.where(y_test == 1, 'kurtuldu', 'öldü'),
    })
    yalniz_yanlis = st.checkbox("Yalnızca yanlış kararlar")
    if yalniz_yanlis:
        tablo = tablo[tablo['Karar'] != tablo['Gerçek']]
    st.dataframe(
        tablo.style.apply(lambda r: [('background-color: #FBE9E7' if r['Karar'] != r['Gerçek'] else '')] * len(r), axis=1),
        width='stretch', hide_index=True, height=460)
    st.caption(f"{len(tablo)} yolcu gösteriliyor. Kırmızı satırlarda karar yanlış.")

st.divider()
st.caption("ESOGÜ Bilgisayar Mühendisliği · Biçimsel Diller ve Otomata final projesi · Grup 22 · "
           "Çıkış noktası: ISO/IEC 24029-1")
