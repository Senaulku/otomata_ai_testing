import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from gurultu import SENARYOLAR, boz
from otomat import Otomat

MAVI, KIRMIZI, YESIL, SARI = '#1F5F8B', '#C8443C', '#2E7D5B', '#E3A43B'
KOYU, GRI = '#1B2733', '#5B6875'
CINSIYET = {0: 'erkek', 1: 'kadın'}
KARAR = {0: 'öldü', 1: 'kurtuldu'}
ACIKLAMA = {
    'Age': 'Yaşlara rastgele bir sapma eklenir. Oran büyüdükçe sapma da büyür.',
    'Sex': 'Seçilen yolcularda cinsiyet ters çevrilir. Oran, seçilen yolcuların payıdır.',
    'Pclass': 'Seçilen yolculara rastgele bir sınıf atanır. Bazılarında sınıf aynı kalabilir.',
    'Epsilon_Loss': 'Seçilen yolcuların yaşı silinir, yerine ortalama yaş yazılır.',
    'All_Combined': 'Yaş, cinsiyet ve sınıf hataları aynı anda uygulanır.',
}

st.set_page_config(page_title="Otomata ile sağlamlık testi", page_icon="🧭", layout="wide")


@st.cache_resource
def yukle():
    with open('model_artifacts.pkl', 'rb') as f:
        return pickle.load(f)


def sayi(x, basamak=1):
    return f"{x:.{basamak}f}".replace('.', ',')


def yuzde(x, basamak=1):
    return '%' + sayi(x * 100, basamak)


def yas_yaz(v):
    return 'yok (ε)' if pd.isna(v) else sayi(v, 0)


try:
    a = yukle()
    sonuc, bolunme = a['sonuc'], a['bolunme']
except (FileNotFoundError, KeyError):
    st.error("Güncel model dosyası yok. Önce terminalde `python model_egitim.py` komutunu çalıştırın.")
    st.stop()

model, X_test, y_test, ORT_YAS = a['model'], a['X_test'], a['y_test'], a['ort_yas']
otomat = Otomat(model)
n = len(y_test)
taban = max(y_test.mean(), 1 - y_test.mean())


def otomat_ciz(yol0, yol1=None):
    """Otomatı çizer. yol0 temiz, yol1 bozuk veriyle izlenen yol."""
    ayni = yol1 is None or yol1 == yol0
    yol1 = yol0 if yol1 is None else yol1

    def renk(var0, var1):
        if var0 and var1:
            return MAVI if ayni else KOYU
        return MAVI if var0 else KIRMIZI if var1 else None

    kenar0, kenar1 = set(zip(yol0, yol0[1:])), set(zip(yol1, yol1[1:]))
    s = ['digraph {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.2; ranksep=0.42;',
         f'node [fontname="Arial", fontsize=13, color="#9AA7B3", fontcolor="{KOYU}", style=filled];',
         f'edge [fontname="Arial", fontsize=12, fontcolor="{GRI}"];',
         f'basla [shape=point, width=0.12, color="{KOYU}"]; basla -> 0 [color="{KOYU}"];']
    for q in otomat.Q:
        yaprak = q in otomat.yapraklar
        if yaprak:
            etiket = 'kurtuldu' if q in otomat.F else 'öldü'
            bicim = 'doublecircle' if q in otomat.F else 'circle'
            ek = ', fixedsize=true, width=0.95'
            dolgu = '#E4F1EA' if q in otomat.F else '#F3F6F9'
        else:
            ozellik, esik = otomat.soru[q]
            etiket = {'Sex': 'Erkek mi?', 'Pclass': f'Sınıf ≤ {int(esik)} mi?',
                      'Age': f'Yaş ≤ {sayi(esik)} mi?'}[ozellik]
            bicim, ek, dolgu = 'box', '', 'white'
        r = renk(q in yol0, q in yol1)
        if r:
            ek += f', color="{r}", penwidth=2.8'
        s.append(f'{q} [label="q{q}\\n{etiket}", shape={bicim}, fillcolor="{dolgu}"{ek}];')
    for (q, harf), h in otomat.gecis.items():
        r = renk((q, h) in kenar0, (q, h) in kenar1)
        stil = f'color="{r}", penwidth=3' if r else 'color="#C3CCD5", penwidth=1.2'
        s.append(f'{q} -> {h} [label=" {"evet" if harf == "E" else "hayır"}", {stil}];')
    return '\n'.join(s + ['}'])


def karsilastir(temiz, bozuk, gercek=None):
    """Aynı yolcunun iki halini otomat üzerinde gösterir."""
    w0, y0 = otomat.yuru(temiz)
    w1, y1 = otomat.yuru({**bozuk, 'Age': ORT_YAS if pd.isna(bozuk['Age']) else bozuk['Age']})
    k0, k1 = KARAR[int(y0[-1] in otomat.F)], KARAR[int(y1[-1] in otomat.F)]
    sol, sag = st.columns([5, 2], gap="medium")
    with sol:
        st.graphviz_chart(otomat_ciz(y0, y1), width='stretch')
        st.caption("Tek yol: iki veri de aynı durumda bitiyor." if y0 == y1 else
                   "Siyah: ortak yol. Mavi: temiz veriyle izlenen yol. Kırmızı: bozuk veriyle izlenen yol.")
    with sag:
        st.table(pd.DataFrame({
            'Temiz': [yas_yaz(temiz['Age']), CINSIYET[int(temiz['Sex'])], str(int(temiz['Pclass'])), w0, f"q{y0[-1]}", k0],
            'Bozuk': [yas_yaz(bozuk['Age']), CINSIYET[int(bozuk['Sex'])], str(int(bozuk['Pclass'])), w1, f"q{y1[-1]}", k1],
        }, index=['Yaş', 'Cinsiyet', 'Sınıf', 'Kelime', 'Son durum', 'Karar']))
        if k0 != k1:
            st.error("Karar değişti.", icon=":material/swap_horiz:")
        elif y0 != y1:
            st.warning("Yol değişti, karar aynı kaldı.", icon=":material/alt_route:")
        else:
            st.success("Yol ve karar aynı.", icon=":material/check:")
        if gercek is not None:
            st.write(f"Gerçekte: **{KARAR[int(gercek)]}**")


# ------------------------------------------------------------------ ayarlar
with st.sidebar:
    st.header("Test ayarları")
    senaryo = st.selectbox("Hangi bilgi bozulsun?", list(SENARYOLAR), index=1, format_func=SENARYOLAR.get)
    oran = st.slider("Gürültü oranı", 0.0, 1.0, 0.3, step=0.1)
    st.caption(ACIKLAMA[senaryo])

secim = sonuc[(sonuc.senaryo == senaryo) & np.isclose(sonuc.oran, oran)].iloc[0]
temiz = float((model.predict(X_test) == y_test).mean())

# ------------------------------------------------------------------ başlık
st.title("Yapay zekâ bozuk veriye ne kadar dayanır?")
st.write("Titanic verisiyle eğitilen bir karar ağacını sonlu otomat gibi okuyoruz. Test ayarlarından bir bilgiyi bozun, "
         "doğruluğun ve yolcuların izlediği yolun nasıl değiştiğini görün.")

k1, k2, k3, k4 = st.columns(4)
fark = secim.dogruluk - temiz
k1.metric("Temiz veride doğruluk", yuzde(temiz), border=True, height='stretch')
k2.metric("Bu ayarda doğruluk", yuzde(secim.dogruluk), border=True, height='stretch',
          delta=f"{fark * 100:+.1f} puan".replace('.', ',') if abs(fark) >= 0.0005 else None,
          help=f"{a['tekrar']} rastgele çekilişin ortalaması")
k3.metric("Başka durumda biten", f"{secim.baska_durum:.0f} / {n}", border=True, height='stretch',
          help="Ortalama yolcu sayısı")
k4.metric("Kararı değişen", f"{secim.karar_degisen:.0f} / {n}", border=True, height='stretch',
          help="Ortalama yolcu sayısı")

if secim.dogruluk < taban:
    st.warning(f"Bu ayarda model, herkese “öldü” demekten ({yuzde(taban)}) daha kötü sonuç veriyor.",
               icon=":material/warning:")

sekme1, sekme2, sekme3, sekme4 = st.tabs(["Dayanıklılık", "Otomat", "Kendi yolcunu dene", "Yolcular"])

# ------------------------------------------------------------------ 1. dayanıklılık
with sekme1:
    st.subheader("Gürültü arttıkça doğruluk")
    egri = sonuc.assign(ad=sonuc.senaryo.map(SENARYOLAR), secili=sonuc.senaryo == senaryo)
    x = alt.X('oran:Q', scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(values=sorted(sonuc.oran.unique()), grid=False, title='Gürültü oranı',
                            labelExpr="replace(format(datum.value, '.1f'), '.', ',')"))
    eksen_y = alt.Axis(title='Doğruluk', labelExpr="'%' + format(datum.value * 100, '.0f')")
    yy = alt.Y('dogruluk:Q', scale=alt.Scale(domain=[0.2, 0.9]), axis=eksen_y)
    ipucu = [alt.Tooltip('ad:N', title='Senaryo'), alt.Tooltip('oran:Q', title='Oran', format='.1f'),
             alt.Tooltip('dogruluk:Q', title='Doğruluk', format='.1%')]
    s0, s1 = egri[~egri.secili], egri[egri.secili]
    katmanlar = [
        alt.Chart(s0).mark_line(color='#9AA7B3', opacity=0.6, strokeWidth=1.6).encode(
            x=x, y=yy, detail='ad:N', tooltip=ipucu),
        alt.Chart(s1).mark_area(color=KIRMIZI, opacity=0.16).encode(x=x, y=alt.Y('alt:Q', axis=eksen_y), y2='ust:Q'),
        alt.Chart(s1).mark_line(color=KIRMIZI, strokeWidth=3,
                                point=alt.OverlayMarkDef(color=KIRMIZI, size=55)).encode(x=x, y=yy, tooltip=ipucu),
        alt.Chart(pd.DataFrame({'y': [taban]})).mark_rule(color=GRI, strokeDash=[2, 3]).encode(
            y=alt.Y('y:Q', axis=eksen_y)),
        alt.Chart(pd.DataFrame({'oran': [0.0], 'y': [taban], 't': [f"Herkese “öldü” demek: {yuzde(taban)}"]})
                  ).mark_text(align='left', dx=6, dy=12, color=GRI, fontSize=12).encode(
            x=x, y=alt.Y('y:Q', axis=eksen_y), text='t:N'),
        alt.Chart(pd.DataFrame({'oran': [oran]})).mark_rule(color=MAVI, strokeWidth=2, strokeDash=[6, 4]).encode(x=x),
    ]
    st.altair_chart(alt.layer(*katmanlar).properties(height=370), width='stretch')
    st.caption(f"Kırmızı: {SENARYOLAR[senaryo].lower()}, {a['tekrar']} rastgele çekilişin ortalaması. Kırmızı alan: "
               "çekilişlerin %90’ının kaldığı aralık. Gri: diğer senaryolar. Mavi çizgi: seçtiğiniz oran.")

    sol, sag = st.columns(2, gap="large")
    with sol:
        st.subheader("En çok zarar veren hata")
        yarim = sonuc[np.isclose(sonuc.oran, 0.5)].assign(ad=lambda d: d.senaryo.map(SENARYOLAR),
                                                          kayip=lambda d: (temiz - d.dogruluk) * 100)
        yarim['yazi'] = yarim.kayip.map(sayi)
        cubuk = alt.Chart(yarim).encode(
            y=alt.Y('ad:N', sort='-x', title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X('kayip:Q', title='Doğruluk kaybı (puan), oran 0,5', scale=alt.Scale(domain=[0, 32])))
        st.altair_chart((cubuk.mark_bar(size=22).encode(
            color=alt.condition(alt.datum.senaryo == senaryo, alt.value(KIRMIZI), alt.value('#B8C2CC')))
            + cubuk.mark_text(align='left', dx=5, color=KOYU).encode(text='yazi:N')).properties(height=230),
            width='stretch')
    with sag:
        st.subheader("Model hangi bilgiye bakıyor?")
        onem = pd.DataFrame({'Bilgi': ['Bilet sınıfı', 'Cinsiyet', 'Yaş'], 'Önem': model.feature_importances_ * 100})
        onem['yazi'] = onem['Önem'].map(lambda v: f'%{v:.0f}')
        cubuk = alt.Chart(onem).encode(
            y=alt.Y('Bilgi:N', sort='-x', title=None),
            x=alt.X('Önem:Q', title='Özellik önemi (%)', scale=alt.Scale(domain=[0, 80])))
        st.altair_chart((cubuk.mark_bar(color=MAVI, size=28)
                         + cubuk.mark_text(align='left', dx=5, color=KOYU).encode(text='yazi:N')).properties(height=230),
                        width='stretch')
    en_zayif = int((bolunme[['Age', 'Sex', 'Pclass', 'Epsilon_Loss']].idxmin(axis=1) == 'Sex').sum())
    st.info(f"Model en çok cinsiyete bakıyor, en büyük kaybı da bu bilgi bozulunca yaşıyor. Veriyi {len(bolunme)} "
            f"farklı şekilde bölüp denedik: tek tek bozulan bilgiler içinde en çok zarar veren, {len(bolunme)} denemenin "
            f"{en_zayif}’ünde cinsiyet hatası oldu.", icon=":material/lightbulb:")

# ------------------------------------------------------------------ 2. otomat
ACIK = ("Yolcu q0’dan girer. Kutulardaki sorulara verilen her cevap bir harftir: evet **E**, hayır **H**. "
        "Üç harflik kelime yolcuyu bir çembere götürür. Çift çember kabul durumudur, model “kurtuldu” der.")
if 'tohum' not in st.session_state:
    st.session_state.tohum = 0

X_boz = boz(X_test, senaryo, oran, st.session_state.tohum)
X_model = X_boz.fillna({'Age': ORT_YAS})
son0, son1 = model.apply(X_test), model.apply(X_model)
karar0, karar1 = model.predict(X_test), model.predict(X_model)


def yeni_cekilis():
    st.session_state.tohum += 1


with sekme2:
    st.subheader("Yolcunun otomattaki yolu")
    st.write(ACIK)
    degisen = [i for i in range(n) if son0[i] != son1[i]]
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c2:
        st.button("Yeni rastgele çekiliş", on_click=yeni_cekilis, icon=":material/casino:", width='stretch',
                  help="Aynı ayarla başka yolcuların verisi bozulur")
    yalniz = st.toggle(f"Yalnızca yolu değişenler ({len(degisen)} yolcu)", value=True, disabled=not degisen)
    with c1:
        i = st.selectbox("Yolcu seçin", degisen if yalniz and degisen else list(range(n)), format_func=lambda k: (
            f"Yolcu {k + 1}: {CINSIYET[X_test['Sex'].iloc[k]]}, {X_test['Age'].iloc[k]:.0f} yaş, "
            f"{X_test['Pclass'].iloc[k]}. sınıf"))
    karsilastir(X_test.iloc[i].to_dict(), X_boz.iloc[i].to_dict(), y_test.iloc[i])

    with st.expander("Biçimsel tanım"):
        st.markdown(f"""
- **Q** = {{q0, …, q{otomat.Q[-1]}}}, {len(otomat.Q)} durum
- **Σ** = {{E, H}}
- **δ**: şekildeki oklar, örneğin δ(q0, E) = q{otomat.gecis[0, 'E']}. Gösterilmeyen geçişler reddeden bir çöp durumuna gider.
- **Başlangıç** = q0
- **F** = {{{', '.join(f'q{q}' for q in otomat.F)}}}
- **Dil** = {{{', '.join(otomat.dil())}}}. Sonlu olduğu için düzenli bir dildir.
""")

# ------------------------------------------------------------------ 3. kendi yolcun
with sekme3:
    st.subheader("Kendi yolcunu dene")
    st.write("Soldaki yolcuyu tanımlayın, sağda bir bilgisini değiştirin. Karar tek bir hatayla değişiyor mu?")
    sol, sag = st.columns(2, gap="large")
    secenek = ['kadın', 'erkek']
    with sol, st.container(border=True):
        st.markdown("**Temiz veri**")
        c0 = st.radio("Cinsiyet", secenek, horizontal=True, key='c0')
        s_0 = st.radio("Bilet sınıfı", [1, 2, 3], index=2, horizontal=True, key='s0')
        y_0 = st.slider("Yaş", 0, 80, 20, key='y0')
    with sag, st.container(border=True):
        st.markdown("**Bozuk veri**")
        c1_ = st.radio("Cinsiyet", secenek, index=1, horizontal=True, key='c1')
        s_1 = st.radio("Bilet sınıfı", [1, 2, 3], index=2, horizontal=True, key='s1')
        yok = st.checkbox("Yaş bilgisi yok", key='yok')
        y_1 = st.slider("Yaş", 0, 80, 20, key='y1', disabled=yok)
    karsilastir({'Sex': int(c0 == 'kadın'), 'Pclass': s_0, 'Age': y_0},
                {'Sex': int(c1_ == 'kadın'), 'Pclass': s_1, 'Age': np.nan if yok else y_1})
    if yok:
        st.caption(f"Yaş yerine eğitim verisinin ortalaması ({sayi(ORT_YAS)}) kullanıldı.")

# ------------------------------------------------------------------ 4. yolcular
with sekme4:
    st.subheader("Test yolcuları, tek bir çekiliş")
    tablo = pd.DataFrame({
        'Yolcu': np.arange(1, n + 1),
        'Yaş': [yas_yaz(v) for v in X_test['Age']], 'Bozuk yaş': [yas_yaz(v) for v in X_boz['Age']],
        'Cinsiyet': X_test['Sex'].map(CINSIYET).values, 'Bozuk cinsiyet': X_boz['Sex'].map(CINSIYET).values,
        'Sınıf': X_test['Pclass'].values, 'Bozuk sınıf': X_boz['Pclass'].values,
        'Son durum': [f"q{p} → q{r}" if p != r else f"q{p}" for p, r in zip(son0, son1)],
        'Karar': [KARAR[k] for k in karar1], 'Gerçek': [KARAR[k] for k in y_test],
    })
    f1, f2, f3 = st.columns([2, 2, 1], vertical_alignment="center")
    if f1.checkbox("Yalnızca yanlış kararlar"):
        tablo = tablo[tablo['Karar'] != tablo['Gerçek']]
    if f2.checkbox("Yalnızca yolu değişenler", key='degisen_tablo'):
        tablo = tablo[tablo['Son durum'].str.contains('→')]
    f3.download_button("CSV indir", tablo.to_csv(index=False).encode('utf-8-sig'), 'yolcular.csv', 'text/csv',
                       icon=":material/download:", width='stretch')
    if tablo.empty:
        st.info("Bu ayarda koşula uyan yolcu yok.")
    else:
        st.dataframe(tablo.style.apply(
            lambda r: ['background-color: #FBE9E7; color: #1B2733' if r['Karar'] != r['Gerçek'] else ''] * len(r), axis=1),
            width='stretch', hide_index=True, height=460)
    st.caption(f"{len(tablo)} yolcu. Kırmızı satırlarda karar yanlış. Bu çekilişte doğruluk "
               f"{yuzde((karar1 == y_test).mean())}; üstteki kartlar {a['tekrar']} çekilişin ortalamasıdır.")

st.divider()
st.caption("ESOGÜ Bilgisayar Mühendisliği · Biçimsel Diller ve Otomata projesi · Grup 22: Hatice Akan, Mariam Saied, Sena Ülkü")
