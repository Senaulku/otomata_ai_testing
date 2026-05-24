import os
import sys

try:
    import streamlit as st
    import matplotlib.pyplot as plt
except ImportError:
    os.system(f"{sys.executable} -m pip install streamlit matplotlib pandas numpy scikit-learn")
    import streamlit as st
    import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="AI Formal Verification Lab", layout="wide")
st.title("🛡️ Yapay Zeka Güvenliği ve Biçimsel Otomata Laboratuvarı")
st.write("**Grup 22 Final Uygulama Gösterim Arayüzü** — ISO/IEC 24029-1 Standartları Kapsamında Robustness Analizi")

try:
    with open('model_artifacts.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    clf = artifacts['model']
    noise_levels = artifacts['noise_levels']
    results_manifest = artifacts['results']
    X_test = artifacts['X_test']
    y_test = artifacts['y_test']
    Q_states = artifacts['Q']
    F_accept = artifacts['F']
    q0_start = artifacts['q0']
except FileNotFoundError:
    st.error("❌ 'model_artifacts.pkl' dosyası bulunamadı! Lütfen önce 'model_egitim.py' kodunu terminalde çalıştırın.")
    st.stop()

def live_corrupt_age(X_data, level):
    X_n = X_data.copy()
    if level > 0:
        np.random.seed(42)
        X_n['Age'] = X_n['Age'] + level * np.random.randn(len(X_n)) * X_n['Age']
    return X_n

def live_corrupt_sex(X_data, level):
    X_n = X_data.copy()
    if level > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_n)) < level
        X_n.loc[mask, 'Sex'] = 1 - X_n.loc[mask, 'Sex']
    return X_n

def live_corrupt_pclass(X_data, level):
    X_n = X_data.copy()
    if level > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_n)) < level
        random_classes = np.random.choice([1, 2, 3], size=len(X_n))
        X_n.loc[mask, 'Pclass'] = random_classes[mask]
    return X_n

def live_corrupt_epsilon(X_data, level):
    X_n = X_data.copy()
    if level > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_n)) < level
        X_n.loc[mask, 'Age'] = -999  
    return X_n

st.sidebar.header("⚙️ Stres Testi Kontrolleri")
scenario = st.sidebar.selectbox(
    "Gürültü Senaryosu Seçin",
    ["Sadece Yaş (Age)", "Sadece Cinsiyet (Sex)", "Sadece Bilet Sınıfı (Pclass)", "Veri Kaybı (Epsilon \u03b5 Geçişi)", "Kaos Modu (Hepsini Aynı Anda Boz)"]
)

noise_slider = st.sidebar.slider("Gürültü Şiddeti Oranı (Level)", 0.0, 1.0, 0.2, step=0.1)

if scenario == "Sadece Yaş (Age)":
    X_noisy_live = live_corrupt_age(X_test, noise_slider)
    plot_key = 'Age'
elif scenario == "Sadece Cinsiyet (Sex)":
    X_noisy_live = live_corrupt_sex(X_test, noise_slider)
    plot_key = 'Sex'
elif scenario == "Sadece Bilet Sınıfı (Pclass)":
    X_noisy_live = live_corrupt_pclass(X_test, noise_slider)
    plot_key = 'Pclass'
elif scenario == "Veri Kaybı (Epsilon \u03b5 Geçişi)":
    X_noisy_live = live_corrupt_epsilon(X_test, noise_slider)
    X_model_input = X_noisy_live.copy()
    X_model_input.loc[X_model_input['Age'] == -999, 'Age'] = 29
    plot_key = 'Epsilon_Loss'
else:
    X_noisy_live = live_corrupt_age(X_test, noise_slider)
    X_noisy_live = live_corrupt_sex(X_noisy_live, noise_slider)
    X_noisy_live = live_corrupt_pclass(X_noisy_live, noise_slider)
    plot_key = 'All_Combined'

if plot_key == 'Epsilon_Loss':
    y_pred_live = clf.predict(X_model_input)
else:
    y_pred_live = clf.predict(X_noisy_live)

live_acc = accuracy_score(y_test, y_pred_live)
clean_score = results_manifest[plot_key][0]

state_deviation_ratio = (clean_score - live_acc) / clean_score if clean_score > 0 else 0
if state_deviation_ratio < 0: state_deviation_ratio = 0

st.header("🧱 1. Otomata Mimarisi ve Çalışma Mantığı")
st.markdown("""
Eğittiğimiz model, Titanic limanındaki dijital bir kontrol kapısı gibi çalışır.
Sistemin kuralları ve durumları sabittir; ancak her yolcu, kendi özelliklerine göre bu sistem içinde farklı yollar izler.
""")

col_m1, col_m2 = st.columns(2)

with col_m1:
    st.subheader("📌 1. Her Yolcu İçin SABİT Kalanlar (Sistem Mimarisi)")
    st.success("🏢 **Durumlar Odası (Q):** Sistemde toplam 15 adet oda (q_0 - q_14) vardır.")
    st.success("🚪 **Giriş Kapısı (q_0):** Her yolcu istisnasız olarak ilk önce bu odadan giriş yapar.")
    st.success("🟢 **Kabul Odaları (F - Survived):** q_3, q_11 ve q_13 nolu odalardır. Arkalarında kurtuluş kapısı vardır.")
    st.success("🔴 **Red Odaları (F' - Dead):** Geriye kalan tüm kilitli odalardır (Çıkış kapısı yoktur).")
    st.success("⌨️ **Giriş Alfabesi (Σ):** Klavyedeki tuşlardır; sadece Pclass, Sex ve Age bilgilerini kabul eder.")

with col_m2:
    st.subheader("🏃‍♂️ 2. Her Yolcu İçin DEĞİŞKEN Olanlar (Simülasyon)")
    st.markdown("""
    Her yolcunun elindeki bilet kartına (özniteliklerine) göre sistem içinde attığı adımlar dinamiktir:
    """)
    st.info("🗺️ **İzlenen Yol (Geçişler):** Yolcunun cinsiyetine ve yaşına göre odalar arasında çizdiği rotadır.")
    st.info("🏁 **Varış Noktası:** Yolculuk bittiğinde ulaşılan son odadır. Yolcuya göre kabul veya red odası olabilir.")

st.markdown("---")
st.markdown("### 🔬 Gürültü ve Epsilon (ε) Testleri Sistemi Nasıl Etkiler?")
st.warning("""
Yapay zekaya uyguladığımız **Stokastik Gürültü** veya **Epsilon (ε) Veri Kaybı**, sistemdeki sabit kurtuluş odalarının yerini DEĞİŞTİRMEZ.
Gürültü sadece yolcunun elindeki kimlik kartını (yaşını veya cinsiyetini) bozar.
Kartı bozulan yolcu, müzenin içinde gitmesi gereken doğru kabul odası yerine **yanlışlıkla kilitli bir red odasına sapar**. 
Aşağıdaki grafiklerde test ettiğimiz durum tam olarak bu sapma oranlarıdır.
""")

st.markdown("---")
st.header("📈 2. Gelişmiş Analitik Grafik Analizleri")
st.markdown("""
Aşağıdaki 4 grafik, sol panelden enjekte ettiğiniz gürültünün dijital kapı kontrol sistemimizi makro ve mikro düzeyde nasıl sabote ettiğini gösteren **canlı kanıtlardır**.
""")

st.markdown("### A. Kırılma Noktası Çöküş Eğrisi")
fig1, ax1 = plt.subplots(figsize=(10, 3.2))
ax1.plot(noise_levels, [r * 100 for r in results_manifest[plot_key]], marker='o', color='#E63946', linewidth=2, label='Sistem Başarısı')
ax1.axvline(x=noise_slider, color='#457B9D', linestyle='--', label=f'Aktif Gürültü Oranı (%{noise_slider*100:.0f})')
ax1.set_xlabel("Gürültü Oranı")
ax1.set_ylabel("Doğruluk (%)")
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend()
st.pyplot(fig1)

st.info(f"""
🕵️‍♂️ **Bu Grafik Ne Diyor? (Sistem Dayanıklılık Eşiği)**
* **Genel Resim:** Bu çizgi, sisteme giren gürültü miktarı arttıkça gişe memurumuzun (otomatın) genel başarı oranının nasıl aşağı çakıldığını gösterir.
* **Canlı Analiz:** Şu an gürültüyü **%{noise_slider*100:.0f}** seviyesine getirdiniz (Mavi kesikli çizgi). Bu çizgi sağa doğru kaydıkça, yolcuların elindeki kartlar daha çok bozulur ve otomatın kararlılık sınırını aşarak sistemi yanlış tahmin odalarına sürükler.
""")

st.markdown("---")

st.markdown("### B. Giriş Sembollerinin Dağılım Deformasyonu (Histogram)")
fig2, ax2 = plt.subplots(figsize=(10, 3.2))
ax2.hist(X_test['Age'], bins=15, alpha=0.5, color='#1D3557', label='Orijinal Temiz Veri')

X_age_hist = X_noisy_live['Age'].copy()
if plot_key == 'Epsilon_Loss':
    X_age_hist[X_age_hist == -999] = 29
ax2.hist(X_age_hist, bins=15, alpha=0.5, color='#E63946', label='Gürültülü Bozuk Veri')
ax2.set_xlabel("Sisteme Girilen Yaş Sembolleri")
ax2.set_ylabel("Yolcu Sayısı")
ax2.legend()
st.pyplot(fig2)

st.info("""
🧬 **Bu Grafik Ne Diyor? (Veri Deformasyon Simülasyonu)**
* **Genel Resim:** Koyu mavi barlar, Titanic limanındaki yolcuların orijinal, gerçek yaş dağılımını gösterir. Kırmızı barlar ise gürültü formülümüzün veriyi bozduktan sonraki halidir.
* **Canlı Analiz:** Slider'ı artırdıkça kırmızı barların sağa ve sola doğru nasıl saçıldığını görüyorsunuz. Bu grafik, yapay zekaya uyguladığımız **Sistemsel Sensör / Donanım Sinyal Deformasyonunun** veriyi fiziksel olarak ne hale getirdiğinin somut göstergesidir.
""")

st.markdown("---")

st.markdown("### C. Otomata Durum Sonlanma Dağılımı (Hata Türleri Analizi)")
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_live).ravel()

labels = ['Doğru Tahmin: Öldü (TN)', 'Hatalı Tahmin: Yaşadı Denildi (FP)', 'Hatalı Tahmin: Öldü Denildi (FN)', 'Doğru Tahmin: Yaşadı (TP)']
sizes = [tn, fp, fn, tp]
colors = ['#2A9D8F', '#E76F51', '#F4A261', '#E9C46A']

fig3, ax3 = plt.subplots(figsize=(6, 3))
non_zero_indices = [i for i, size in enumerate(sizes) if size > 0]
ax3.pie([sizes[i] for i in non_zero_indices], labels=[labels[i] for i in non_zero_indices], autopct='%1.1f%%', colors=[colors[i] for i in non_zero_indices], startangle=140)
st.pyplot(fig3)

st.info("""
🍕 **Bu Grafik Ne Diyor? (Otomatın Yaptığı Hata Çeşitleri)**
* **Genel Resim:** Bu pasta, gürültü altındaki gişe memurumuzun ne kadar isabetli kararlar verdiğini ve ne tür hatalara meylettiğini dilimler halinde gösterir.
* **Canlı Analiz:** **Yeşil ve Turkuaz** dilimler otomatın hatasız çalıştığı başarılı alanlardır. Ancak **Kırmızı ve Turuncu** dilimler gürültü yüzünden yapılan ölümcül hatalardır. Gürültü arttıkça hatalı dilimlerin büyümesi, sistemin kararsız kalıp yanlış odalara saptığını doğrular.
""")

st.markdown("---")

st.markdown("### D. Otomat Geçiş Fonksiyonu Ağırlıkları (Feature Importance)")
fig4, ax4 = plt.subplots(figsize=(10, 2.2))

features = ['Pclass (Bilet Sınıfı)', 'Sex (Cinsiyet)', 'Age (Yaş)']
importances = list(clf.feature_importances_)

ax4.barh(features, importances, color='#457B9D', height=0.5)
ax4.set_xlabel("Sistem İçindeki Net Önem Oranı (Toplam = 1.0)")
st.pyplot(fig4)

st.info("""
📊 **Bu Grafik Ne Diyor? (Otomata Kapısının Anahtarları)**
* **Genel Resim:** Bu grafik, dijital gişe memurumuzun (otomatın) normal ve temiz şartlar altında yolcular hakkında karar verirken hangi bilgiye ne kadar güvendiğini gösterir.
* **Canlı Analiz:** Gördüğünüz gibi `Sex (Cinsiyet)` çubuğu en uzundur. Bu da otomatın durum geçiş fonksiyonlarını ($\delta$) kurgularken en çok cinsiyet sembolünü referans aldığını kanıtlar. Bu yüzden sol panelden 'Sadece Cinsiyet' gürültüsünü artırdığınızda, sistemin neden çok daha hızlı çöktüğünü bu ağırlıklara bakarak jüriye bilimsel olarak açıklayabilirsiniz.
""")

st.markdown("---")
st.header("📊 3. Canlı Performans ve Güvenlik Durumu")
m1, m2, m3, m4 = st.columns(4)
m1.metric(label="Temiz Veri Doğruluğu", value=f"%{clean_score*100:.2f}")
m2.metric(label="Mevcut Gürültülü Doğruluk", value=f"%{live_acc*100:.2f}", delta=f"%-{(clean_score - live_acc)*100:.2f} Kayıp")
m3.metric(label="Durum Sapma Oranı (State Deviation)", value=f"%{state_deviation_ratio*100:.1f}")
with m4:
    if live_acc < 0.70:
        st.error("⚠️ KRİTİK SINIR AŞILDI: Yüksek Sapma Oranı!")
    else:
        st.success("✅ GÜVENLİ BÖLGE")

st.markdown("---")
st.subheader("📋 4. Giriş Alfabesi ve Anlık Tahmin Analizi (İlk 10 Yolcu)")
st.write("Aşağıdaki analiz matrisinde, giriş alfabesindeki her bir sembolün farklı anomali kanallarında (Stokastik Gürültü ve 𝜀-Veri Kaybı) nasıl bağımsız reaksiyonlar verdiğini inceleyebilirsiniz:")

X_live_stochastic_age = live_corrupt_age(X_test, noise_slider)
X_live_epsilon_age = live_corrupt_epsilon(X_test, noise_slider)
X_live_stochastic_sex = live_corrupt_sex(X_test, noise_slider)

comparison_df = pd.DataFrame({
    'Gerçek Durum': y_test.iloc[0:10].values,
    'Model Tahmini (Aktif Senaryo)': y_pred_live[0:10],
    'Orijinal Yaş': X_test['Age'].iloc[0:10].values,
    'Gürültülü Yaş (Stokastik)': X_live_stochastic_age['Age'].iloc[0:10].values,
    'Veri Kaybı (Epsilon 𝜀)': X_live_epsilon_age['Age'].iloc[0:10].values,
    'Orijinal Cinsiyet': X_test['Sex'].iloc[0:10].values,
    'Gürültülü Cinsiyet (Bit-Flip)': X_live_stochastic_sex['Sex'].iloc[0:10].values
})

comparison_df['Orijinal Yaş'] = comparison_df['Orijinal Yaş'].astype(float).round(0).astype(int)
comparison_df['Gürültülü Yaş (Stokastik)'] = comparison_df['Gürültülü Yaş (Stokastik)'].astype(float).round(0).astype(int)

comparison_df['Veri Kaybı (Epsilon 𝜀)'] = comparison_df['Veri Kaybı (Epsilon 𝜀)'].astype(float).round(0).astype(int)
comparison_df['Veri Kaybı (Epsilon 𝜀)'] = comparison_df['Veri Kaybı (Epsilon 𝜀)'].astype(str)
comparison_df.loc[comparison_df['Veri Kaybı (Epsilon 𝜀)'] == '-999', 'Veri Kaybı (Epsilon 𝜀)'] = "ε (Null)"

def highlight_errors(row):
    color = "#B83E3E" if row['Gerçek Durum'] != row['Model Tahmini (Aktif Senaryo)'] else "#83CC94"
    return [f'background-color: {color}'] * len(row)

st.dataframe(comparison_df.style.apply(highlight_errors, axis=1), use_container_width=True)