# Otomata ile Yapay Zekâ Sağlamlık Testi

> **EN:** A decision tree trained on the Titanic dataset is read as a finite automaton, then stress-tested with noisy and missing input. A Streamlit app shows how accuracy drops as the noise grows. Final project of the Formal Languages and Automata course (ESOGÜ, Group 22).

Bir karar ağacını sonlu otomat gibi ele alıp girdiler bozulduğunda ne kadar dayanıklı kaldığını ölçen ders projesi. Çıkış noktası, yapay zekâ modellerinde sağlamlık (robustness) değerlendirmesini ele alan ISO/IEC 24029-1'dir.

ESOGÜ Bilgisayar Mühendisliği · Biçimsel Diller ve Otomata final projesi · Grup 22

> **Not:** Proje Mayıs 2026'da teslim edildi. Arayüz, otomat çizimi ve kayıp yaş hesabı ders bittikten sonra, Aralık 2026'da geliştirildi. Bu yüzden buradaki ekranlar ve bazı sonuçlar teslim edilen sürümden farklıdır.

**Gürültü arttıkça doğruluğun düşüşü**

![Gürültü oranına göre doğruluk grafiği](assets/dayaniklilik.png)

**Bir yolcunun otomattaki yolu:** mavi temiz veriyle, kırmızı bozuk veriyle izlenen yol

![Yolcunun temiz ve bozuk veriyle izlediği yollar](assets/otomat.png)

## Model otomata nasıl karşılık geliyor?

| Otomat | Projedeki karşılığı |
|---|---|
| Durumlar (Q) | Ağacın 15 düğümü, `q_0` – `q_14` |
| Başlangıç durumu | Kök düğüm, `q_0` |
| Giriş alfabesi (Σ) | Bilet sınıfı, cinsiyet ve yaş |
| Geçiş fonksiyonu (δ) | Düğümlerdeki karşılaştırmalar, örneğin `Age <= 6.5` |
| Kabul durumları (F) | "Hayatta kaldı" diyen yapraklar: `q_3`, `q_11`, `q_13` |

## Sonuçlar

Doğruluk (%), 179 yolculuk test kümesinde:

| Senaryo | Gürültü yok | 0,2 | 0,5 | 1,0 |
|---|---|---|---|---|
| Yaş (rastgele sapma) | 80,4 | 78,8 | 76,5 | 68,2 |
| Bilet sınıfı (rastgele değer) | 80,4 | 79,3 | 78,2 | 77,7 |
| Cinsiyet (değeri ters çevirme) | 80,4 | 63,7 | 48,0 | 24,6 |
| Yaş bilgisinin kaybı | 80,4 | 79,3 | 78,2 | 78,2 |
| Yaş, cinsiyet ve sınıf birlikte | 80,4 | 63,7 | 49,7 | 33,0 |

Karşılaştırma için: herkese "öldü" demek bu kümede %58,7 doğruluk verir.

Model en çok cinsiyet bilgisine dayanıyor (özellik önemi 0,65). Bu yüzden en hızlı düşüş de bu bilgi bozulduğunda görülüyor.

## Çalıştırma

```
python -m pip install -r requirements.txt
python model_egitim.py
python -m streamlit run app.py
```

`model_egitim.py` modeli eğitir ve `model_artifacts.pkl` dosyasını oluşturur. Uygulama bu dosya olmadan açılmaz.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `gurultu.py` | Girdileri bozan beş senaryo; eğitim betiği ve arayüz ortak kullanır |
| `model_egitim.py` | Modelin eğitimi, durumların çıkarılması, gürültü testleri |
| `app.py` | Streamlit arayüzü: dayanıklılık grafiği, otomat çizimi, yolcu listesi |
| `train.csv` | Titanic veri seti; eğitim ve test bölümleri buradan ayrılır |
| `test.csv` | Titanic veri setinin etiketsiz bölümü, kodda kullanılmaz |

## Sınırlar

- Kayıp yaşlar sabit 29 değeriyle doldurulur; bu, veri setindeki ortalama yaşa yakındır.
- Sonuçlar tek bir eğitim/test bölünmesine ve sabit bir rastgelelik tohumuna (42) dayanır.
