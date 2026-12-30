# Otomata ile Yapay Zekâ Sağlamlık Testi

> **EN:** A decision tree trained on the Titanic dataset is read as a finite automaton, then stress-tested with noisy and missing input. A Streamlit app shows how accuracy drops as the noise grows, averaged over 200 random draws. Final project of the Formal Languages and Automata course (ESOGÜ, Group 22), further developed by Sena Ülkü after the course.

Bir karar ağacını sonlu otomat gibi ele alıp girdiler bozulduğunda ne kadar dayanıklı kaldığını ölçen ders projesi. Çıkış noktası, yapay zekâ modellerinde sağlamlık (robustness) değerlendirmesini ele alan ISO/IEC 24029-1'dir.

ESOGÜ Bilgisayar Mühendisliği · Biçimsel Diller ve Otomata final projesi · Grup 22

> **Not:** Proje Mayıs 2026'da teslim edildi. Ders bittikten sonra, Aralık 2026'da Sena Ülkü tarafından geliştirildi. Bu yüzden buradaki ekranlar, sonuçlar ve rapor teslim edilen sürümden farklıdır. Yapılanlar: [Ders sonrası geliştirme](#ders-sonrası-geliştirme).

**Gürültü arttıkça doğruluğun düşüşü**

![Gürültü oranına göre doğruluk grafiği](assets/dayaniklilik.png)

**Uygulama**

![Uygulamanın Dayanıklılık sekmesi](assets/uygulama.png)

**Bir yolcunun otomattaki yolu:** mavi temiz veriyle, kırmızı bozuk veriyle izlenen yol

![Yolcunun temiz ve bozuk veriyle izlediği yollar](assets/otomat.png)

## Model otomata nasıl karşılık geliyor?

| Otomat | Projedeki karşılığı |
|---|---|
| Durumlar (Q) | Ağacın 15 düğümü, `q_0` – `q_14` |
| Başlangıç durumu | Kök düğüm, `q_0` |
| Alfabe (Σ) | {E, H}: sorulara verilen "evet" ve "hayır" cevapları |
| Geçiş fonksiyonu (δ) | Ağacın dalları, örneğin δ(`q_0`, E) = `q_1` |
| Kabul durumları (F) | "Hayatta kaldı" diyen yapraklar: `q_3`, `q_11`, `q_13` |

Her yolcu üç harfli bir kelimeye çevrilir. Otomatın kabul ettiği dil: L = {EEE, HEH, HHE}.

## Sonuçlar

179 yolculuk test kümesinde doğruluk (%), 200 rastgele çekilişin ortalaması:

| Senaryo | Gürültü yok | 0,2 | 0,5 | 1,0 |
|---|---|---|---|---|
| Yaş sapması | 80,4 | 80,3 | 78,8 | 74,3 |
| Bilet sınıfı hatası | 80,4 | 79,9 | 79,1 | 77,9 |
| Cinsiyet hatası | 80,4 | 69,3 | 52,5 | 24,6 |
| Yaş bilgisinin kaybı | 80,4 | 80,0 | 79,3 | 78,2 |
| Üçü birlikte | 80,4 | 69,1 | 53,0 | 34,1 |

Karşılaştırma için: herkese "öldü" demek bu kümede %58,7 doğruluk verir.

Model en çok cinsiyet bilgisine dayanıyor (özellik önemi 0,65). Bu yüzden en hızlı düşüş de bu bilgi bozulduğunda görülüyor. Veri 100 farklı şekilde bölündüğünde de tek tek bozulan bilgiler içinde en çok zarar veren her seferinde cinsiyet oldu.

**Veri miktarı:** Eğitim yolcusu sayısı 200'den 712'ye çıkınca doğruluk yalnızca %78,5'ten %79,8'e yükseliyor. Bu model için veri seti yeterli.

## Çalıştırma

```
python -m pip install -r requirements.txt
python model_egitim.py
python -m streamlit run app.py
```

`model_egitim.py` modeli eğitir ve `model_artifacts.pkl` dosyasını oluşturur. Uygulama bu dosya olmadan açılmaz. Testler: `python -m pytest -q`

## Dosyalar

| Dosya | İçerik |
|---|---|
| `gurultu.py` | Girdileri bozan beş senaryo; eğitim betiği ve arayüz ortak kullanır |
| `otomat.py` | Karar ağacını otomata çevirir: durumlar, geçişler, kabul edilen dil |
| `model_egitim.py` | Modelin eğitimi, gürültü ve veri miktarı ölçümleri |
| `app.py` | Streamlit arayüzü: dayanıklılık, otomat, kendi yolcunu dene, yolcu listesi |
| `test_proje.py` | Otomatın modelle aynı kararı verdiğini ve bozma fonksiyonlarını denetleyen testler |
| `sonuclar.csv` | Bütün senaryo ve oranların sonuçları |
| `Rapor.pdf` | Proje raporu |
| `train.csv` | Titanic veri seti; eğitim ve test bölümleri buradan ayrılır |
| `test.csv` | Titanic veri setinin etiketsiz bölümü, kodda kullanılmaz |

## Ekip

Görev dağılımı teslim edilen rapordan alındı.

| Üye | Görevler |
|---|---|
| Sena Ülkü | Veri seti araştırması, veri ön işleme, kodlama, uygulama arayüzü, sonuçlar bölümü |
| Hatice Akan (koordinatör) | Veri seti araştırması, problem tanımı ve çözüm yaklaşımı, otomat çizimi, raporun birleştirilmesi, sunum |
| Mariam Saied | Literatür incelemesi, giriş ve problem çözümü bölümleri, veri setinin incelenmesi, sunum, uygulama |

## Ders sonrası geliştirme

Aralık 2026'da Sena Ülkü tarafından yapıldı:

- **Uygulama:** Arayüz yeniden tasarlandı, "Kendi yolcunu dene" sekmesi ve CSV indirme eklendi.
- **Otomat:** Çizim doğrudan modelden üretildi, kabul durumları ve gramer düzeltildi.
- **Ölçümler:** Her ayar 200 kez tekrarlandı, 100 farklı bölünme ve veri miktarı ayrıca ölçüldü, yaş hesabı düzeltildi.
- **Testler:** 22 otomatik test yazıldı.
- **Rapor:** Teslim edilen rapor düzenlendi, kısaltıldı ve yeni sonuçlarla güncellendi. Düzeltmelerin listesi [Rapor.pdf](Rapor.pdf) dosyasının 7. bölümünde.

## Sınırlar

- Tek bir veri seti ve küçük bir model kullanıldı. Sonuçlar başka verilere veya sinir ağlarına genellenemez.
- Tablodaki değerler tek bir eğitim/test bölünmesine ait. 100 bölünmede temiz doğruluk yaklaşık 3 puan standart sapmayla değişti.
