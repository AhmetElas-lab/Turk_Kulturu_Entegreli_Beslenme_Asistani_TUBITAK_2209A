# Türk Kültürü Entegreli Beslenme Asistanı — Master Mimari, Model Seçimi ve To-Do Rehberi

Bu doküman; TÜBİTAK 2209-A projesi için alınan tüm mimari kararları, model alternatiflerini, veri toplama/eğitim kurallarını ve adım adım yapılacaklar listesini tek yerde toplar. Zamanı geldiğinde ilgili bölüme bakıp en iyi seçeneği ölçerek ilerlemek için hazırlanmıştır.

---

## 1. Genel Sistem Mimarisi (`AI → Python → AI`)

**Temel ilke:** Yapay zekâ dili ve görüntüyü anlar; **tüm kesin hesaplamaları ve sayısal filtreleri deterministik Python çekirdeği yapar** (sıfır kalori halüsinasyonu).

```mermaid
flowchart TD
    UI["Mobil / Web Arayüz"] --> CF["Cloudflare Tunnel / Ngrok"]
    CF --> API["Tek FastAPI Sunucusu (3 Endpoint)"]

    API -->|"/api/analyze-photo"| CV_ID["Yemek Tanıma (SigLIP / EfficientNet)"]
    API -->|"/api/analyze-photo"| CV_VOL["Hacim Modeli (MobileNetV3 90°+45° -> mL)"]
    API -->|"/api/analyze-text"| LLM1["1. LLM: Küçük Fine-Tuned Parser (Qwen3-1.7B)"]
    API -->|"/api/recommend-recipes"| LLM1

    CV_ID -->|"dish_id"| NC["nutrition_calc.py"]
    CV_VOL -->|"volume_ml"| NC
    LLM1 -->|"JSON: malzeme, miktar, birim, kategori"| UC["unit_converter.py (SI -> gram)"]
    LLM1 -->|"JSON: intent, include, exclude, max_kcal"| RF["recipe_filter.py (SQLite/JSON kesin filtre)"]

    UC -->|"kesin gram"| NC
    D1[("units.json")] --> UC
    D2[("ingredients.json")] --> UC
    D2 --> NC
    D3[("dishes_master & 3.320 Tarif")] --> NC
    D3 --> RF

    NC -->|"kesin kalori & makrolar"| LLM2["2. LLM: Base Model + RAG Şef (Qwen3-4B / Gemma3-4B)"]
    RF -->|"doğrulanmış top 3 tarif"| LLM2
    LLM2 -->|"akıcı Türkçe anlatım + JSON"| API
```

### Neden Tek Sunucu + 3 Kapı?
* Mikroservis, Redis, Celery, Kubernetes **gereksizdir**.
* Tek bir FastAPI (`uvicorn`) + yerel Ollama + PyTorch CV modeli yerel PC'de (RTX 4050, 6 GB VRAM) koşar; Cloudflare Tunnel veya Ngrok ile dışarı açılır.
* Entegrasyonda kimse diğerinin modelini beklemez: önce 3 satırlık **mock (sahte) fonksiyonlarla** uçtan uca akış bağlanır, model bitince sadece o fonksiyonun içi değiştirilir.

---

## 2. Model Seçim Matrisi (Ölçerek Seç!)

Hedef donanım: **RTX 4050 Laptop GPU (6 GB VRAM) / 16 GB RAM** (sunucu kiralamadan yerel çalışma; ağır eğitimlerde isteğe bağlı **EVREN H200** veya Kaggle T4).

| # | Görev | 1. Önerilen Seçenek | Kıyaslanacak Alternatifler | Eğitilecek mi? | Tahmini VRAM |
| :-: | :--- | :--- | :--- | :---: | :---: |
| **1A** | **Hacim Tahmini** (`90° + 45° → mL`) | **`MobileNetV3-Large`** *(Paylaşımlı Çift-Açı + MLP)* | `EfficientNet-B0`, `ResNet18` *(arka plan sorun çıkarırsa öne `YOLOv8n-seg`)* | **Evet** *(Transfer Learning)* | ~0.3 GB |
| **1B** | **Yemek Tanıma** (`Foto → Yemek Adı`) | **`SigLIP-Base`** *(5–10 foto/sınıf Few-Shot)* veya **`EfficientNet-B0`** *(50+ foto/sınıf)* | `MobileNetV3-Large`, `Gemma3-4B` *(belirsiz vakada 2. görüş)* | Seçeneğe bağlı | ~0.3 – 0.4 GB |
| **2** | **Metin $\rightarrow$ JSON Parser & Router** | **`Qwen3-1.7B`** *(LoRA Fine-Tune, `think=False`)* | `Qwen2.5-1.5B` *(rapor için BERTurk NER ile kıyaslama opsiyonel)* | **Evet** *(LoRA Fine-Tune)* | ~1.2 GB |
| **3** | **RAG Şef / Anlatıcı** *(JSON $\rightarrow$ Türkçe)* | **`Qwen3-4B`** veya **`Gemma3-4B`** *(Hazır Base)* | Yerli modeller: `Kumru`, `TÜBİTAK Bilge` *(TÜBİTAK raporu için test et!)* | **Hayır** *(Base + RAG)* | ~2.6 – 2.8 GB |

> **Toplam Canlı VRAM:** ~4.4 – 4.7 GB (6 GB RTX 4050'ye üçü aynı anda sığar).  
> **Kritik Fine-Tuning Kuralı:** 2. modeli (`Qwen3-1.7B`) fine-tune ederken sadece JSON öğreteceğimiz için sohbet yeteneği körelir (*Format Overfitting*). Bu yüzden 3. model (anlatıcı) mutlaka ayrı base model + RAG kalmalıdır.

---

## 3. Kritik Mühendislik ve ML Kuralları (Hata Önleme Rehberi)

### A) Fizik-Tabanlı Hacim-Yoğunluk Ayrımı (Vision + NLP Ortak Kuralı)
* Kamera **gramı değil hacmi (`mL`)** görür; 1 kase salata (`60 g`) ile 1 kase çorba (`250 g`) aynı piksel alanını kaplar.
* **Kural:** Zor ve formülsüz kısmı (`foto → mL`) CV modeli tahmin eder; kesin fizik yasasını (`mL × özkütle = gram` ve `gram × kcal/100`) her zaman **Python** hesaplar.
* **Eğitimde:** `gerçek_hacim_ml = gerçek_gram / ölçülen_özkütle` formülüyle etiket üretilir; loss olarak `SmoothL1Loss` / `MAE` kullanılır. Testte `tahmini_hacim × özkütle` ile gerçek gram kıyaslanıp **MAPE** ölçülür.

### B) Vision Fine-Tuning Kuralları
1. **Asla sıfırdan eğitme:** 360–480 fotoda ImageNet ön-eğitimli omurga (Transfer Learning) şarttır.
2. **2 aşamalı eğitim:** Önce omurgayı dondurup (`requires_grad=False`) sadece MLP kafasını eğit (`10–15 epok, lr=1e-3`); sonra son 1–2 bloğu çözüp düşük LR ile (`1e-4 / 5e-5`) ince ayar yap.
3. **Paylaşımlı (Shared) omurga:** 90° ve 45° için iki ayrı ağ değil, aynı ağırlıkları paylaşan tek omurga kullan (parametre yarısı $\rightarrow$ daha az overfitting).
4. **`RandomResizedCrop` / Zoom YASAK!** Yakınlaştırma ölçeği bozar, modele yanlış fizik öğretir. Yalnızca `HorizontalFlip`, `ColorJitter` ve küçük döndürme (`±15°`) kullan.
5. **Data Leakage yasağı:** Aynı porsiyonun 90° ve 45° fotoğrafları mutlaka `plate_id` bazlı grup bölmesiyle aynı sete (`train` veya `test`) düşmeli.

### C) NLP & Hibrit RAG Kuralları
1. **Saf vektör RAG tek başına yetmez:** Sayısal filtrelerde (`<= 400 kcal`) ve olumsuzlama ifadelerinde (`salçasız`) çuvallar. 1. küçük LLM yapısal filtre JSON'u çıkarır, Python/SQLite kesin filtreyi atar, 2. LLM sadece filtreden geçen gerçek tarifleri anlatır.
2. **Kapsamı 4 niyetle kilitle:** `log_meal` (öğün/tarif hesapla), `recommend_pantry` (evdeki malzemelerle öner), `recommend_filter` (kalori/makro kısıtıyla öner), `modify_recipe` (X'siz / Y yerine Z).
3. **Türk mutfağı ölçü kalibrasyonu:** Uluslararası `tsp (5 ml)` ve `dessert spoon (10 ml)` Türkiye'de **2 kat hatalıdır**. Doğrulanmış `units.json` (TÜBER / Dr. Oetker TR): `su bardağı = 200 ml`, `çay bardağı = 100 ml`, `yemek kaşığı = 12.5 ml (10–15)`, `tatlı kaşığı = 5.0 ml`, `çay kaşığı = 2.5 ml`, `kepçe = 100 ml`, `çimdik/fiske = 0.4 ml`, `tutam = 0.6 ml`.
4. **Tarif dili $\neq$ Öğün dili:** 3.320 tariflik MIT JSON'da `kepçe`, `avuç`, `göz kararı` **0 kez** geçiyor. Qwen parser eğitim verisine mutlaka **300–500 sentetik/kirli günlük öğün cümlesi** eklenmeli.
5. **Altın Test Seti & Baseline:** Ekibin elle hazırladığı TürKomp tablosu (50–100 yemek) **asla** fine-tuning eğitimine katılmaz; yalnızca **Altın Test Seti + Sözlük** olur. H200'e çıkmadan önce eğitilmemiş base Qwen'in F1/JSON skoru (baseline) mutlaka kaydedilir.
6. **EVREN H200 kredi kuralı:** Kodu H200'de debug etme; önce yerel RTX 4050'de 50 satırlık mini veriyle 1 epok hatasız çalıştır, H200'e sadece temiz tam eğitimi gönder (eğitim sonrası GGUF/LoRA indirmeyi önceden test et).

### D) Veri & Telif Kuralları
* **Yıldız Şema (`dish_id`):** Tarifler, tanıma fotoğrafları ve gramajlı fotoğraflar tek düz tabloda birleştirilmez; ortak `dish_id` üzerinden bağlanır.
* **Telif:** Malzeme + ölçü listeleri olgusal bilgidir; başka sitelerdeki özgün yapılış metinleri ve fotoğraflar uygulamada birebir gösterilmez, ham kopya dosyalar `public` GitHub reposuna yüklenmez (`data/raw/` `.gitignore` içindedir).

---

## 4. Veri Toplama Protokolü (Vision + Sözlük)

### Porsiyon / Hacim Çekimi (`6–8 fiziksel form × 30 porsiyon × 2 açı = 360–480 foto`)
1. **Fiziksel formlar:** Çorba *(mercimek)*, Taneli tepe *(pilav)*, Sulu tencere *(kuru fasulye)*, Parçalı *(izmir köfte)*, İri sebze *(karnıyarık)*, Düz hamur işi *(lahmacun/börek)* + opsiyonel Salata ve Dilim tatlı.
2. **Özkütle ölçümü (yemek başına 1 kez, 5 dk):** 200 mL ölçü kabına/su bardağına pişmiş yemeği doldurup daralı terazide 3 kez tart, ortalamasını al (`density = gram / 200`).
3. **30 porsiyon çekimi:** 10 küçük (`100–180 g`) + 10 orta (`180–280 g`) + 10 büyük (`280–450 g`); en az 2–3 farklı tabak/kase ve 2 farklı ışık ortamı; karede mutlaka ölçek referansı (çatal/kaşık + ölçülmüş tabak çapı).
4. **Dosya adı:** `{yemek}_{plate_id}_{aci}.jpg` (örn. `kuru_fasulye_P001_90.jpg`, `kuru_fasulye_P001_45.jpg`).
5. **Kayıt tablosu (`portion_dataset.csv`):**  
   `plate_id | dish_name | plate_type | plate_diameter_cm | weight_g | density_g_per_ml | img_90 | img_45`

### Yemek Tanıma Verisi (`50–100 ana Türk yemeği`)
* Sınıf başına 1 foto **yetersizdir**.
* Kaggle *Turkish Food* setlerinden sınıf başına **30–100 foto** (CNN eğitimi için) veya eksik yöresel yemeklerde **en az 5–10 farklı tabak/açı fotoğrafı** (`SigLIP` Few-Shot için) toplanır.

---

## 5. Proje To-Do ve İlerleme Kontrol Listesi

### Faz 1 — Temel Altyapı & Çekirdek Motor
- [x] Repo klasör yapısının kurulması, `.gitignore` ve `.env.example` temizliği (`main`)
- [x] `104bit/turkish-recipe-dataset` (MIT, 3.320 tarif) EDA analizi ve `malzemeler.csv` çıkarımı
- [x] Türk mutfağına kalibre `data/dictionaries/units.json` (4 bağımsız kaynakla doğrulandı)
- [x] `backend/app/core/unit_converter.py` + `backend/tests/test_unit_converter.py` (`13/13 OK`, 29.816 satırda %99,77 kapsam)
- [x] Ekip için boş `data/dictionaries/ingredients.json` şablonunun `main` dalına eklenmesi
- [ ] `ahmet/unit-converter` dalının incelenip `main`'e merge (PR) edilmesi

### Faz 2 — Sözlükler, Besin Hesabı ve Tarif Filtreleme
- [ ] `data/dictionaries/ingredients.json` dolumu (en sık 150–250 Türk mutfağı malzemesi: `density_g_per_ml`, `piece_weights_g`, TürKomp 100 g besin değerleri)
- [ ] Google Drive `03_Veri/Tarifler` tablosunun 50–100 yemeğe tamamlanması (Altın Test Seti) ve tek ana dosya konusunda ekiple netleşme
- [ ] `backend/app/core/nutrition_calc.py`: 2 katmanlı arama (Tarif DB $\rightarrow$ TürKomp) + pişme verim katsayısı (*yield factor*) + birim testler
- [ ] `backend/app/core/recipe_filter.py`: 3.320 tarif için SQLite/JSON tabanlı malzeme kesişimi + `max_kcal` + `exclude` (`salçasız`) kesin filtre motoru
- [ ] Ortak `dishes_master.json` (`dish_id` + `aliases` + `density` + `kcal_100g`) köprüsünün oluşturulması

### Faz 3 — NLP / LLM (Parser Fine-Tuning + RAG Şef)
- [ ] Ollama canlı kıyaslama testi (RTX 4050): `qwen3:4b` vs `gemma3:4b` (ve opsiyonel `Kumru`/`Bilge`) — 5 gerçek Türk tarifiyle hız + Türkçe akıcılık + sayı sadakati ölçümü
- [ ] `training/prepare_dataset.py`: 3.320 MIT tarif temizleme + 300–500 sentetik/kirli günlük öğün cümlesi (`kepçe`, `avuç`, `göz kararı`, `salçasız`, `400 kcal altı`) $\rightarrow$ `train.jsonl` / `val.jsonl`
- [ ] **Baseline ölçümü:** Eğitilmemiş base `Qwen3-1.7B` / `Qwen2.5-1.5B` üzerinde Altın Test Seti F1 ve JSON geçerlilik skorunu kaydet
- [ ] `training/finetune_parser.py`: Önce RTX 4050'de 50 satırlık duman testi, sonra EVREN H200 (veya yerel QLoRA) üzerinde tam eğitim + GGUF export
- [ ] Fine-tuned Parser vs Baseline F1 karşılaştırması (TÜBİTAK raporu tablosu)

### Faz 4 — Vision (Hacim + Yemek Tanıma)
- [ ] 6–8 fiziksel formdaki yemeğin özkütle ölçümü + `30 porsiyon × 2 açı` (`portion_dataset.csv` + 360–480 foto) toplanması
- [ ] 50–100 popüler Türk yemeği için tanıma görsellerinin derlenmesi (`Turkish Food` + eksik yöresel yemekler)
- [ ] Yemek tanıma kıyaslaması: `SigLIP-Base` (Few-Shot) vs `EfficientNet-B0` / `MobileNetV3-Large` (F1 tablosu)
- [ ] Hacim regresyonu (`90° + 45° → mL`): `MobileNetV3-Large` vs `EfficientNet-B0` vs `ResNet18` (`plate_id` grup bölmesiyle **MAPE < %25** doğrulaması; gerekirse öne `YOLOv8n-seg`)

### Faz 5 — Backend Entegrasyonu, Arayüz ve TÜBİTAK Raporu
- [ ] `backend/app/schemas/` Pydantic kontratları ve 3 FastAPI endpoint'i (`/api/analyze-photo`, `/api/analyze-text`, `/api/recommend-recipes`) — önce mock servislerle uçtan uca test
- [ ] Gerçek CV + Parser + RAG Şef servislerinin FastAPI'ye bağlanması ve Cloudflare Tunnel / Ngrok ile mobil/web erişim testi
- [ ] Ekip içi saha testi (gerçek ev yemekleriyle uçtan uca kalori/porsiyon doğrulaması)
- [ ] TÜBİTAK 2209-A Sonuç Raporu (F1, MAPE, Baseline vs Fine-Tuned, Model Kıyaslama tabloları) + demo videosu
