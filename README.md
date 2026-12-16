# Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazePose%2033%20Keypoints-0097A7)](https://developers.google.com/mediapipe)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11--Pose-FF6F00)](https://docs.ultralytics.com/)
[![SciPy](https://img.shields.io/badge/SciPy-Signal%20Processing-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![SQLite](https://img.shields.io/badge/SQLite-3NF%20Relational%20DB-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

| Akademik Bilgi | Detay |
|---|---|
| **Proje Adı** | Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi |
| **Hazırlayan** | **Emre Durak** |
| **Öğrenci Numarası** | **232511049** |
| **Bölüm / Üniversite** | Bilgisayar Mühendisliği Bölümü, Kırşehir Ahi Evran Üniversitesi |
| **Sürüm** | **v6.3** (22 Egzersiz Sınıfı — Katman 1 GPU `YOLOv11s-Pose` & Yatay Füzyon Korumalı MediaPipe + Katman 2 Kalite Ayıklamalı `1.553` Kaggle Önbellek + `24` Ham Pozlu Salon Videosu (`422.083` Kare) ile RTX 3050 Ti CUDA'da Eğitilen 5-Fold Ensemble `Inception-ResTCN + SE + BiGRU + Attention` & Model B Form MLP, 5 Modül ve Masaüstü GUI v6.3) |

---

## 1. Proje Özeti

Bu projede, direnç antrenmanlarındaki **22 temel egzersiz sınıfı** (Göğüs, Sırt, Omuz, Ön Kol, Arka Kol, Bacak, Kalça ve Karın/Core hareketleri) için kayıtlı video dosyaları ve canlı kamera akışları üzerinden analiz yapılarak **tekrar (rep) sayısının otomatik olarak hesaplanması**, **egzersiz sınıfının ve kamera kadrajının (`FRONT` / `REAR` / `SIDE_LEFT` / `SIDE_RIGHT`) tanınması** ve **bölgesel biyomekanik form bozukluklarının tespit edilmesi** amaçlanmaktadır.

Sistem, Bitirme Projesi Kaynak ve Yöntem Raporu doğrultusunda **iki dönemli (iki aşamalı)** bir mühendislik mimarisi üzerine tasarlanmış; **v6.3** sürümünde ise **İki Katmanlı Derin Öğrenme** (Katman 1 ön eğitimli poz kestirim modelleri + Katman 2 **1.553 kalite ayıklamalı Kaggle klip + 24 ham pozlu salon videosu = 1.577 video / 422.083 kare** ile eğitilen 22-sınıflı 5-Fold Ensemble PyTorch modelleri) ve **5 Modüllü** bir masaüstü uygulamasına dönüştürülmüştür:

1. **1. Dönem — Video İşleme Boru Hattı, 3NF SQLite Veritabanı ve Zaman Serisi Analizi:**
   - Sisteme yüklenen dikey (`9:16`) veya yatay (`16:9`) antrenman video dosyalarından (`OpenCV`) kareler okunur ve derin öğrenme tabanlı poz tahmin modelleriyle 3 boyutlu iskelet koordinatları çıkarılır.
   - Çıkarılan meta veriler, kare zaman damgaları, eklem koordinatları ve trigonometrik (`atan2`) açı serileri **3. Normal Form (3NF)** kurallarına göre tasarlanmış SQLite veritabanına (`antrenman_analiz.db`) toplu (*batch*) olarak kaydedilir.
   - Kaydedilen açı sinyalleri üzerinde hareketli ortalama (*Moving Average*) ve `scipy.signal.find_peaks` algoritmaları uygulanarak tekrar sayımı ve form doğruluk puanlaması yapılır.
2. **2. Dönem — `threading` Tabanlı Canlı Kamera, Çoklu Kaynaklı PyTorch 5-Fold Eğitimi ve Anlık Form Geri Bildirimi:**
   - Dosya okuma yapısından gerçek zamanlı web kamerası (`WebCam`) akışına geçilerek, tampon (*buffer*) şişmesini ve görüntü gecikmesini (*latency*) en aza indirmek amacıyla **üretici-tüketici (*Producer-Consumer*) `threading` mimarisi** (`LiveCameraThreadingSystem`) ve Tkinter/OpenCV masaüstü arayüzü (`kas_analiz_arayuzu.py`) geliştirilmiştir.
   - `1.577` video / `422.083` karelik tam-vücut biyomekanik zaman serisi (`32` izotropik kanal + `12` form özniteliği) üzerinde **Model A (`ExerciseClassifierNet` v6.3 — 5-Fold Ensemble, 22 Sınıf)** ve **Model B (`FormQualityClassifierNet` — 60 Epoch, 44 Öznitelik)** eğitilmiş ve **Modül 5 (`TrainedModelInferenceAgent`)** ile gerçek zamanlı çıkarım boru hattına entegre edilmiştir.
   - Canlı akışta ve kayıtlı videolarda doğru eklemler parlak **YEŞİL**, biyomekanik sınırı ihlal eden uzuvlar (bel/gövde eğimi, T-Press omuz sıkışması, sehpada bel köprüleme, yarım tekrar/önkol sapması, kürek/curl salınımı, Plank/Şınav kalça sarkması, Squat çökmesi, Deadlift bel kapanması) ise bölgesel **KIRMIZI** renk ile anlık olarak ekrana çizilir (*render*).

---

## 2. Sistem Akışı ve Çoklu Model / Modül Mimarisi

### 2.1 Temel Teknik İşlem Akışı

Kullanıcının antrenman verisi sistem içerisinde aşağıdaki uçtan uca teknik adımlardan geçer:

1. **Veri Girişi:** Kullanıcı 1. dönemde video dosyasını (`.mp4`) yükler veya 2. dönemde canlı kamera karşısında egzersizi gerçekleştirir.
2. **Kare Okuma ve Renk Dönüşümü:** `OpenCV` kütüphanesi ile video kareleri (*frames*) okunur, EXIF/yönelim düzeltmesi uygulanır ve `RGB` formatına dönüştürülür.
3. **3B İskelet ve Görünürlük Çıkarımı (Katman 1):** MediaPipe Pose (**BlazePose**) ve **YOLOv11s-Pose** modelleri kullanılarak her kare için **33 eklem noktasının** (*landmark*) 3 boyutlu uzaysal koordinatları $(x, y, z)$ ve görünürlük (*visibility*) güven skorları çıkarılır.
4. **Filtreleme ve Optimizasyon:** Düşük güvenilirlik skoruna sahip koordinatlar görünürlük filtresinden geçirilir; performans optimizasyonu için gerektiğinde kare atlama (*frame skipping*) uygulanır.
5. **Trigonometrik İç Açı Hesaplama:** `atan2` fonksiyonu kullanılarak en-boy oranı (*aspect ratio*) düzeltmeli kritik eklem noktaları arasındaki iç açılar (omuz, dirsek, göğüs açıklığı, kalça-gövde, diz-ayak bileği) hesaplanır.
6. **3NF Veritabanı Kaydı:** Elde edilen video meta verileri, kare indeksleri, eklem koordinatları ve eklem açıları SQLite veritabanında 3NF kurallarına uygun tablolarda (`videos`, `frames`, `keypoints`, `angles`) saklanır.
7. **Zaman Serisi Tekrar Sayımı & Katman 2 PyTorch 5-Fold Çıkarımı:** Zaman serisi halindeki filtrelenmiş açı verileri üzerinde `scipy.signal.find_peaks` ile tepe/çukur noktaları bulunarak tekrar (*rep*) sayısı hesaplanırken, **Modül 5 (`TrainedModelInferenceAgent`)** **32 ve 44 boyutlu** izotropik biyomekanik öznitelik matrisi üzerinden **5-Fold Ensemble** PyTorch modelleriyle **22 egzersiz sınıfı** ve kare bazlı form olasılıklarını üretir.
8. **Görsel Form Geri Bildirimi:** Anatomik eşik değerleri ve PyTorch model çıktıları baz alınarak formun doğruluğu değerlendirilir; işlenmiş video dosyası üzerine (`islenmis_*.mp4`) veya masaüstü arayüzde anlık yeşil/kırmızı iskelet, açı yayları (`OMUZ:`, `BEL:`, `YARIM:`), zaman çizelgesi ve epoch raporlama ekranları üzerinden gösterilir.

### 2.2 v6.3 İki Katmanlı Derin Öğrenme ve 5 Modüllü Mimari

```mermaid
flowchart TD
    A["Video Dosyasi / Canli Kamera (OpenCV)"] --> B["Modul 1: Ana Sporcu Secici (YOLOv11s-Pose)"]
    B -->|"Alan + Merkez + Zamansal IoU ile ROI"| C["Modul 2: Katman 1 Sensor Fuzyonu"]
    B1["YOLOv11s-Pose (MS COCO 300 Epoch, 17 Eklem)"] --> C
    B2["MediaPipe PoseLandmarker (BlazePose 33 Eklem)"] --> C
    C -->|"Guven Agirlikli Fuzyon + Moving Average"| D["Modul 3: Kinematik Kadraj ve Kural Tabanli Tanim"]
    D -->|"FRONT / REAR / SIDE_LEFT / SIDE_RIGHT"| E["Trigonometrik Aci (atan2) & scipy.signal.find_peaks"]
    C -->|"32 & 44 Boyutlu Izotropik Oznitelik Matrisi"| F["Modul 5: Katman 2 PyTorch 5-Fold Ensemble"]
    F1["Model A: 5-Fold ResTCN + SE + BiGRU + Attention (22 Sinif)"] --> F
    F2["Model B: FormQualityClassifierNet (60 Epoch, 44-Ozellik MLP)"] --> F
    E --> G["Modul 4: 22-Sinif Bolgesel Form Denetimi & Olasilik Fuzyonu"]
    F -->|"Entropi Agirlikli Video Olasiligi + ML Form Skoru"| G
    G --> H[("3NF SQLite Veritabani (videos, frames, keypoints, angles)")]
    G --> I["Tkinter Masaustu Arayuzu v6.3 (Canli Analiz, DB Browser, Epoch Raporu)"]
```

| Modül / Aşama | Sınıf / Bileşen | Görevi ve Teknik Katkısı |
|---|---|---|
| **Modül 1 — Ana Sporcu Seçici** | `ForegroundSubjectSelectorAgent` (`yolo11s-pose.pt`) | Spor salonundaki arka plan kişilerini ve ayna yansımalarını **Alan Oranı + Merkez Yakınlığı + Zamansal IoU** skorlamasıyla eler. Yan çekimlerde ağır dambıl plakaları yüzü kapatsa bile tüm vücut silüetinden ana sporcuya kilitlenir. |
| **Modül 2 — Sensör Füzyon ve Yumuşatma** | `PoseAndKinematicPipeline` (`YOLOv11s-Pose` + `pose_landmarker_full.task`) | Ana sporcunun ROI kutusu içinde MediaPipe 33 eklem noktasını çıkarır, YOLOv11s-Pose (17 nokta) ile güven ağırlıklı birleştirir (yatay pozlarda YOLO baskın füzyon uygular) ve kısa pencereli hareketli ortalama filtresi ile eklem çizgilerindeki yüksek frekanslı titremeyi azaltır. |
| **Modül 3 — Kinematik Kadraj ve Hareket Tanıma** | `ExerciseActionRecognitionAgent` | Bilek-omuz/burun dikey konumu, omuz `X` düzeni + baş görünürlüğü, yatay kol açıklığı, gövde eğimi ve `z` derinliği üzerinden kamera açısını (`FRONT`, `REAR`, `SIDE_LEFT`, `SIDE_RIGHT`) ve kural tabanlı hareket etiketini çıkarır. |
| **Modül 4 — Bölgesel Form ve Tekrar Sayma** | `_evaluate_biomechanical_form` & `count_repetitions_find_peaks` | 22 hareketin tamamı için birincil eklem açısı üzerinde açı yayı (*arc*) çizer, yan çekimde kameraya yakın kol/bacağı önceliklendirir ve yalnızca ihlal edilen uzvu (gövde/bel eğimi, T-Press, bel köprüleme, yarım tekrar, kürek/curl salınımı, Plank/Şınav sarkması, Squat çökmesi, Deadlift bel kapanması) **KIRMIZI** boyar. |
| **Modül 5 — Katman 2 PyTorch Ensemble Modülü** | `TrainedModelInferenceAgent` (`egzersiz_siniflandirma_modeli.pt`) | **1.577 video / 422.083 kare** üzerinde eğitilmiş **Model A (22 Sınıf 5-Fold `Inception-ResTCN + SE + BiGRU + Attention`)** ve **Model B (60 Epoch 44-Öznitelik Form MLP)** ağlarını yükler; entropi keskinliği ağırlıklı pencere toplamayla egzersiz sınıfını ve kare bazlı form skorunu üretir. |

---

## 3. Yöntem

### 3.1 İskelet Tespiti ve Koordinat Çıkarma

Ana yöntem olarak hafif ve CPU üzerinde yüksek performans veren **MediaPipe Pose (BlazePose)** mimarisi kullanılmaktadır. Model, insan vücudunun burun, omuz, dirsek, el bileği, kalça, diz ve ayak bileği dâhil **33 ana eklem noktasını** normalize $(x, y, z)$ koordinatlarıyla tespit eder.

- **Görünürlük Eşik Filtresi (`visibility > 0.75`):** Bitirme Projesi Raporu Bölüm 3.1 uyarınca, antrenman sırasında kadraj dışına çıkan veya ağırlık/makine arkasında kalan uzuvların yarattığı gürültüyü engellemek amacıyla yüksek güvenilirlik referansı olarak `visibility > 0.75` eşiği esas alınır.
- **v3.0/v4.0 Hibrit Tamamlama:** Çoklu model (`HYBRID`) modunda ise `YOLOv11-Pose` ile ana sporcu ROI'si izole edilip örtülen eklemler anatomik oranlar ve komşu kare interpolasyonuyla desteklendiği için sistem `visibility_threshold = 0.55` alt sınırından itibaren kararlı çalışabilmektedir (`DatabaseManager` katmanında yalnızca `vis > 0.75` olan yüksek güvenli eklemler kaydedilir).

### 3.2 Sinyal İşleme ve Tekrar Sayma

Her karedeki kritik eklemler $\mathbf{a}, \mathbf{b}, \mathbf{c}$ arasındaki gerçek 2B iç açı, en-boy oranı ($h/w$) düzeltmesiyle `calculate_angle_atan2` fonksiyonu üzerinden hesaplanır:

$$\theta = \left| \operatorname{atan2}(c_y - b_y,\, c_x - b_x) - \operatorname{atan2}(a_y - b_y,\, a_x - b_x) \right| \cdot \frac{180^\circ}{\pi}$$

1. **Gürültü Arındırma (`Moving Average`):** Ham açı zaman serisindeki piksel ve tahmin titremelerini gidermek için kenar dolgulu (*edge-padded*) hareketli ortalama filtresi (`moving_average_filter`, varsayılan pencere boyutu `window_size = 9`) uygulanır.
2. **Tepe ve Çukur Bulma (`scipy.signal.find_peaks`):** Yumuşatılmış açı sinyali üzerinde `find_peaks(smoothed_angle, distance=min_distance, prominence=prom)` ile ekstansiyon tepe noktaları, `-smoothed_angle` üzerinde ise fleksiyon çukur noktaları tespit edilir. Minimum tekrar süresi (`min_rep_duration_sec`) ve hareket açıklığına (*ROM*) uyarlanan dinamik `prominence` eşiği sayesinde mikro titremelerin yanlış tekrar olarak sayılması önlenir.

### 3.3 Kural Tabanlı Bölgesel Form Analizi

Temel form denetimi için biyomekanik ve anatomik açı eşikleri kural tabanlı olarak uygulanır (raporda belirtilen örnek *Squat* diz açısı $< 90^\circ$ veya bel açısının bozulması kuralları dâhil):

- **Bel / Gövde Stabilitesi İhlali:** Ayakta itişlerde `hip_torso_angle < 150°` altına düştüğünde (`VID20261026140133.mp4` Min: `125.0°`) yalnızca **bel/gövde uzuvları KIRMIZI** renkle işaretlenir (oturarak yapılan *Seated Triceps Dip* gibi hareketlerde false-positive engellenir).
- **Göğüs İtiş — T-Press / Omuz Sıkışma Riski (`FRONT`):** İniş fazında dirseklerin aşırı açılarak omuz abduksiyonunun güvenli sınırı aşması (`VID20261127132358.mp4`) kollar üzerinde KIRMIZI renk + `OMUZ: XXdeg` yay etiketiyle işaretlenir.
- **Göğüs İtiş — Kalça Kaldırma / Bel Köprüleme (`SIDE`):** Eğimli sehpa itişinde kalça ve gövdenin sehpadan kalkması (`VID20261127135107.mp4`) gövde/bel uzuvlarını KIRMIZI + `BEL: XXdeg` etiketiyle işaretler.
- **Düz Bench — Yarım Tekrar (Yetersiz ROM) & Önkol Hiza Sapması:** Barın göğse inmeden dönülmesi veya önkolun dikey eksenden sapması (`VID20261127135016.mp4`) kolları KIRMIZI + `YARIM: XXdeg` etiketiyle işaretler.
- **Sırt Kürek — Aşırı Gövde Salınımı (`Seated Row`):** Gövdenin öne-arkaya kontrolsüz savrulması (`VID20261127131445.mp4`) gövde/bel uzvunu KIRMIZI işaretler.
- **Sağ–Sol Kol Simetri Sapması (`FRONT` / `REAR`) & Kontrolsüz Tempo:** Sağ-sol kol sapması (`> 14.5°`) ve ani ivmelenmeler otomatik raporlanır.
- **İkinci Aşama Genişletmesi (v6.3 ile Tamamlandı):** Toplanan zaman serisi açı, koordinat, önkol/omuz ve yerel pencere verilerinden **32 boyutlu** tam-vücut hareket özniteliği ve **44 boyutlu** biyomekanik form öznitelik matrisi çıkarılarak **Bölüm 6**'da ayrıntılandırılan PyTorch derin öğrenme modellerinin (`ExerciseClassifierNet` ve `FormQualityClassifierNet`) eğitimine girdi sağlanmıştır.

### 3.4 Veri Seti Kaynakları ve Lisans Bilgisi

Katman 2 modellerinin eğitiminde ve testinde kullanılan açık veri setlerinin kaynak, sürüm ve lisans bilgileri aşağıdadır:

| Veri Seti | Kaynak (Kaggle Slug) | Lisans | İndirme Tarihi | Kullanım Kapsamı ve Lisans Notu |
|---|---|---|---|---|
| **Gym Workout / Exercises Video** | `philosopher0808/gym-workoutexercises-video` | **CC BY-NC-SA 4.0** | `2026-12-01` | Ana 22 sınıflı `verified_data` (`data_btc_10s`, `data_crawl_10s`) ve `test/test` klipleri. CC BY-NC-SA 4.0, atıf ve ShareAlike koşuluyla akademik/ticari olmayan araştırma ve yayına izin verir; ticari kullanıma izin vermez. |
| **Workout / Exercises Video** | `hasyimabdillah/workoutfitness-video` | **CC BY-NC-SA 4.0** | `2026-12-01` | Yardımcı referans/sınıf doğrulaması (`spordataset2`); eğitim/değerlendirme sızıntısı riskine karşı Model A eğitim havuzundan hariç tutulmuştur. |
| **Yerel Salon Veri Seti (24 Video)** | Proje İçi Kürasyonlu Kayıtlar (`gym_videos_meta.csv`) | Proje İçi Akademik Kayıt | `2026-10` – `2026-11` | Kişisel mahremiyet gereği ham videolar (`.mp4`) GitHub deposuna konmaz (`.gitignore`); yalnızca anonim keypoint/açı özetleri ve meta şablonu ([experiments/asama1/gym_videos_meta.csv](experiments/asama1/gym_videos_meta.csv)) paylaşılır. |

---

## 4. 3NF Veritabanı Şeması ve ER Diyagramı

Projenin SQLite veritabanı (`antrenman_analiz.db`), veri tekrarını ve güncelleme anomalilerini ortadan kaldırmak amacıyla **Üçüncü Normal Form (3NF)** kurallarına göre dört ilişkisel tablo (`videos`, `frames`, `keypoints`, `angles`) hâlinde tasarlanmıştır. Tam SQL tanımları [schema_3nf.sql](schema_3nf.sql) dosyasındadır.

```mermaid
erDiagram
    videos ||--o{ frames : "icerir (ON DELETE CASCADE)"
    frames ||--o{ keypoints : "barindirir (ON DELETE CASCADE)"
    frames ||--o{ angles : "hesaplar (ON DELETE CASCADE)"

    videos {
        INTEGER video_id PK
        TEXT filename UK
        REAL fps
        INTEGER total_frames
        INTEGER processed_frames
        REAL duration_sec
        TEXT predicted_exercise
        REAL confidence
        INTEGER rep_count
        TEXT primary_joint
        REAL rom_deg
        REAL form_score
        TEXT form_status
        TEXT warnings
        TIMESTAMP created_at
    }

    frames {
        INTEGER frame_id PK
        INTEGER video_id FK
        INTEGER frame_index
        REAL timestamp_sec
    }

    keypoints {
        INTEGER keypoint_id PK
        INTEGER frame_id FK
        INTEGER landmark_id
        REAL x
        REAL y
        REAL z
        REAL visibility
    }

    angles {
        INTEGER angle_id PK
        INTEGER frame_id FK
        TEXT joint_name
        REAL raw_angle_deg
        REAL smoothed_angle_deg
        INTEGER is_valid_form
    }
```

### Veritabanı Bütünlüğü ve Güncel Kayıt İstatistikleri

- **İlişkisel Bütünlük:** `PRAGMA foreign_keys = ON;` ile aktif edilen `FOREIGN KEY` kısıtları ve `ON DELETE CASCADE` kuralı sayesinde bir video silindiğinde ona bağlı tüm kareler, eklem noktaları ve açı kayıtları tutarlı biçimde temizlenir.
- **Sorgu İndeksleri:** `idx_frames_video`, `idx_keypoints_frame` ve `idx_angles_frame` indeksleri zaman serisi sorgularını hızlandırır.
- **Mevcut `antrenman_analiz.db` Hacmi (`39.16 MB` — Kaynak: `scripts/asama1_export_db_table.py` → `experiments/asama1/db_stats_summary.csv`):**
  - `videos`: **24** antrenman videosu özeti (8 Egzersiz Sınıfı)
  - `frames`: **19.619** zaman damgalı video karesi
  - `keypoints`: **555.152** adet 3B eklem koordinatı (`visibility > 0.75`)
  - `angles`: **98.095** adet trigonometrik (`atan2`) ve filtrelenmiş açı kaydı (toplam `1.713` hatalı form karesi)

---

## 5. Deneysel Sonuçlar (24 Antrenman Videosu) ve Zaman Serisi Analizi

Depodaki temiz `antrenman_analiz.db` (24 salon videosu) üzerinden `python scripts/asama1_export_db_table.py` komutu ile üretilen tablo aşağıdadır ([experiments/asama1/bolum5_db_tablo.csv](experiments/asama1/bolum5_db_tablo.csv)). Tablodaki **"Algılanan Egzersiz (Kural Tabanlı Modül 3 Çıktısı)"** sütunu, Katman 1 iskelet çıkarımı üzerine çalışan kural tabanlı `ExerciseActionRecognitionAgent` (Modül 3) etiketini göstermektedir.

| # | Video Dosyası | Kadraj | Algılanan Egzersiz (Kural Tabanlı Modül 3 Çıktısı) | Eklem | Tekrar | ROM | Toplam Kare | Hatalı Kare | Doğruluk (%) ve Biyomekanik Durum |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `VID20261012132043.mp4` | `FRONT` | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 3 | 92.0° | 322 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 2 | `VID20261012132100.mp4` | `SIDE_RIGHT` | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 2 | 99.0° | 135 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 3 | `VID20261016125135.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 2 | 147.6° | 370 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 4 | `VID20261016125156.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 2 | 158.6° | 296 | 1 | **%99.7 Doğru / %0.3 Hatalı** — 1 kare (Dirsekler Aşırı Açık / Omuz Sıkışma Riski (T-Press)) |
| 5 | `VID20261016125216.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 1 | 135.1° | 254 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 6 | `VID20261016130540.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 3 | 158.0° | 434 | 14 | **%96.8 Doğru / %3.2 Hatalı** — 14 kare (Dirsekler Aşırı Açık / Omuz Sıkışma Riski (T-Press)) |
| 7 | `VID20261016130849.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 11 | 173.3° | 928 | 19 | **%98.0 Doğru / %2.0 Hatalı** — 19 kare (Kalça Sehpadan Kalktı / Bel Köprüleme) |
| 8 | `VID20261016132744.mp4` | `FRONT` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 | 104.9° | 318 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 9 | `VID20261016132804.mp4` | `SIDE_RIGHT` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 | 172.1° | 334 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 10 | `VID20261026140055.mp4` | `SIDE_LEFT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 4 | 80.3° | 275 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 11 | `VID20261026140133.mp4` | `SIDE_RIGHT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 2 | 159.5° | 269 | 87 | **%67.7 Doğru / %32.3 Hatalı** — 87 kare (Bel/Gövde Eğimi İhlali) |
| 12 | `VID20261026140145.mp4` | `SIDE_RIGHT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 7 | 95.7° | 646 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 13 | `VID20261127130158.mp4` | `REAR` | Lat Pulldown (Sırt Çekiş) | `elbow_angle` | 6 | 124.1° | 1637 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 14 | `VID20261127130924.mp4` | `REAR` | Lat Pulldown (Sırt Çekiş) | `elbow_angle` | 4 | 163.9° | 964 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 15 | `VID20261127131445.mp4` | `SIDE_LEFT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 7 | 97.4° | 1235 | 371 | **%70.0 Doğru / %30.0 Hatalı** — 371 kare (Aşırı Gövde Salınımı / Bel Yuvarlama) |
| 16 | `VID20261127132201.mp4` | `SIDE_LEFT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 3 | 100.6° | 725 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 17 | `VID20261127132233.mp4` | `REAR` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 3 | 115.8° | 933 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 18 | `VID20261127132306.mp4` | `FRONT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 5 | 50.1° | 957 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 19 | `VID20261127132358.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 6 | 106.1° | 940 | 331 | **%64.8 Doğru / %35.2 Hatalı** — 331 kare (Dirsekler Aşırı Açık / Omuz Sıkışma Riski (T-Press)) |
| 20 | `VID20261127133109.mp4` | `SIDE_RIGHT` | Dumbbell Bicep / Hammer Curl (Ön Kol Bükme) | `elbow_angle` | 5 | 156.6° | 2216 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |
| 21 | `VID20261127134405.mp4` | `SIDE_RIGHT` | Dumbbell Bicep / Hammer Curl (Ön Kol Bükme) | `elbow_angle` | 5 | 145.9° | 1641 | 40 | **%97.6 Doğru / %2.4 Hatalı** — 40 kare (Bel/Gövde Eğimi İhlali) |
| 22 | `VID20261127135016.mp4` | `SIDE_LEFT` | Flat Barbell Bench Press (Düz Sehpa Göğüs İtiş) | `elbow_angle` | 10 | 141.4° | 1706 | 403 | **%76.4 Doğru / %23.6 Hatalı** — 403 kare (Yarım Tekrar (Yetersiz ROM) veya Önkol Hiza Bozulması) |
| 23 | `VID20261127135107.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 6 | 175.8° | 1445 | 447 | **%69.1 Doğru / %30.9 Hatalı** — 447 kare (Kalça Sehpadan Kalktı / Bel Köprüleme) |
| 24 | `VID20261127135356.mp4` | `SIDE_LEFT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 2 | 91.5° | 639 | 0 | **%100.0 Doğru** — İdeal Biyomekanik Form |

### Zaman Serisi Açı Eğrileri ve Tepe Noktası Analiz Panosu

Aşağıdaki görsel, `plot_analysis_dashboard.py` tarafından doğrudan `antrenman_analiz.db` veritabanındaki 24 videonun ham (`raw_angle_deg`) ve hareketli ortalama (`smoothed_angle_deg`) sinyalleri üzerinden üretilmiştir; tepe (*peak*), çukur (*trough*) ve kırmızı form bozulması bölgelerini göstermektedir:

![24 Antrenman Videosu Zaman Serisi ve Tepe Noktası Analizi](spor_algilama_zaman_serisi_analizi.png)

---

## 6. Katman 2 — Çoklu Kaynaklı PyTorch Derin Öğrenme Modelleri (`egitim_ve_degerlendirme.py`)

### 6.1 İki Katmanlı Derin Öğrenme Mimarisi (v6.3)

Sistem, tek bir hazır model kullanmak yerine **iki katmanlı (hiyerarşik) bir derin öğrenme mimarisi** uygular:

1. **Katman 1 — Ön Eğitimli Poz Kestirimi (*Pre-trained Pose Estimation*):**
   - **YOLOv11s-Pose (`yolo11s-pose.pt`, CUDA FP16) / YOLOv11n-Pose:** **MS COCO Keypoints** veri seti üzerinde **300 Epoch** ön eğitimli 17 eklemli ağ; salondaki arka plan kişilerini eleyerek ana sporcu ROI'sini seçer. Yatay/sırtüstü egzersizlerde (Bench Press, Decline/Incline Bench, Push-Up, Plank, Hip Thrust) YOLOv11 baskın sensör füzyonuyla MediaPipe kaymasını engeller.
   - **MediaPipe PoseLandmarker (`pose_landmarker_full.task`):** **BlazePose** mimarisiyle 33 adet 3 boyutlu eklem noktasını $(x, y, z, \text{visibility} > 0.75)$ çıkarır.
2. **Veri Kalitesi Ayıklama (`veri_seti_ayikla.py`) & Ortak İzotropik Öznitelik Köprüsü (*Tutarlı Eğitim-Çıkarım Hizalaması*):**
   - `toplu_egitim_hazirla.py` (Kaggle `verified_data` + resmi `test/test`) verisindeki `< 360p`, `< 2.0 sn`, düşük tespit oranı (`< %70`) ve aşırı iskelet gürültülü (`79` klip) kayıtlar `quality_manifest.json` ile dışlanarak temizlenen **1.553 önbellek videosu** (`1.492` temiz eğitim + `61` resmi test) ile `user_gym_raw` ham pose önbelleğinden gelen **24 salon videomuz** (`422.083` toplam kare) birleştirilir; veritabanı sızıntı korumasıyla dış test klipleri eğitime alınmaz.
   - Hem eğitim (`egitim_ve_degerlendirme.py`) hem de canlı çıkarım (`TrainedModelInferenceAgent`) aynı `extract_biomechanical_feature_matrix` (**32 boyut**, gerçek video `aspect_hw` izotropik ölçeklemeli tam-vücut kanalları), `resample_features_to_target_fps` (**20 FPS normalize**) ve `extract_form_feature_matrix` (**44 boyut**) fonksiyonlarını kullanır. Aşama 1'de salon videolarının da veritabanı `visibility > 0.75` filtresi ve sabit `1.7778` en-boy oranı yerine doğrudan ham keypoint + gerçek `aspect_hw` ile işlenmesi sağlanmıştır (kanal bazlı farklar: [experiments/asama1/feature_diff.csv](experiments/asama1/feature_diff.csv)).
3. **Katman 2 — PyTorch v6.3 Modelleri (`experiments/asama1/run_clean24_raw/egzersiz_siniflandirma_modeli.pt`, `8.99 MB`):**
   - **Model A (`ExerciseClassifierNet` v6.3 — 5-Fold GPU Ensemble):** 20-FPS normalize kayan zaman pencereleri üzerinden **22 egzersiz sınıfını** tanıyan `Multi-Scale Inception-1D + Dilated SE-ResTCN + 1-Layer BiGRU + Temporal Attention + İstatistik MLP` ağı.
   - **Model B (`FormQualityClassifierNet`):** Kare bazlı **44** biyomekanik ve yerel pencere özniteliği üzerinden doğru/hatalı form sınıflandırması yapan **60-Epoch** `LayerNorm + GELU` MLP ağı.

```mermaid
flowchart LR
    L1["Katman 1: Pre-trained Modeller\n(YOLOv11s-Pose CUDA FP16\n+ MediaPipe BlazePose 33 Landmark)"] --> DATA["Kalite Ayiklamali Veri Havuzu\n1.553 Temiz Kaggle + 24 Ham Pozlu Salon Videosu\n(Sifir DB & Raw-Data Sizintisi)"]
    DATA --> FE["Ortak Izotropik Oznitelik Cikarimi\n32 Tam-Vucut + 12 Form Ek Oznitelik\n(20 FPS Normalize, Gercek En-Boy Orani)"]
    FE -->|"32 Kanal + Hiz Farki dx\nwindow=60, stride=10 / infer=6"| MA["Katman 2 - Model A (22 Sinif)\n5-Fold Stratified GPU Ensemble\n(Inception-1D + SE-ResTCN + BiGRU + Attn)"]
    FE -->|"44 Biyomekanik + Pencere Ozniteligi\nClass-Weighted Loss"| MB["Katman 2 - Model B\nFormQualityClassifierNet\n(60 Epoch, LayerNorm + GELU MLP)"]
    MA --> PT["egzersiz_siniflandirma_modeli.pt\n(Modul 5: TrainedModelInferenceAgent)"]
    MB --> PT
```

### 6.2 Model A (`ExerciseClassifierNet` v6.3 — 22 Sınıf, 5-Fold Stratified GPU Ensemble)

> Tüm tablo ve metrikler `python egitim_ve_degerlendirme.py --output-dir experiments/asama1/run_clean24_raw --folds 5 --epochs-a 80 --epochs-b 60` koşusu ve `python scripts/asama1_export_metrics_csv.py` betiğiyle ([experiments/asama1/asama1_metrics_summary.csv](experiments/asama1/asama1_metrics_summary.csv)) üretilmiştir. V6.3 temel sürümündeki `29` → `24` veritabanı farkı [experiments/asama1/veritabani_fark_notu.md](experiments/asama1/veritabani_fark_notu.md) dosyasında belgelenmiştir.

- **Mimari Tasarım:** 32 tam-vücut izotropik kanal (`xv`) ile birinci dereceden zamansal hız farkı (`dx`) birleştirilerek (`64` giriş kanalı) iki paralel koldan işlenir:
  1. **Çok Ölçekli Zamansal Omurga:** Paralel `Conv1d(k=3, 7, 13)` *Inception-1D* kök katmanı (`96` kanal) $\rightarrow$ 2 adet *Squeeze-and-Excitation* destekli genişletilmiş artık TCN bloğu (`dilation=2, 4`, `128` kanal) $\rightarrow$ 1-katmanlı çift yönlü `BiGRU(hidden=64)` $\rightarrow$ *Additive Temporal Attention + Mean + Max* havuzlama (`384 → 128`).
  2. **Pencere İstatistik MLP Kolu:** Zaman ekseninde `[mean, std, min, max, max-min, q25, q75, mean(|dx|)]` özetlerini (`32 × 8 = 256` boyut) işleyen `Linear(256 → 128) + LayerNorm + GELU + Dropout(0.42)` katmanı.
  - Birleştirilen `256` boyutlu temsil, `128 → 22` sınıflandırma başlığına aktarılır.
- **Sızıntısız Veri Bölme (*Zero Data Leakage*):**
  - `raw_data` ve `spordataset2` veri sızıntısını önlemek için tamamen hariç tutulmuştur.
  - **Eğitim & Doğrulama Havuzu (`1.492` Temiz Kaggle `verified_data` + `16` Salon Videosu):** `veri_seti_ayikla.py` ile kalitesi doğrulanan klipler 22 sınıf içinde **5-Fold Stratified** olarak bölünmüş, her katman (`Fold 1–5`) kendi normalizasyon istatistiğiyle RTX 3050 Ti GPU'da eğitilmiştir (`14.129` eğitim penceresi / `3.361` doğrulama penceresi); eğitimde *Temporal Speed Warp*, alt vücut kırpma simülasyonu, bakış açısı genişlik jitter'ı, *SpecAugment* ve *Mixup* uygulanmıştır.
  - **Bağımsız Held-Out Test Kümesi (`69` Görülmemiş Video — `3.543` Pencere):** `61` resmi Kaggle `test/test` videosu + `8` görülmemiş kendi salon videomuz (`132100`, `130540`, `135107`, `132744`, `130924`, `132201`, `134405`, `140055`) eğitim ve model seçimi boyunca hiç görülmeden **5-Fold Ensemble + Entropi Ağırlıklı Video Toplama** ile test edilmiştir.
- **Hiperparametreler:**
  - **Fold / Epoch:** `5-Fold Ensemble`, katman başına `80` Epoch (Seçilen en iyi katmanlar: **Fold 1 @ Ep 67 (%95.42 video)**, Fold 2 @ Ep 68 (%93.02), Fold 3 @ Ep 38 (%92.62), **Fold 4 @ Ep 50 (%94.24 — Best Fold)**, Fold 5 @ Ep 25 (%92.47); Toplam eğitim süresi: **`792.76 sn` / ~13.2 dk GPU**)
  - **Batch Size:** `128` | **Optimizasyon:** `AdamW (lr = 1.5e-3, weight_decay = 4e-2)` + `Warmup + CosineAnnealingLR` + `LabelSmoothing(0.08)`
  - **Kayan Pencere Parametreleri:** `window_size = 60`, `stride = 10` (çıkarım/test `stride = 6`), `target_fps = 20.0`, `dropout = 0.42`, `seed = 42`
- **Doğrulama ve Held-Out Test Başarımı:**
  - **Out-of-Fold (OOF) Doğrulama (1.492 Temiz Kaggle + 16 Salon):** Pencere Acc **%93.28** | Macro F1 **%92.66** *(Fold 1–5 Video Acc: **%95.42 / %93.02 / %92.62 / %94.24 / %92.47** — [experiments/asama1/model_a_fold_summary.csv](experiments/asama1/model_a_fold_summary.csv))*
  - **Held-Out Test Pencere Başarımı (3.543 Pencere):** Accuracy **%66.95** (`2.372 / 3.543`) | Macro Precision **%68.97** | Macro Recall **%71.77** | Macro F1 **%68.92**
  - **Held-Out Video Doğruluğu (69 Görülmemiş Video):** **Top-1: %81.2 (`56 / 69`)** | **Top-2: %94.2 (`65 / 69`)** | **Top-3: %95.7 (`66 / 69`)**
  - **Kendi Salon Testimiz (8 Görülmemiş Video):** **%87.5 (`7 / 8`)** | **Resmi Kaggle Test (`61` Video):** **%80.3 (`49 / 61`)**

#### Model A — 22 Sınıf Bazlı Held-Out Test Precision / Recall / F1-Score Tablosu (`experiments/asama1/model_a_per_class.csv`)

| Sınıf ID | Egzersiz Sınıfı | Destek (Test Penceresi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Bicep Curl** (`Barbell / Dumbbell Bicep Curl`) | 118 | %54.49 | %82.20 | %65.54 |
| `1` | **Bench Press** (`Flat Barbell Bench Press`) | 121 | %34.45 | %59.50 | %43.64 |
| `2` | **Chest Fly** (`Pec Deck / Machine Chest Fly`) | 257 | **%89.79** | %82.10 | **%85.77** |
| `3` | **Deadlift** (`Yerden Ağırlık Kaldırma`) | 228 | %43.63 | %49.56 | %46.41 |
| `4` | **Decline Bench** (`Eğimli Alt Göğüs İtiş`) | 205 | %43.93 | %37.07 | %40.21 |
| `5` | **Hammer Curl** (`Çekiç Tutuş Ön Kol`) | 206 | %62.90 | %75.73 | %68.72 |
| `6` | **Hip Thrust** (`Kalça İtiş`) | 169 | %83.05 | %86.98 | **%84.97** |
| `7` | **Incline Press** (`Üst Göğüs İtiş`) | 308 | %67.99 | %61.36 | %64.51 |
| `8` | **Lat Pulldown** (`Sırt Çekiş`) | 121 | %55.63 | %73.55 | %63.35 |
| `9` | **Lateral Raise** (`Omuz Yana Açış`) | 67 | **%91.78** | **%100.00** | **%95.71** |
| `10` | **Leg Extension** (`Ön Bacak Açış`) | 93 | **%92.08** | **%100.00** | **%95.88** |
| `11` | **Leg Raises** (`Alt Karın Bacak Kaldırma`) | 173 | %68.35 | %62.43 | %65.26 |
| `12` | **Plank** (`Karın/Core İzometrik Duruş`) | 81 | **%89.01** | **%100.00** | **%94.19** |
| `13` | **Pull-Up** (`Barfiks`) | 159 | %59.90 | %76.10 | %67.04 |
| `14` | **Push-Up** (`Şınav`) | 207 | %85.71 | %55.07 | %67.06 |
| `15` | **Romanian DL** (`Romanian Deadlift / RDL`) | 129 | %22.03 | %30.23 | %25.49 |
| `16` | **Russian Twist** (`Yan Karın Döndürme`) | 68 | %88.31 | **%100.00** | **%93.79** |
| `17` | **Shoulder Press** (`Omuz İtiş`) | 196 | %35.71 | %2.55 | %4.76 |
| `18` | **Squat** (`Çömelme`) | 143 | %86.79 | **%96.50** | **%91.39** |
| `19` | **T-Bar / Row** (`Sırt Kürek`) | 206 | %81.88 | %59.22 | %68.73 |
| `20` | **Tricep Pushdown** (`Arka Kol İtiş`) | 91 | %85.85 | **%100.00** | **%92.39** |
| `21` | **Tricep Dips** (`Arka Kol & Alt Göğüs Dips`) | 197 | **%94.09** | %88.83 | **%91.38** |
| — | **Macro Ortalama / Genel (3.543 Pencere)** | **3.543** | **%68.97** | **%71.77** | **%68.92** |

### 6.3 Model B (`FormQualityClassifierNet` — Biyomekanik Form Sınıflandırma MLP)

- **Mimari Tasarım:** **32** tam-vücut izotropik özniteliğe ek olarak omuz/kalça eğimi, dirsek asimetrisi ve genişlik oranı, gövde/kalça köprüleme sapması, işaretli kürek salınımı, omuz abduksiyonu ve yerel dirsek ROM penceresi (`local_min`, `local_max`, `local_rom`) dahil **44 kare bazlı biyomekanik öznitelik** girdi alır; 3 katmanlı `Linear(44 → 96 → 48 → 2) + LayerNorm + GELU + Dropout(0.25 / 0.20)` yapısı ile her kare için `Hatalı Form (0)` / `Doğru Form (1)` olasılığı üretir.
- **Sınıf Dengesizliği (*Class Imbalance*) ve Zamansal Blok Bölme (`24` Salon Videosu / `19.619` Kare):**
  - **Train Kümesi:** `14.180` kare (`884` Hatalı Form, `13.296` Doğru Form)
  - **Val Kümesi:** `5.439` kare (`829` Hatalı Form, `4.610` Doğru Form)
- **Hiperparametreler:**
  - **Epoch:** `60` (Seçilen en iyi checkpoint: **Epoch 22/60**)
  - **Batch Size:** `32` | **Optimizasyon:** `AdamW (lr = 1e-3, weight_decay = 3e-2)` + `CosineAnnealingLR`
  - **Kayıp Fonksiyonu:** `Class-Weighted CrossEntropyLoss`
- **Doğrulama Sonuçları (`experiments/asama1/model_b_per_class.csv`):**
  - **Val Accuracy:** **%91.03** (`4.951 / 5.439` doğru kare)
  - **Macro Precision:** **%86.55** | **Macro Recall:** **%75.76** | **Macro F1-Score:** **%79.75** (Weighted F1: `%90.25`)

#### Model B — Sınıf Bazlı Precision / Recall / F1-Score Tablosu

| Sınıf ID | Form Etiketi | Destek (Val Karesi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Hatalı Form (`0`)** | 829 | **%80.94** | **%53.80** | **%64.64** |
| `1` | **Doğru Form (`1`)** | 4.610 | **%92.16** | **%97.72** | **%94.86** |
| — | **Macro Ortalama / Genel (5.439 Kare)** | **5.439** | **%86.55** | **%75.76** | **%79.75** |

### 6.4 Eğitim Eğrileri ve Karmaşıklık Matrisleri (*Confusion Matrix* — 600 DPI)

Aşağıdaki **600 DPI** grafikler `egitim_ve_degerlendirme.py` tarafından `experiments/asama1/run_clean24_raw/model_egitim_metrikleri.json` kayıtlarından üretilmiştir (`v6.3-baseline` kök grafikleri karşılaştırma amacıyla korunmuştur):

![Epoch vs Loss ve Accuracy (v6.3, 600 DPI)](experiments/asama1/run_clean24_raw/egitim_epoch_loss_accuracy.png)

![Confusion Matrix (v6.3, 600 DPI)](experiments/asama1/run_clean24_raw/egitim_confusion_matrix.png)

### 6.5 Aşama 1 Tekrarlanabilirlik ve Denetim Eşlemesi (`Tablo → Betik → CSV`)

| Rapor / Tablo Bölümü | Üretici Komut / Betik | Çıktı CSV / Kayıt Dosyası |
|---|---|---|
| **Bölüm 4 DB Hacmi & Bölüm 5 Deneysel Tablo** | `python scripts/asama1_export_db_table.py` | [experiments/asama1/db_stats_summary.csv](experiments/asama1/db_stats_summary.csv), [experiments/asama1/bolum5_db_tablo.csv](experiments/asama1/bolum5_db_tablo.csv) |
| **Salon Videoları Teknik Meta & Şablonu** | `python scripts/asama1_build_gym_meta.py` | [experiments/asama1/gym_videos_meta.csv](experiments/asama1/gym_videos_meta.csv) |
| **Ham Pose vs Eski DB Öznitelik Farkı** | `python scripts/asama1_extract_gym_raw_cache.py` | [experiments/asama1/feature_diff.csv](experiments/asama1/feature_diff.csv) |
| **Bölüm 6 Model A & Model B Sonuçları** | `python egitim_ve_degerlendirme.py --output-dir experiments/asama1/run_clean24_raw --folds 5 --epochs-a 80 --epochs-b 60` + `python scripts/asama1_export_metrics_csv.py` | [experiments/asama1/asama1_metrics_summary.csv](experiments/asama1/asama1_metrics_summary.csv), [experiments/asama1/model_a_fold_summary.csv](experiments/asama1/model_a_fold_summary.csv), [experiments/asama1/model_a_per_class.csv](experiments/asama1/model_a_per_class.csv), [experiments/asama1/model_b_per_class.csv](experiments/asama1/model_b_per_class.csv) |
| **v6.3-baseline (29 vs 24 Video) Fark Notu** | Belgeleme | [experiments/asama1/veritabani_fark_notu.md](experiments/asama1/veritabani_fark_notu.md) |

### 6.6 Aşama 2 Özeti — Kaynak Gruplu CV (`StratifiedGroupKFold`), 6 Model × 5 Tohum ve Ablasyon

Eski klip düzeyli çapraz doğrulamadaki kaynak video sızıntısını ölçmek ve gidermek amacıyla `1.571` klip 64-bit pHash ile ham kaynak videolara eşleştirilmiş (`1.540/1.571` eşleşme, **854** benzersiz kaynak grubu; `61` resmi test videosunun **8**'inde eğitim kaynağı örtüşmesi tespit edilmiştir: [experiments/asama2/test_overlap.csv](experiments/asama2/test_overlap.csv)). Tüm bulgular [experiments/asama2/asama2_rapor.md](experiments/asama2/asama2_rapor.md) içinde raporlanmıştır:

- **Klip vs Kaynak Gruplu CV (5 Tohum Ortalaması, [experiments/asama2/cv_comparison_summary.csv](experiments/asama2/cv_comparison_summary.csv)):**
  - Klip düzeyli CV OOF video doğruluğunu **+6–8 puan** şişirmektedir (`TCN-BiGRU-Attn`: `%94.52` → **`%87.57 ± 0.63`**).
  - Kaynak gruplu CV'de **Biyomekanik ST-GCN (`%88.42 ± 0.61` OOF, `%76.39` Temiz 61 Test)** OOF doğruluğunda, **`LightGBM (256-Stat)` (`%80.29` Test69 / `%77.71 ± 0.80` Temiz 61 Test / `%96.52` Top-3)** ise dış testte en yüksek genelleme skorunu vermiştir.
- **Ablasyon Çalışması (3 Tohum, [experiments/asama2/ablation_summary.csv](experiments/asama2/ablation_summary.csv)):** Veri artırma kapatıldığında Temiz 61 Test doğruluğu `%76.5 → %73.2` (**-3.3 puan**), YOLO füzyonu kapatıldığında (`yalnız MediaPipe`) `%76.5 → %74.6` (**-1.9 puan**) düşmüştür.
- **600 DPI PNG + PDF Görselleri:**
  - [CV ve Ablasyon Karşılaştırması (600 DPI PNG)](experiments/asama2/cv_and_ablation_comparison_600dpi.png) | [PDF](experiments/asama2/cv_and_ablation_comparison_600dpi.pdf)
  - [Kaynak Gruplu OOF Karmaşıklık Matrisi (600 DPI PNG)](experiments/asama2/cm_oof_grouped_tcn_bigru_600dpi.png) | [PDF](experiments/asama2/cm_oof_grouped_tcn_bigru_600dpi.pdf)
  - [Dış Test Karmaşıklık Matrisi (600 DPI PNG)](experiments/asama2/cm_test_grouped_tcn_bigru_600dpi.png) | [PDF](experiments/asama2/cm_test_grouped_tcn_bigru_600dpi.pdf)

---

## 7. Masaüstü Programı (GUI v6.3) Kurulum ve Kullanım Kılavuzu

### 7.1 Gereksinimler

- **Python & GPU Ortamı:** `Python 3.13.5` | `CUDA 12.6` (`cuDNN 91002`) | `NVIDIA GeForce RTX 3050 Ti Laptop GPU`
- **Sabitlenmiş Kütüphaneler (`requirements.txt` — `==` sürümleri):**
  - `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126` (`--extra-index-url https://download.pytorch.org/whl/cu126`)
  - `mediapipe==1.2.2`, `ultralytics==8.3.166`, `opencv-python==5.0.0.93`
  - `numpy==2.5.4`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `joblib==1.6.0`, `matplotlib==3.11.2`, `pillow==13.0.0`
- **Model Ağırlıkları:**
  - Katman 1: `yolo11s-pose.pt`, `yolo11n-pose.pt` ve `pose_landmarker_full.task`
  - Katman 2: `egzersiz_siniflandirma_modeli.pt` (kök referans), [experiments/asama1/run_clean24_raw/egzersiz_siniflandirma_modeli.pt](experiments/asama1/run_clean24_raw/egzersiz_siniflandirma_modeli.pt) (Aşama 1), [experiments/asama2/model_a_grouped_seed42.pt](experiments/asama2/model_a_grouped_seed42.pt) (Aşama 2 kaynak gruplu Model A). Tam SHA-256 kayıtları [experiments/asama6/model_weights_registry.csv](experiments/asama6/model_weights_registry.csv) dosyasındadır.

### 7.2 Kurulum Adımları

```bash
# 1. Sanal ortam oluşturun ve aktif edin (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

### 7.3 Masaüstü Arayüzünü Başlatma (GUI v6.3)

Windows'ta CMD penceresi açmadan başlatmak için **`Kas_Analiz_Baslat.vbs`** (veya yedek terminal başlatıcı **`Baslat.bat`**) dosyasına çift tıklayabilir ya da terminalden aşağıdaki komutu çalıştırabilirsiniz:

```bash
python kas_analiz_arayuzu.py
```

#### Arayüz Kullanım Özellikleri (v6.3)

- **📂 Video Yükle ve Analiz Et:** Seçtiğiniz `.mp4` antrenman videosunu (dikey veya yatay) analiz eder, iskelet ve eklem açı yayını video üzerinde oynatır, alt zaman çizelgesinde (*timeline*) ve canlı açı grafiğinde tepe/çukur/hata bölgelerini gösterir. Ayrıca **Modül 5 (`TrainedModelInferenceAgent`)** aracılığıyla 22 sınıflı 5-Fold Ensemble modelinin tahminini, kas grubunu, güven oranını (`ml_confidence`) ve ML form skorunu (`ml_form_score`) rapor panelinde sunar.
- **🤖 Algılama Modeli Seçicisi:** Üst araç çubuğundan anlık olarak modeller arasında geçiş yapabilirsiniz:
  - **Hibrit (PyTorch + YOLOv11 + MediaPipe)** *(Önerilen — Katman 1 sensör füzyonu + Katman 2 PyTorch 5-Fold Ensemble çıkarımı)*
  - **YOLOv11-Pose**
  - **MediaPipe Tasks**
- **🧠 Model Eğitimi & Epoch Raporu (`TrainingReportWindow`):** Üst araç çubuğundaki **"🧠 Model Eğitimi & Epoch Raporu"** butonuyla açılan 3 sekmeli pencerede:
  1. *📈 Epoch vs. Loss & Accuracy Grafiği* (`egitim_epoch_loss_accuracy.png`)
  2. *🎯 Confusion Matrix & Etiket Dağılımı* (`egitim_confusion_matrix.png` — 22×22 + 2×2 matris ve Precision/Recall/F1 tablosu)
  3. *⚙️ Model Mimarisi & Yeniden Eğit* (Katman 1 ve Katman 2 özetleri ile **"🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit"** tek tıkla yeniden eğitim)
- **🗄️ 3NF Veritabanı Kayıtları & Dışa Aktar (`DatabaseBrowserWindow`):** `antrenman_analiz.db` içindeki `videos`, `frames`, `keypoints` ve `angles` tablolarını canlı inceleme ve CSV/SQL dışa aktarma penceresi.
- **🎥 Canlı Kamera (WebCam):** Web kamerası üzerinden `LiveCameraThreadingSystem` ile gerçek zamanlı iskelet tespiti ve anlık açı/form geri bildirimi başlatır.
- **💾 İşlenmiş Videoyu Kaydet:** İskelet, açı yayı ve biyomekanik uyarıların işlendiği videoyu `.mp4` olarak dışa aktarır.

### 7.4 Komut Satırı İşlemleri (Toplu Önbellek Çıkarımı, Ayıklama ve PyTorch 5-Fold GPU Eğitimi)

```bash
# 1. (Opsiyonel) Kaggle verified_data + official test videolarından checkpoint'li öznitelik önbelleği çıkarır
python toplu_egitim_hazirla.py --dataset-dir "C:\...\spordataset" --engine HYBRID --pose-stride 2 --workers 1

# 2. Düşük kaliteli (<360p, <2sn, düşük tespit, aşırı jitter) klipleri manifestoyla ayıklar
python veri_seti_ayikla.py

# 3. 24 salon videosunun ham pose özniteliklerini ve feature_diff.csv raporunu çıkarır
python scripts/asama1_extract_gym_raw_cache.py

# 4. 22 Sınıflı Model A (5-Fold GPU Ensemble, 80 Epoch) ve Model B (60 Epoch) PyTorch modellerini eğitir
python egitim_ve_degerlendirme.py --output-dir experiments/asama1/run_clean24_raw --epochs-a 80 --epochs-b 60 --folds 5

# 5. Aşama 1 CSV raporlarını yeniden üretir
python scripts/asama1_export_metrics_csv.py
python scripts/asama1_build_gym_meta.py
python scripts/asama1_export_db_table.py

# Windows'ta eğitimi tek tıkla sırayla çalıştırmak için:
Egitimi_Baslat.bat

# downloads/ klasöründeki videoları analiz edip antrenman_analiz.db veritabanına yazar
python kas_analiz_sistemi.py

# Veritabanındaki verilerden 24 videoluk zaman serisi analiz görselini üretir
python plot_analysis_dashboard.py
```

### 7.5 Proje Dosya Yapısı

```text
kas_analiz_projesi/
├── kas_analiz_arayuzu.py                  # Tkinter + OpenCV Masaüstü Görsel Analiz Arayüzü (v6.3)
├── kas_analiz_sistemi.py                  # İki Katmanlı Füzyon ve 5 Modüllü Analiz Çekirdeği (v6.2/v6.3)
├── toplu_egitim_hazirla.py                # Checkpoint/Resume & Seçici Yeniden Çıkarım Destekli Pose Çıkarıcı
├── veri_seti_ayikla.py                    # Veri Seti Kalite Denetimi ve Bozuk Klip Ayıklama Modülü (quality_manifest.json)
├── egitim_ve_degerlendirme.py             # Katman 2 PyTorch v6.3 5-Fold GPU Ensemble Eğitim & Değerlendirme Modülü
├── scripts/                               # Aşama 1, 2 ve 6 tekrarlanabilir CSV/deney/grafik/denetim betikleri
│   ├── asama1_*.py                        # Salon meta, DB tablosu, ham pose diff, metrik CSV betikleri
│   ├── asama2_*.py                        # pHash eşleme, test örtüşme, 72-koşulu benchmark, 600 DPI grafik, rapor
│   └── asama6_*.py                        # Ortam CSV, 600 DPI PDF ihracı, bölme/manifesto/ağırlık kaydı, gizlilik denetimi
├── experiments/
│   ├── asama1/                            # Aşama 1 CSV'leri, fark notu ve 600 DPI PNG+PDF clean24_raw çıktıları
│   ├── asama2/                            # Aşama 2 (72 koşu JSON'u, CSV'ler, 600 DPI PNG+PDF, asama2_rapor.md, model_a_grouped_seed42.pt)
│   └── asama6/                            # Teslim paketi (bölme CSV'leri, kalite manifestoları, ağırlık kaydı, ortam & gizlilik CSV'leri)
├── egzersiz_siniflandirma_modeli.pt       # Temel (v6.3-baseline) Eğitilmiş Model Ağırlıkları (8.99 MB)
├── model_egitim_metrikleri.json           # Temel (v6.3-baseline) Eğitim Metrikleri JSON'u
├── egitim_epoch_loss_accuracy.png         # Temel (v6.3-baseline) Epoch vs. Loss/Accuracy Grafiği
├── egitim_confusion_matrix.png            # Temel (v6.3-baseline) Karmaşıklık Matrisi Görseli
├── plot_analysis_dashboard.py             # 24 Videoluk Zaman Serisi ve Find-Peaks Analiz Panosu Üreticisi
├── schema_3nf.sql                         # 3NF SQLite Veritabanı Şeması (videos, frames, keypoints, angles)
├── antrenman_analiz.db                    # 24 Antrenman Videosunun İşlenmiş 3NF SQLite Veritabanı (19.619 Kare)
├── spor_algilama_zaman_serisi_analizi.png # 24 Videoluk Zaman Serisi ve Tepe Noktası Analiz Görseli
├── yolo11s-pose.pt                        # Katman 1: Ultralytics YOLOv11s-Pose Ana Model Ağırlığı (CUDA FP16)
├── yolo11n-pose.pt                        # Katman 1: Ultralytics YOLOv11n-Pose Yedek Model Ağırlığı
├── pose_landmarker_full.task              # Katman 1: MediaPipe BlazePose 33 Landmark Model Dosyası
├── requirements.txt                       # Python Kütüphane Bağımlılıkları (torch>=2.0.0 dahil)
├── Kas_Analiz_Baslat.vbs                  # Windows CMD Penceresiz Masaüstü Başlatıcı (v6.3)
├── app_icon.ico                           # Uygulama ve Masaüstü Kısayol İkonu
├── Baslat.bat                             # Windows Tek Tık Masaüstü Programı Başlatıcı (v6.3)
├── Egitimi_Baslat.bat                     # Windows Tek Tık Yerel Veri Çıkarımı + PyTorch Eğitim Başlatıcısı
├── GitHub_Yukle.bat                       # Windows Tek Tık GitHub Yükleme Betiği
├── .gitignore                             # Git Hariç Tutma Kuralları (venv, dataset_cache_v6/, _local_backups/ ve büyük MP4'ler hariç)
└── README.md                              # Bitirme Projesi Akademik ve Teknik Dokümantasyonu (v6.3)
```

---

## 8. GitHub'a Yükleme

Bu projeyi kendi GitHub hesabınıza aktarmak için **`GitHub_Yukle.bat`** betiğini çalıştırabilirsiniz.

---

## 9. Aşama 6 — Tekrarlanabilirlik, Sürüm ve Teslim Eşlemesi

Depodaki her sayı, grafik ve model ağırlığı tek komutla yeniden üretilebilir biçimde belgelenmiştir.

### 9.1 Tablo X → Komut → CSV / Grafik Eşlemesi

| Tablo / Görsel | Tek Komut | Üretilen CSV / Grafik Dosyaları |
|---|---|---|
| **Bölüm 4 DB Hacmi & Bölüm 5 Tablosu** | `python scripts/asama1_export_db_table.py` | [db_stats_summary.csv](experiments/asama1/db_stats_summary.csv), [bolum5_db_tablo.csv](experiments/asama1/bolum5_db_tablo.csv) |
| **Bölüm 5 Zaman Serisi Panosu (600 DPI PNG+PDF)** | `python scripts/asama6_export_pdf_figures.py` | [spor_algilama_zaman_serisi_analizi_600dpi.png](experiments/asama6/spor_algilama_zaman_serisi_analizi_600dpi.png) (`.pdf`) |
| **Salon Videoları Teknik Meta Şablonu** | `python scripts/asama1_build_gym_meta.py` | [gym_videos_meta.csv](experiments/asama1/gym_videos_meta.csv) |
| **Ham Pose vs Eski DB Öznitelik Farkı** | `python scripts/asama1_extract_gym_raw_cache.py` | [feature_diff.csv](experiments/asama1/feature_diff.csv) |
| **Bölüm 6.2–6.4 Model A & Model B (Aşama 1)** | `python egitim_ve_degerlendirme.py --output-dir experiments/asama1/run_clean24_raw --folds 5 --epochs-a 80 --epochs-b 60` + `python scripts/asama1_export_metrics_csv.py` + `python scripts/asama6_export_pdf_figures.py` | [asama1_metrics_summary.csv](experiments/asama1/asama1_metrics_summary.csv), [model_a_per_class.csv](experiments/asama1/model_a_per_class.csv), [model_b_per_class.csv](experiments/asama1/model_b_per_class.csv), `experiments/asama1/run_clean24_raw/*.{png,pdf}` |
| **Aşama 2 Klip–Kaynak Eşleştirmesi** | `python scripts/asama2_match_sources.py` | [clip_to_source.csv](experiments/asama2/clip_to_source.csv), [unmatched_by_class.csv](experiments/asama2/unmatched_by_class.csv) |
| **Aşama 2 Resmi Test Örtüşmesi** | `python scripts/asama2_check_test_overlap.py` | [test_overlap.csv](experiments/asama2/test_overlap.csv) |
| **Aşama 2 CV (6 Model × 5 Tohum) & Ablasyon** | `python scripts/asama2_run_benchmarks.py --phase all` | [cv_comparison.csv](experiments/asama2/cv_comparison.csv), [cv_comparison_summary.csv](experiments/asama2/cv_comparison_summary.csv), [ablation_results.csv](experiments/asama2/ablation_results.csv), [ablation_summary.csv](experiments/asama2/ablation_summary.csv), [per_video_predictions.csv](experiments/asama2/per_video_predictions.csv), [test_class_counts.csv](experiments/asama2/test_class_counts.csv) |
| **Aşama 2 600 DPI PNG+PDF Matrisler & Rapor** | `python scripts/asama2_plot_results.py` + `python scripts/asama2_write_report.py` | `experiments/asama2/*_600dpi.{png,pdf}`, [asama2_rapor.md](experiments/asama2/asama2_rapor.md) |
| **Ortam & Sabit Sürümler** | `python scripts/asama6_export_env.py` | [requirements.txt](requirements.txt), [environment_versions.csv](experiments/asama6/environment_versions.csv) |
| **Tohumlar, Bölme CSV'leri, Manifestolar & Ağırlıklar** | `python scripts/asama6_export_splits_and_manifests.py` | [seeds_and_config.json](experiments/asama6/seeds_and_config.json), [splits_source_grouped_5seeds.csv](experiments/asama6/splits/splits_source_grouped_5seeds.csv), [splits_clip_stratified_5seeds.csv](experiments/asama6/splits/splits_clip_stratified_5seeds.csv), `experiments/asama6/manifests/*.json`, [model_weights_registry.csv](experiments/asama6/model_weights_registry.csv) |
| **Gizlilik ve Kişisel Veri Denetimi** | `python scripts/asama6_privacy_audit.py` | [privacy_audit.csv](experiments/asama6/privacy_audit.csv) (`0` video, `0` yüz görüntüsü, `0` yerel yol sızıntısı) |
