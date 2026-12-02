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
| **Sürüm** | **v6.1** (Evrensel 22 Egzersiz Sınıfı — Katman 1 MS COCO YOLOv11-Pose & MediaPipe + Katman 2 1.656 Video / 432.415 Kare ile Eğitilen 3-Fold Ensemble `Inception-ResTCN + SE + BiGRU + Attention` & Model B Form MLP, 5 Otonom Ajan ve Masaüstü GUI) |

---

## 1. Proje Özeti

Bu projede, direnç antrenmanlarındaki **22 temel egzersiz sınıfı** (Göğüs, Sırt, Omuz, Ön Kol, Arka Kol, Bacak, Kalça ve Karın/Core hareketleri) için kayıtlı video dosyaları ve canlı kamera akışları üzerinden analiz yapılarak **tekrar (rep) sayısının otonom olarak hesaplanması**, **egzersiz sınıfının ve kamera kadrajının (`FRONT` / `REAR` / `SIDE_LEFT` / `SIDE_RIGHT`) tanınması** ve **bölgesel biyomekanik form bozukluklarının tespit edilmesi** amaçlanmaktadır.

Sistem, Bitirme Projesi Kaynak ve Yöntem Raporu doğrultusunda **iki dönemli (iki aşamalı)** bir mühendislik mimarisi üzerine tasarlanmış; **v6.1** sürümünde ise **İki Katmanlı Derin Öğrenme** (Katman 1 ön eğitimli poz kestirim modelleri + Katman 2 **1.632 Kaggle doğrulanmış klip + 24 kendi salon videomuz = 1.656 video / 432.415 kare** ile eğitilen 22-sınıflı 3-Fold Ensemble PyTorch modelleri) ve **5 Otonom Ajan** yetenekleriyle evrensel bir masaüstü uygulamasına dönüştürülmüştür:

1. **1. Dönem — Video İşleme Boru Hattı, 3NF SQLite Veritabanı ve Zaman Serisi Analizi:**
   - Sisteme yüklenen dikey (`9:16`) veya yatay (`16:9`) antrenman video dosyalarından (`OpenCV`) kareler okunur ve derin öğrenme tabanlı poz tahmin modelleriyle 3 boyutlu iskelet koordinatları çıkarılır.
   - Çıkarılan meta veriler, kare zaman damgaları, eklem koordinatları ve trigonometrik (`atan2`) açı serileri **3. Normal Form (3NF)** kurallarına göre tasarlanmış SQLite veritabanına (`antrenman_analiz.db`) toplu (*batch*) olarak kaydedilir.
   - Kaydedilen açı sinyalleri üzerinde hareketli ortalama (*Moving Average*) ve `scipy.signal.find_peaks` algoritmaları uygulanarak tekrar sayımı ve form doğruluk puanlaması yapılır.
2. **2. Dönem — `threading` Tabanlı Canlı Kamera, Çoklu Kaynaklı PyTorch 3-Fold Eğitimi ve Anlık Form Geri Bildirimi:**
   - Dosya okuma yapısından gerçek zamanlı web kamerası (`WebCam`) akışına geçilerek, tampon (*buffer*) şişmesini ve görüntü gecikmesini (*latency*) sıfırlamak amacıyla **üretici-tüketici (*Producer-Consumer*) `threading` mimarisi** (`LiveCameraThreadingSystem`) ve Tkinter/OpenCV masaüstü arayüzü (`kas_analiz_arayuzu.py`) geliştirilmiştir.
   - 1.656 video / 432.415 karelik tam-vücut biyomekanik zaman serisi (`32` izotropik kanal + `12` form özniteliği) üzerinde **Model A (`ExerciseClassifierNet` v6.1 — 3-Fold Ensemble, 22 Sınıf)** ve **Model B (`FormQualityClassifierNet` — 60 Epoch, 44 Öznitelik)** eğitilmiş ve **Ajan 5 (`TrainedModelInferenceAgent`)** ile gerçek zamanlı çıkarım boru hattına entegre edilmiştir.
   - Canlı akışta ve kayıtlı videolarda doğru eklemler parlak **YEŞİL**, biyomekanik sınırı ihlal eden uzuvlar (bel/gövde eğimi, T-Press omuz sıkışması, sehpada bel köprüleme, yarım tekrar/önkol sapması, kürek/curl salınımı, Plank/Şınav kalça sarkması, Squat çökmesi, Deadlift bel kapanması) ise bölgesel **KIRMIZI** renk ile anlık olarak ekrana çizilir (*render*).

---

## 2. Sistem Akışı ve Çoklu Model / Ajan Mimarisi

### 2.1 Temel Teknik İşlem Akışı

Kullanıcının antrenman verisi sistem içerisinde aşağıdaki uçtan uca teknik adımlardan geçer:

1. **Veri Girişi:** Kullanıcı 1. dönemde video dosyasını (`.mp4`) yükler veya 2. dönemde canlı kamera karşısında egzersizi gerçekleştirir.
2. **Kare Okuma ve Renk Dönüşümü:** `OpenCV` kütüphanesi ile video kareleri (*frames*) okunur, EXIF/yönelim düzeltmesi uygulanır ve `RGB` formatına dönüştürülür.
3. **3B İskelet ve Görünürlük Çıkarımı (Katman 1):** MediaPipe Pose (**BlazePose**) ve **YOLOv11-Pose** modelleri kullanılarak her kare için **33 eklem noktasının** (*landmark*) 3 boyutlu uzaysal koordinatları $(x, y, z)$ ve görünürlük (*visibility*) güven skorları çıkarılır.
4. **Filtreleme ve Optimizasyon:** Düşük güvenilirlik skoruna sahip koordinatlar görünürlük filtresinden geçirilir; performans optimizasyonu için gerektiğinde kare atlama (*frame skipping*) uygulanır.
5. **Trigonometrik İç Açı Hesaplama:** `atan2` fonksiyonu kullanılarak en-boy oranı (*aspect ratio*) düzeltmeli kritik eklem noktaları arasındaki iç açılar (omuz, dirsek, göğüs açıklığı, kalça-gövde, diz-ayak bileği) hesaplanır.
6. **3NF Veritabanı Kaydı:** Elde edilen video meta verileri, kare indeksleri, eklem koordinatları ve eklem açıları SQLite veritabanında 3NF kurallarına uygun tablolarda (`videos`, `frames`, `keypoints`, `angles`) saklanır.
7. **Zaman Serisi Tekrar Sayımı & Katman 2 PyTorch 3-Fold Çıkarımı:** Zaman serisi halindeki filtrelenmiş açı verileri üzerinde `scipy.signal.find_peaks` ile tepe/çukur noktaları bulunarak tekrar (*rep*) sayısı hesaplanırken, **Ajan 5 (`TrainedModelInferenceAgent`)** **32 ve 44 boyutlu** izotropik biyomekanik öznitelik matrisi üzerinden **3-Fold Ensemble** PyTorch modelleriyle **22 egzersiz sınıfı** ve kare bazlı form olasılıklarını üretir.
8. **Görsel Form Geri Bildirimi:** Anatomik eşik değerleri ve PyTorch model çıktıları baz alınarak formun doğruluğu değerlendirilir; işlenmiş video dosyası üzerine (`islenmis_*.mp4`) veya masaüstü arayüzde anlık yeşil/kırmızı iskelet, açı yayları (`OMUZ:`, `BEL:`, `YARIM:`), zaman çizelgesi ve epoch raporlama ekranları üzerinden gösterilir.

### 2.2 v6.1 İki Katmanlı Derin Öğrenme ve 5 Otonom Ajan Mimarisi

```mermaid
flowchart TD
    A["Video Dosyasi / Canli Kamera (OpenCV)"] --> B["Ajan 1: Ana Sporcu Secici (YOLOv11-Pose)"]
    B -->|"Alan + Merkez + Zamansal IoU ile ROI"| C["Ajan 2: Katman 1 Sensor Fuzyonu"]
    B1["YOLOv11-Pose (MS COCO 300 Epoch, 17 Eklem)"] --> C
    B2["MediaPipe PoseLandmarker (BlazePose 33 Eklem)"] --> C
    C -->|"Guven Agirlikli Fuzyon + Moving Average"| D["Ajan 3: Kinematik Kadraj ve Hareket Tanima"]
    D -->|"FRONT / REAR / SIDE_LEFT / SIDE_RIGHT"| E["Trigonometrik Aci (atan2) & scipy.signal.find_peaks"]
    C -->|"32 & 44 Boyutlu Izotropik Oznitelik Matrisi"| F["Ajan 5: Katman 2 PyTorch 3-Fold Ensemble"]
    F1["Model A: 3-Fold ResTCN + SE + BiGRU + Attention (22 Sinif)"] --> F
    F2["Model B: FormQualityClassifierNet (60 Epoch, 44-Ozellik MLP)"] --> F
    E --> G["Ajan 4: 22-Sinif Bolgesel Form Denetimi & Olasilik Fuzyonu"]
    F -->|"Entropi Agirlikli Video Olasiligi + ML Form Skoru"| G
    G --> H[("3NF SQLite Veritabani (videos, frames, keypoints, angles)")]
    G --> I["Tkinter Masaustu Arayuzu v6.0 (Canli Analiz, DB Browser, Epoch Raporu)"]
```

| Ajan / Modül | Sınıf / Bileşen | Görevi ve Teknik Katkısı |
|---|---|---|
| **Ajan 1 — Ana Sporcu Seçici** | `ForegroundSubjectSelectorAgent` (`yolo11n-pose.pt`) | Spor salonundaki arka plan kişilerini ve ayna yansımalarını **Alan Oranı + Merkez Yakınlığı + Zamansal IoU** skorlamasıyla eler. Yan çekimlerde ağır dambıl plakaları yüzü kapatsa bile tüm vücut silüetinden ana sporcuya kilitlenir. |
| **Ajan 2 — Sensör Füzyon ve Sıfır Titreme** | `PoseAndKinematicPipeline` (`YOLOv11-Pose` + `pose_landmarker_full.task`) | Ana sporcunun ROI kutusu içinde MediaPipe 33 eklem noktasını çıkarır, YOLOv11-Pose (17 nokta) ile güven ağırlıklı birleştirir ve kısa pencereli hareketli ortalama filtresi ile eklem çizgilerini sıfır titremeyle (*zero-jitter*) vücudun üzerine oturtur. |
| **Ajan 3 — Hareket ve Kadraj Tanıma** | `ExerciseActionRecognitionAgent` | Bilek-omuz/burun dikey konumu, omuz `X` düzeni + baş görünürlüğü, yatay kol açıklığı, gövde eğimi ve `z` derinliği üzerinden kamera açısını (`FRONT`, `REAR`, `SIDE_LEFT`, `SIDE_RIGHT`) ve kinematik hareket özelliklerini çıkarır. |
| **Ajan 4 — Bölgesel Form ve Tekrar Sayma** | `_evaluate_biomechanical_form` & `count_repetitions_find_peaks` | 22 hareketin tamamı için birincil eklem açısı üzerinde açı yayı (*arc*) çizer, yan çekimde kameraya yakın kol/bacağı önceliklendirir ve yalnızca ihlal edilen uzvu (gövde/bel eğimi, T-Press, bel köprüleme, yarım tekrar, kürek/curl salınımı, Plank/Şınav sarkması, Squat çökmesi, Deadlift bel kapanması) **KIRMIZI** boyar. |
| **Ajan 5 — Katman 2 PyTorch Ensemble Ajanı** | `TrainedModelInferenceAgent` (`egzersiz_siniflandirma_modeli.pt`) | **1.656 video / 432.415 kare** üzerinde eğitilmiş **Model A (22 Sınıf 3-Fold `Inception-ResTCN + SE + BiGRU + Attention`)** ve **Model B (60 Epoch 44-Öznitelik Form MLP)** ağlarını yükler; entropi keskinliği ağırlıklı pencere toplamayla egzersiz sınıfını ve kare bazlı form skorunu üretir. |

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
- **İkinci Aşama Genişletmesi (v5.0 ile Tamamlandı):** Toplanan 3NF zaman serisi açı, koordinat, önkol/omuz ve yerel pencere verilerinden **21 ve 33 boyutlu** biyomekanik öznitelik vektörleri çıkarılarak **Bölüm 6**'da ayrıntılandırılan PyTorch derin öğrenme modellerinin (`ExerciseClassifierNet` ve `FormQualityClassifierNet`) eğitimine doğrudan girdi sağlanmıştır.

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
- **Mevcut `antrenman_analiz.db` Hacmi (`39.12 MB`):**
  - `videos`: **24** antrenman videosu özeti (8 Egzersiz Sınıfı)
  - `frames`: **19.619** zaman damgalı video karesi
  - `keypoints`: **557.356** adet 3B eklem koordinatı (`visibility > 0.75`)
  - `angles`: **98.095** adet trigonometrik (`atan2`) ve filtrelenmiş açı kaydı

---

## 5. Deneysel Sonuçlar (24 Antrenman Videosu) ve Zaman Serisi Analizi

Sistemin Çoklu Model (`YOLOv11-Pose + MediaPipe PoseLandmarker + Katman 2 PyTorch Füzyonu`) boru hattı ile analiz edilen 24 gerçek antrenman videosundan elde edilen deneysel sonuçlar aşağıdadır:

| # | Video Dosyası | Kadraj | Algılanan Egzersiz | Eklem | Tekrar | ROM | Form Doğruluğu ve Biyomekanik Durum |
|---:|---|---|---|---|---:|---:|---|
| 1 | `VID20261012132043.mp4` | `FRONT` | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 3 | 92.0° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 2 | `VID20261012132100.mp4` | `SIDE_RIGHT` | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 2 | 99.0° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 3 | `VID20261016125135.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 2 | 147.6° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 4 | `VID20261016125156.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 2 | 158.6° | **%99.7 Doğru** — Kusursuz Form (1 kare T-Press sınırı) |
| 5 | `VID20261016125216.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 1 | 135.1° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 6 | `VID20261016130540.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 3 | 158.0° | **%96.8 Doğru** — %1.8 T-Press sınırı + %1.4 tempo notu |
| 7 | `VID20261016130849.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 11 | 173.3° | **%98.0 Doğru** — 17 kare (%1.8) bel sınırı |
| 8 | `VID20261016132744.mp4` | `FRONT` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 | 104.9° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 9 | `VID20261016132804.mp4` | `SIDE_RIGHT` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 | 172.1° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 10 | `VID20261026140055.mp4` | `SIDE_LEFT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 4 | 80.3° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 11 | `VID20261026140133.mp4` | `SIDE_RIGHT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 2 | 159.5° | **%67.7 Doğru / %32.3 Hatalı** — 87 karede bel/gövde `< 150°` (Min: `125.0°`, Kırmızı) |
| 12 | `VID20261026140145.mp4` | `SIDE_RIGHT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 7 | 94.5° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 13 | `VID20261127130158.mp4` | `REAR` | Lat Pulldown (Sırt Çekiş) | `elbow_angle` | 6 | 124.1° | **%100.0 Doğru** — Arka Profil Kusursuz Yeşil İskelet |
| 14 | `VID20261127130924.mp4` | `REAR` | Lat Pulldown (Sırt Çekiş) | `elbow_angle` | 4 | 163.9° | **%100.0 Doğru** — Arka Profil Kusursuz Yeşil İskelet |
| 15 | `VID20261127131445.mp4` | `SIDE_LEFT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 7 | 97.4° | **%70.0 Doğru / %30.0 Hatalı** — 371 karede aşırı gövde salınımı / bel yuvarlama (Kırmızı) |
| 16 | `VID20261127132201.mp4` | `SIDE_LEFT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 3 | 100.2° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 17 | `VID20261127132233.mp4` | `REAR` | Seated Shoulder Press (Omuz İtiş) | `shoulder_angle` | 3 | 115.6° | **%100.0 Doğru** — Arka Profil Kusursuz Yeşil İskelet |
| 18 | `VID20261127132306.mp4` | `FRONT` | Seated Row / T-Bar Row (Sırt Kürek) | `elbow_angle` | 5 | 50.1° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 19 | `VID20261127132358.mp4` | `FRONT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 6 | 106.1° | **%64.8 Doğru / %35.2 Hatalı** — 331 karede T-Press / omuz sıkışma riski (Kırmızı) |
| 20 | `VID20261127133109.mp4` | `SIDE_RIGHT` | Dumbbell Bicep / Hammer Curl (Ön Kol Bükme) | `elbow_angle` | 5 | 156.6° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 21 | `VID20261127134405.mp4` | `SIDE_RIGHT` | Dumbbell Bicep / Hammer Curl (Ön Kol Bükme) | `elbow_angle` | 5 | 145.9° | **%97.6 Doğru** — Son set sonu 40 karede (%2.4) bel eğimi |
| 22 | `VID20261127135016.mp4` | `SIDE_LEFT` | Flat Barbell Bench Press (Düz Sehpa Göğüs İtiş) | `elbow_angle` | 10 | 141.4° | **%76.4 Doğru / %23.6 Hatalı** — 403 karede yarım tekrar / önkol hiza sapması (Kırmızı) |
| 23 | `VID20261127135107.mp4` | `SIDE_RIGHT` | Incline / Machine Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 6 | 176.5° | **%69.1 Doğru / %30.9 Hatalı** — 446 karede kalça kaldırma / bel köprüleme (Kırmızı) |
| 24 | `VID20261127135356.mp4` | `SIDE_LEFT` | Cable Triceps Pushdown & Dip (Arka Kol İtiş) | `elbow_angle` | 2 | 91.5° | **%100.0 Doğru** — Oturarak Dip Kusursuz Yeşil İskelet |

### Zaman Serisi Açı Eğrileri ve Tepe Noktası Analiz Panosu

Aşağıdaki görsel, `plot_analysis_dashboard.py` tarafından doğrudan `antrenman_analiz.db` veritabanındaki 24 videonun ham (`raw_angle_deg`) ve hareketli ortalama (`smoothed_angle_deg`) sinyalleri üzerinden üretilmiştir; tepe (*peak*), çukur (*trough*) ve kırmızı form bozulması bölgelerini göstermektedir:

![24 Antrenman Videosu Zaman Serisi ve Tepe Noktası Analizi](spor_algilama_zaman_serisi_analizi.png)

---

## 6. Katman 2 — Çoklu Kaynaklı PyTorch Derin Öğrenme Modelleri (`egitim_ve_degerlendirme.py`)

### 6.1 İki Katmanlı Derin Öğrenme Mimarisi (v6.1)

Sistem, tek bir hazır model kullanmak yerine **iki katmanlı (hiyerarşik) bir derin öğrenme mimarisi** uygular:

1. **Katman 1 — Ön Eğitimli Poz Kestirimi (*Pre-trained Pose Estimation*):**
   - **YOLOv11-Pose (`yolo11n-pose.pt`):** **MS COCO Keypoints** veri seti üzerinde **300 Epoch** ön eğitimli 17 eklemli ağ; salondaki arka plan kişilerini eleyerek ana sporcu ROI'sini seçer.
   - **MediaPipe PoseLandmarker (`pose_landmarker_full.task`):** **BlazePose** mimarisiyle 33 adet 3 boyutlu eklem noktasını $(x, y, z, \text{visibility} > 0.75)$ çıkarır.
2. **Ortak İzotropik Öznitelik Çıkarım Köprüsü (*Zero Train-Serving Skew*):**
   - `toplu_egitim_hazirla.py` (Kaggle doğrulanmış `verified_data` + resmi `test/test` — **1.632 video / 412.796 kare**) ve `antrenman_analiz.db` (**24 kendi salon videomuz / 19.619 kare**) birleştirilerek toplam **1.656 video / 432.415 kare** üzerinden eğitim gerçekleştirilir.
   - Hem eğitim (`egitim_ve_degerlendirme.py`) hem de canlı çıkarım (`TrainedModelInferenceAgent`) aynı `extract_biomechanical_feature_matrix` (**32 boyut**, `aspect_hw` izotropik ölçeklemeli tam-vücut kanalları), `resample_features_to_target_fps` (**20 FPS normalize**) ve `extract_form_feature_matrix` (**44 boyut**) fonksiyonlarını kullanır; böylece **eğitim–servis sapması (*train-serving skew*) sıfırdır**.
3. **Katman 2 — PyTorch v6.1 Modelleri (`egzersiz_siniflandirma_modeli.pt`):**
   - **Model A (`ExerciseClassifierNet` v6.1 — 3-Fold Ensemble):** 20-FPS normalize kayan zaman pencereleri üzerinden **22 egzersiz sınıfını** tanıyan `Multi-Scale Inception-1D + Dilated SE-ResTCN + 1-Layer BiGRU + Temporal Attention + İstatistik MLP` ağı.
   - **Model B (`FormQualityClassifierNet`):** Kare bazlı **44** biyomekanik ve yerel pencere özniteliği üzerinden doğru/hatalı form sınıflandırması yapan **60-Epoch** `LayerNorm + GELU` MLP ağı.

```mermaid
flowchart LR
    L1["Katman 1: Pre-trained Modeller\n(YOLOv11-Pose MS COCO 300 Epoch\n+ MediaPipe BlazePose 33 Landmark)"] --> DATA["Birlestirilmis Veri Havuzu\n1.632 Kaggle Klip + 24 Salon Videosu\n(Toplam 1.656 Video / 432.415 Kare)"]
    DATA --> FE["Ortak Izotropik Oznitelik Cikarimi\n32 Tam-Vucut + 12 Form Ek Oznitelik\n(20 FPS Normalize, Zero Skew)"]
    FE -->|"32 Kanal + Hiz Farki dx\nwindow=60, stride=10 / infer=6"| MA["Katman 2 - Model A (22 Sinif)\n3-Fold Stratified Ensemble\n(Inception-1D + SE-ResTCN + BiGRU + Attn)"]
    FE -->|"44 Biyomekanik + Pencere Ozniteligi\nClass-Weighted [14.29, 1.0]"| MB["Katman 2 - Model B\nFormQualityClassifierNet\n(60 Epoch, LayerNorm + GELU MLP)"]
    MA --> PT["egzersiz_siniflandirma_modeli.pt\n(Ajan 5: TrainedModelInferenceAgent)"]
    MB --> PT
```

### 6.2 Model A (`ExerciseClassifierNet` v6.1 — 22 Sınıf, 3-Fold Stratified Ensemble)

- **Mimari Tasarım:** 32 tam-vücut izotropik kanal (`xv`) ile birinci dereceden zamansal hız farkı (`dx`) birleştirilerek (`64` giriş kanalı) iki paralel koldan işlenir:
  1. **Çok Ölçekli Zamansal Omurga:** Paralel `Conv1d(k=3, 7, 13)` *Inception-1D* kök katmanı (`96` kanal) $\rightarrow$ 2 adet *Squeeze-and-Excitation* destekli genişletilmiş artık TCN bloğu (`dilation=2, 4`, `128` kanal) $\rightarrow$ 1-katmanlı çift yönlü `BiGRU(hidden=64)` $\rightarrow$ *Additive Temporal Attention + Mean + Max* havuzlama (`384 → 128`).
  2. **Pencere İstatistik MLP Kolu:** Zaman ekseninde `[mean, std, min, max, max-min, q25, q75, mean(|dx|)]` özetlerini (`32 × 8 = 256` boyut) işleyen `Linear(256 → 128) + LayerNorm + GELU + Dropout(0.42)` katmanı.
  - Birleştirilen `256` boyutlu temsil, `128 → 22` sınıflandırma başlığına aktarılır.
- **Sızıntısız Veri Bölme (*Zero Data Leakage*):**
  - `raw_data` ve `spordataset2` veri sızıntısını önlemek için tamamen hariç tutulmuştur.
  - **Eğitim & Doğrulama Havuzu (`1.571` Kaggle `verified_data` + `16` Salon Videosu):** 22 sınıf içinde **3-Fold Stratified** olarak bölünmüş, her katman (`Fold 1–3`) kendi normalizasyon istatistiğiyle eğitilmiştir; eğitimde *Temporal Speed Warp*, alt vücut kırpma simülasyonu, bakış açısı genişlik jitter'ı, *SpecAugment* ve *Mixup* uygulanmıştır.
  - **Bağımsız Held-Out Test Kümesi (`69` Görülmemiş Video — `3.543` Pencere):** `61` resmi Kaggle `test/test` videosu + `8` görülmemiş kendi salon videomuz (`132100`, `130540`, `135107`, `132744`, `130924`, `132201`, `134405`, `140055`) eğitim ve model seçimi boyunca hiç görülmeden **3-Fold Ensemble + Entropi Ağırlıklı Video Toplama** ile test edilmiştir.
- **Hiperparametreler:**
  - **Fold / Epoch:** `3-Fold Ensemble`, katman başına `65` Epoch (En iyi katman: **Fold 2 @ Epoch 63/65**, Fold 1 @ Ep 50, Fold 3 @ Ep 46)
  - **Batch Size:** `128` | **Optimizasyon:** `AdamW (lr = 1.5e-3, weight_decay = 4e-2)` + `Warmup + CosineAnnealingLR` + `LabelSmoothing(0.08)`
  - **Kayan Pencere Parametreleri:** `window_size = 60`, `stride = 10` (çıkarım/test `stride = 6`), `target_fps = 20.0`, `dropout = 0.42`, `seed = 42`
- **Doğrulama ve Held-Out Test Başarımı:**
  - **Out-of-Fold (OOF) Doğrulama (1.571 Klip):** Pencere Acc **%91.89** | Macro F1 **%91.22** *(Fold 1–3 Video Acc: **%92.1 / %94.6 / %92.1**)*
  - **Held-Out Test Pencere Başarımı (3.543 Pencere):** Accuracy **%64.30** (`2.278 / 3.543`) | Macro Precision **%69.80** | Macro Recall **%69.76** | Macro F1 **%66.77**
  - **Held-Out Video Doğruluğu (69 Görülmemiş Video):** **Top-1: %75.4 (`52 / 69`)** | **Top-2: %89.9 (`62 / 69`)** | **Top-3: %94.2 (`65 / 69`)**
  - **Kendi Salon Testimiz (8 Görülmemiş Video):** **%87.5 (`7 / 8`)** | **Resmi Kaggle Test (`61` Video):** **%73.8 (`45 / 61`)**

#### Model A — 22 Sınıf Bazlı Held-Out Test Precision / Recall / F1-Score Tablosu

| Sınıf ID | Egzersiz Sınıfı | Destek (Test Penceresi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Bicep Curl** (`Barbell / Dumbbell Bicep Curl`) | 118 | %50.70 | %92.37 | %65.47 |
| `1` | **Bench Press** (`Flat Barbell Bench Press`) | 121 | %31.03 | %66.94 | %42.41 |
| `2` | **Chest Fly** (`Pec Deck / Machine Chest Fly`) | 257 | %89.96 | %80.16 | %84.77 |
| `3` | **Deadlift** (`Yerden Ağırlık Kaldırma`) | 228 | %35.86 | %45.61 | %40.15 |
| `4` | **Decline Bench** (`Eğimli Alt Göğüs İtiş`) | 205 | %37.40 | %23.90 | %29.17 |
| `5` | **Hammer Curl** (`Çekiç Tutuş Ön Kol`) | 206 | %83.78 | %75.24 | %79.28 |
| `6` | **Hip Thrust** (`Kalça İtiş`) | 169 | %76.47 | %61.54 | %68.20 |
| `7` | **Incline Press** (`Üst Göğüs İtiş`) | 308 | %61.94 | %53.90 | %57.64 |
| `8` | **Lat Pulldown** (`Sırt Çekiş`) | 121 | %49.69 | %66.12 | %56.74 |
| `9` | **Lateral Raise** (`Omuz Yana Açış`) | 67 | **%91.78** | **%100.00** | **%95.71** |
| `10` | **Leg Extension** (`Ön Bacak Açış`) | 93 | **%91.18** | **%100.00** | **%95.38** |
| `11` | **Leg Raises** (`Alt Karın Bacak Kaldırma`) | 173 | %69.43 | %63.01 | %66.06 |
| `12` | **Plank** (`Karın/Core İzometrik Duruş`) | 81 | %77.88 | **%100.00** | **%87.57** |
| `13` | **Pull-Up** (`Barfiks`) | 159 | %68.13 | %77.99 | %72.73 |
| `14` | **Push-Up** (`Şınav`) | 207 | %91.11 | %39.61 | %55.22 |
| `15` | **Romanian DL** (`Romanian Deadlift / RDL`) | 129 | %15.02 | %27.13 | %19.34 |
| `16` | **Russian Twist** (`Yan Karın Döndürme`) | 68 | %77.27 | **%100.00** | **%87.18** |
| `17` | **Shoulder Press** (`Omuz İtiş`) | 196 | %82.35 | %7.14 | %13.15 |
| `18` | **Squat** (`Çömelme`) | 143 | %77.36 | %86.01 | %81.46 |
| `19` | **T-Bar / Row** (`Sırt Kürek`) | 206 | %86.96 | %67.96 | %76.29 |
| `20` | **Tricep Pushdown** (`Arka Kol İtiş`) | 91 | **%93.81** | **%100.00** | **%96.81** |
| `21` | **Tricep Dips** (`Arka Kol & Alt Göğüs Dips`) | 197 | **%96.57** | **%100.00** | **%98.25** |
| — | **Macro Ortalama / Genel (3.543 Pencere)** | **3.543** | **%69.80** | **%69.76** | **%66.77** |

### 6.3 Model B (`FormQualityClassifierNet` — Biyomekanik Form Sınıflandırma MLP)

- **Mimari Tasarım:** **32** tam-vücut izotropik özniteliğe ek olarak omuz/kalça eğimi, dirsek asimetrisi ve genişlik oranı, gövde/kalça köprüleme sapması, işaretli kürek salınımı, omuz abduksiyonu ve yerel dirsek ROM penceresi (`local_min`, `local_max`, `local_rom`) dahil **44 kare bazlı biyomekanik öznitelik** girdi alır; 3 katmanlı `Linear(44 → 96 → 48 → 2) + LayerNorm + GELU + Dropout(0.25 / 0.20)` yapısı ile her kare için `Hatalı Form (0)` / `Doğru Form (1)` olasılığı üretir.
- **Sınıf Dengesizliği (*Class Imbalance*) ve Zamansal Blok Bölme (`24` Salon Videosu / `19.619` Kare):**
  - **Train Kümesi:** `14.180` kare (`884` Hatalı Form, `13.296` Doğru Form)
  - **Val Kümesi:** `5.439` kare (`829` Hatalı Form, `4.610` Doğru Form)
- **Hiperparametreler:**
  - **Epoch:** `60` (Seçilen en iyi checkpoint: **Epoch 15/60**)
  - **Batch Size:** `32` | **Optimizasyon:** `AdamW (lr = 1e-3, weight_decay = 3e-2)` + `CosineAnnealingLR`
  - **Kayıp Fonksiyonu:** `Class-Weighted CrossEntropyLoss` (`weights = [14.2887, 1.0]`)
- **Doğrulama Sonuçları:**
  - **Val Accuracy:** **%91.93** (`5.000 / 5.439` doğru kare)
  - **Macro Precision:** **%89.95** | **Macro Recall:** **%76.74** | **Macro F1-Score:** **%81.43** (Weighted F1: `%91.13`)

#### Model B — Sınıf Bazlı Precision / Recall / F1-Score Tablosu

| Sınıf ID | Form Etiketi | Destek (Val Karesi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Hatalı Form (`0`)** | 829 | **%87.50** | **%54.89** | **%67.46** |
| `1` | **Doğru Form (`1`)** | 4.610 | **%92.40** | **%98.59** | **%95.39** |
| — | **Macro Ortalama / Genel (5.439 Kare)** | **5.439** | **%89.95** | **%76.74** | **%81.43** |

### 6.4 Eğitim Eğrileri ve Karmaşıklık Matrisleri (*Confusion Matrix*)

Aşağıdaki grafikler `egitim_ve_degerlendirme.py` tarafından saf PyTorch + NumPy + Matplotlib ile `model_egitim_metrikleri.json` kayıtlarından üretilmiştir:

![Epoch vs Loss ve Accuracy](egitim_epoch_loss_accuracy.png)

![Confusion Matrix](egitim_confusion_matrix.png)

---

## 7. Masaüstü Programı (GUI v6.0) Kurulum ve Kullanım Kılavuzu

### 7.1 Gereksinimler

- **Python:** 3.10 veya üzeri
- **Kütüphaneler (`requirements.txt`):** `opencv-python>=4.8.0`, `mediapipe>=0.10.0`, `ultralytics>=8.3.0`, `torch>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.7.0`, `pillow>=10.0.0`
- **Model Ağırlıkları:**
  - Katman 1: `yolo11n-pose.pt` ve `pose_landmarker_full.task`
  - Katman 2: `egzersiz_siniflandirma_modeli.pt` (22 sınıf 3-Fold Ensemble + Model B ağırlıkları; proje kök dizininde yer alır)

### 7.2 Kurulum Adımları

```bash
# 1. Sanal ortam oluşturun ve aktif edin (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

### 7.3 Masaüstü Arayüzünü Başlatma (GUI v6.0)

Windows'ta doğrudan **`Baslat.bat`** dosyasına çift tıklayabilir veya terminalden aşağıdaki komutu çalıştırabilirsiniz:

```bash
python kas_analiz_arayuzu.py
```

#### Arayüz Kullanım Özellikleri (v6.0)

- **📂 Video Yükle ve Analiz Et:** Seçtiğiniz `.mp4` antrenman videosunu (dikey veya yatay) analiz eder, iskelet ve eklem açı yayını video üzerinde oynatır, alt zaman çizelgesinde (*timeline*) ve canlı açı grafiğinde tepe/çukur/hata bölgelerini gösterir. Ayrıca **Ajan 5 (`TrainedModelInferenceAgent`)** aracılığıyla 22 sınıflı 3-Fold Ensemble modelinin tahminini, kas grubunu, güven oranını (`ml_confidence`) ve ML form skorunu (`ml_form_score`) rapor panelinde sunar.
- **🤖 Algılama Modeli Seçicisi:** Üst araç çubuğundan anlık olarak modeller arasında geçiş yapabilirsiniz:
  - **Hibrit (PyTorch + YOLOv11 + MediaPipe)** *(Önerilen — Katman 1 sensör füzyonu + Katman 2 PyTorch 3-Fold Ensemble çıkarımı)*
  - **YOLOv11-Pose**
  - **MediaPipe Tasks**
- **🧠 Model Eğitimi & Epoch Raporu (`TrainingReportWindow`):** Üst araç çubuğundaki **"🧠 Model Eğitimi & Epoch Raporu"** butonuyla açılan 3 sekmeli pencerede:
  1. *📈 Epoch vs. Loss & Accuracy Grafiği* (`egitim_epoch_loss_accuracy.png`)
  2. *🎯 Confusion Matrix & Etiket Dağılımı* (`egitim_confusion_matrix.png` — 22×22 + 2×2 matris ve Precision/Recall/F1 tablosu)
  3. *⚙️ Model Mimarisi & Yeniden Eğit* (Katman 1 ve Katman 2 özetleri ile **"🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit"** tek tıkla yeniden eğitim)
- **🗄️ 3NF Veritabanı Kayıtları & Dışa Aktar (`DatabaseBrowserWindow`):** `antrenman_analiz.db` içindeki `videos`, `frames`, `keypoints` ve `angles` tablolarını canlı inceleme ve CSV/SQL dışa aktarma penceresi.
- **🎥 Canlı Kamera (WebCam):** Web kamerası üzerinden `LiveCameraThreadingSystem` ile gerçek zamanlı iskelet tespiti ve anlık açı/form geri bildirimi başlatır.
- **💾 İşlenmiş Videoyu Kaydet:** İskelet, açı yayı ve biyomekanik uyarıların işlendiği videoyu `.mp4` olarak dışa aktarır.

### 7.4 Komut Satırı İşlemleri (Toplu Önbellek Çıkarımı, PyTorch 3-Fold Eğitimi ve Grafik Üretimi)

```bash
# 1. (Opsiyonel) Kaggle verified_data + official test videolarından checkpoint'li öznitelik önbelleği çıkarır
python toplu_egitim_hazirla.py --dataset-dir "C:\...\spordataset" --engine HYBRID --pose-stride 2 --workers 6

# 2. 22 Sınıflı Model A (3-Fold Ensemble, 65 Epoch) ve Model B (60 Epoch) PyTorch modellerini eğitir,
# egzersiz_siniflandirma_modeli.pt, model_egitim_metrikleri.json ve eğitim grafiklerini üretir
python egitim_ve_degerlendirme.py --epochs-a 65 --epochs-b 60 --folds 3

# Windows'ta 1. ve 2. adımı tek tıkla sırayla çalıştırmak için:
Egitimi_Baslat.bat

# downloads/ klasöründeki videoları analiz edip antrenman_analiz.db veritabanına yazar
python kas_analiz_sistemi.py

# Veritabanındaki verilerden 24 videoluk zaman serisi analiz görselini üretir
python plot_analysis_dashboard.py
```

### 7.5 Proje Dosya Yapısı

```text
kas_analiz_projesi/
├── kas_analiz_arayuzu.py                  # Tkinter + OpenCV Masaüstü Görsel Analiz Arayüzü (v6.0)
├── kas_analiz_sistemi.py                  # İki Katmanlı Füzyon, 5 Otonom Ajan (22 Sınıf + 3-Fold Ensemble + Form), DB & Threading
├── toplu_egitim_hazirla.py                # Checkpoint/Resume Destekli Paralel Pose & 32-Kanal Öznitelik Çıkarıcı
├── egitim_ve_degerlendirme.py             # Katman 2 PyTorch v6.1 3-Fold Ensemble Eğitim & Değerlendirme Modülü
├── egzersiz_siniflandirma_modeli.pt       # Eğitilmiş 22-Sınıf 3-Fold Ensemble Model A & Model B Ağırlıkları
├── model_egitim_metrikleri.json           # Epoch Geçmişi, 22x22 & 2x2 Confusion Matrix, Top-1/2/3 ve Test Raporu JSON'u
├── egitim_epoch_loss_accuracy.png         # Model A (65 Epoch) ve Model B (60 Epoch) Epoch vs. Loss/Accuracy Grafiği
├── egitim_confusion_matrix.png            # Model A (22x22) ve Model B (2x2) Karmaşıklık Matrisi Görseli
├── plot_analysis_dashboard.py             # 24 Videoluk Zaman Serisi ve Find-Peaks Analiz Panosu Üreticisi
├── schema_3nf.sql                         # 3NF SQLite Veritabanı Şeması (videos, frames, keypoints, angles)
├── antrenman_analiz.db                    # 24 Antrenman Videosunun İşlenmiş 3NF SQLite Veritabanı (19.619 Kare)
├── spor_algilama_zaman_serisi_analizi.png # 24 Videoluk Zaman Serisi ve Tepe Noktası Analiz Görseli
├── yolo11n-pose.pt                        # Katman 1: Ultralytics YOLOv11-Pose (MS COCO 300 Epoch) Model Ağırlığı
├── pose_landmarker_full.task              # Katman 1: MediaPipe BlazePose 33 Landmark Model Dosyası
├── requirements.txt                       # Python Kütüphane Bağımlılıkları (torch>=2.0.0 dahil)
├── Baslat.bat                             # Windows Tek Tık Masaüstü Programı Başlatıcı (v6.0)
├── Egitimi_Baslat.bat                     # Windows Tek Tık Yerel Veri Çıkarımı + 3-Fold PyTorch Eğitim Başlatıcısı
├── GitHub_Yukle.bat                       # Windows Tek Tık GitHub Yükleme Betiği
├── GITHUB_YUKLEME_REHBERI.md              # Adım Adım GitHub Yükleme Kılavuzu
├── .gitignore                             # Git Hariç Tutma Kuralları (venv, dataset_cache_v6/ ve büyük MP4'ler hariç)
└── README.md                              # Bitirme Projesi Akademik ve Teknik Dokümantasyonu (v6.1)
```

---

## 8. GitHub'a Yükleme

Bu projeyi kendi GitHub hesabınıza aktarmak için **`GitHub_Yukle.bat`** betiğini çalıştırabilir veya ayrıntılı talimatlar için [GITHUB_YUKLEME_REHBERI.md](GITHUB_YUKLEME_REHBERI.md) dosyasını inceleyebilirsiniz.
