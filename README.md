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
| **Sürüm** | **v4.0** (İki Katmanlı Derin Öğrenme: Katman 1 MS COCO YOLOv11-Pose & MediaPipe + Katman 2 Kendi Veri Setimizle Eğitilen PyTorch 80-Epoch & 60-Epoch Modelleri, 5 Otonom Ajan ve Masaüstü GUI) |

---

## 1. Proje Özeti

Bu projede, direnç antrenmanlarındaki (*Squat*, *Bicep Curl*, *Pec Deck / Machine Chest Fly*, *Incline Chest Press*, *Seated Dumbbell Shoulder Press*, *Cable Triceps Pushdown*) hareketlerin kayıtlı video dosyaları ve canlı kamera akışları üzerinden analiz edilerek **tekrar (rep) sayısının otonom olarak hesaplanması**, **egzersiz sınıfının ve kamera kadrajının (Ön / Yan profil) tanınması** ve **biyomekanik form bozukluklarının tespit edilmesi** amaçlanmaktadır.

Sistem, Bitirme Projesi Kaynak ve Yöntem Raporu doğrultusunda **iki dönemli (iki aşamalı)** bir mühendislik mimarisi üzerine tasarlanmış; **v4.0** sürümünde ise **İki Katmanlı Derin Öğrenme** (Katman 1 ön eğitimli poz kestirim modelleri + Katman 2 kendi 12 antrenman videomuzla eğitilen PyTorch 80-Epoch / 60-Epoch modelleri) ve **5 Otonom Ajan** yetenekleriyle tam kapsamlı bir masaüstü uygulamasına dönüştürülmüştür:

1. **1. Dönem — Video İşleme Boru Hattı, 3NF SQLite Veritabanı ve Zaman Serisi Analizi:**
   - Sisteme yüklenen antrenman video dosyalarından (`OpenCV`) kareler okunur ve derin öğrenme tabanlı poz tahmin modelleriyle 3 boyutlu iskelet koordinatları çıkarılır.
   - Çıkarılan meta veriler, kare zaman damgaları, eklem koordinatları ve trigonometrik (`atan2`) açı serileri **3. Normal Form (3NF)** kurallarına göre tasarlanmış SQLite veritabanına (`antrenman_analiz.db`) toplu (*batch*) olarak kaydedilir.
   - Kaydedilen açı sinyalleri üzerinde hareketli ortalama (*Moving Average*) ve `scipy.signal.find_peaks` algoritmaları uygulanarak tekrar sayımı ve form doğruluk puanlaması yapılır.
2. **2. Dönem — `threading` Tabanlı Canlı Kamera, Kendi Veri Setimizle PyTorch Eğitimi ve Anlık Form Geri Bildirimi:**
   - Dosya okuma yapısından gerçek zamanlı web kamerası (`WebCam`) akışına geçilerek, tampon (*buffer*) şişmesini ve görüntü gecikmesini (*latency*) sıfırlamak amacıyla **üretici-tüketici (*Producer-Consumer*) `threading` mimarisi** (`LiveCameraThreadingSystem`) ve Tkinter/OpenCV masaüstü arayüzü (`kas_analiz_arayuzu.py`) geliştirilmiştir.
   - 3NF SQLite veritabanından çıkarılan 12 gerçek video / 4.581 karelik biyomekanik zaman serisi üzerinde kendi PyTorch modellerimiz (`ExerciseClassifierNet` 80-Epoch ve `FormQualityClassifierNet` 60-Epoch) eğitilmiş ve **Ajan 5 (`TrainedModelInferenceAgent`)** ile gerçek zamanlı çıkarım boru hattına entegre edilmiştir.
   - Canlı akışta ve kayıtlı videolarda doğru eklemler parlak **YEŞİL**, biyomekanik sınırı ihlal eden uzuvlar ise bölgesel **KIRMIZI** renk ile anlık olarak ekrana çizilir (*render*).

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
7. **Zaman Serisi Tekrar Sayımı & Katman 2 PyTorch Çıkarımı:** Zaman serisi halindeki filtrelenmiş açı verileri üzerinde `scipy.signal.find_peaks` ile tepe/çukur noktaları bulunarak tekrar (*rep*) sayısı hesaplanırken, **Ajan 5 (`TrainedModelInferenceAgent`)** 18/22 boyutlu biyomekanik öznitelik matrisi üzerinden kendi eğittiğimiz PyTorch modelleriyle egzersiz sınıfı ve kare bazlı form olasılıklarını üretir.
8. **Görsel Form Geri Bildirimi:** Anatomik eşik değerleri ve PyTorch model çıktıları baz alınarak formun doğruluğu değerlendirilir; işlenmiş video dosyası üzerine (`islenmis_*.mp4`) veya masaüstü arayüzde anlık yeşil/kırmızı iskelet, zaman çizelgesi ve epoch raporlama ekranları üzerinden gösterilir.

### 2.2 v4.0 İki Katmanlı Derin Öğrenme ve 5 Otonom Ajan Mimarisi

```mermaid
flowchart TD
    A["Video Dosyasi / Canli Kamera (OpenCV)"] --> B["Ajan 1: Ana Sporcu Secici (YOLOv11-Pose)"]
    B -->|"Alan + Merkez + Zamansal IoU ile ROI"| C["Ajan 2: Katman 1 Sensor Fuzyonu"]
    B1["YOLOv11-Pose (MS COCO 300 Epoch, 17 Eklem)"] --> C
    B2["MediaPipe PoseLandmarker (BlazePose 33 Eklem)"] --> C
    C -->|"Guven Agirlikli Fuzyon + Moving Average"| D["Ajan 3: Kinematik Kadraj ve Hareket Tanima"]
    D -->|"FRONT / SIDE_LEFT / SIDE_RIGHT + Kural Olasiligi"| E["Trigonometrik Aci (atan2) & scipy.signal.find_peaks"]
    C -->|"18 & 22 Boyutlu Biyomekanik Oznitelik Matrisi"| F["Ajan 5: Katman 2 PyTorch Cikarim (TrainedModelInferenceAgent)"]
    F1["Model A: ExerciseClassifierNet (80 Epoch 1D-CNN + Stat MLP)"] --> F
    F2["Model B: FormQualityClassifierNet (60 Epoch Biyomekanik MLP)"] --> F
    E --> G["Ajan 4: Bolgesel Form Denetimi & Olasilik Fuzyonu"]
    F -->|"ML Egzersiz Olasiligi + ML Form Skoru"| G
    G --> H[("3NF SQLite Veritabani (videos, frames, keypoints, angles)")]
    G --> I["Tkinter Masaustu Arayuzu v4.0 (Canli Analiz, DB Browser, Epoch Raporu)"]
```

| Ajan / Modül | Sınıf / Bileşen | Görevi ve Teknik Katkısı |
|---|---|---|
| **Ajan 1 — Ana Sporcu Seçici** | `ForegroundSubjectSelectorAgent` (`yolo11n-pose.pt`) | Spor salonundaki arka plan kişilerini ve ayna yansımalarını **Alan Oranı + Merkez Yakınlığı + Zamansal IoU** skorlamasıyla eler. Yan çekimlerde ağır dambıl plakaları yüzü kapatsa bile tüm vücut silüetinden ana sporcuya kilitlenir. |
| **Ajan 2 — Sensör Füzyon ve Sıfır Titreme** | `PoseAndKinematicPipeline` (`YOLOv11-Pose` + `pose_landmarker_full.task`) | Ana sporcunun ROI kutusu içinde MediaPipe 33 eklem noktasını çıkarır, YOLOv11-Pose (17 nokta) ile güven ağırlıklı birleştirir ve kısa pencereli hareketli ortalama filtresi ile eklem çizgilerini sıfır titremeyle (*zero-jitter*) vücudun üzerine oturtur. |
| **Ajan 3 — Hareket ve Kadraj Tanıma** | `ExerciseActionRecognitionAgent` | Bilek-omuz dikey konumu, bilek-dirsek oranı, yatay kol açıklığı, gövde eğimi ve omuz/kalça genişlik oranı üzerinden kamera açısını (`FRONT`, `SIDE_LEFT`, `SIDE_RIGHT`) ve hareketi kinematik kurallarla otonom sınıflandırır. |
| **Ajan 4 — Bölgesel Form ve Tekrar Sayma** | `_evaluate_biomechanical_form` & `count_repetitions_find_peaks` | Hareketin birincil eklem açısı üzerinde açı yayı (*arc*) çizer, yan çekimde kameraya yakın kol/bacağı önceliklendirir ve yalnızca ihlal edilen uzvu **KIRMIZI** boyarken doğru uzuvları **YEŞİL** korur. |
| **Ajan 5 — Katman 2 PyTorch Çıkarım Ajanı** | `TrainedModelInferenceAgent` (`egzersiz_siniflandirma_modeli.pt`) | Kendi 12 video / 4.581 kare veri setimizle eğitilmiş **Model A (80 Epoch 1D-CNN + Stat MLP)** ve **Model B (60 Epoch Form MLP)** ağlarını yükler; kayan pencere çıkarımıyla egzersiz sınıfı olasılıklarını Ajan 3 çıktısıyla birleştirir (*fusion*) ve kare bazlı ML form doğruluk skorunu hesaplar. |

---

## 3. Yöntem

### 3.1 İskelet Tespiti ve Koordinat Çıkarma

Ana yöntem olarak hafif ve CPU üzerinde yüksek performans veren **MediaPipe Pose (BlazePose)** mimarisi kullanılmaktadır. Model, insan vücudunun burun, omuz, dirsek, el bileği, kalça, diz ve ayak bileği dâhil **33 ana eklem noktasını** normalize $(x, y, z)$ koordinatlarıyla tespit eder.

- **Görünürlük Eşik Filtresi (`visibility > 0.75`):** Bitirme Projesi Raporu Bölüm 3.1 uyarınca, antrenman sırasında kadraj dışına çıkan veya ağırlık/makine arkasında kalan uzuvların yarattığı gürültüyü engellemek amacıyla yüksek güvenilirlik referansı olarak `visibility > 0.75` eşiği esas alınır.
- **v3.0/v4.0 Hibrit Tamamlama:** Çoklu model (`HYBRID`) modunda ise `YOLOv11-Pose` ile ana sporcu ROI'si izole edilip örtülen eklemler anatomik oranlar ve komşu kare interpolasyonuyla desteklendiği için sistem `visibility_threshold = 0.55` alt sınırından itibaren kararlı çalışabilmektedir (`DatabaseManager` katmanında `vis > 0.50` üstü noktalar kaydedilir).

### 3.2 Sinyal İşleme ve Tekrar Sayma

Her karedeki kritik eklemler $\mathbf{a}, \mathbf{b}, \mathbf{c}$ arasındaki gerçek 2B iç açı, en-boy oranı ($h/w$) düzeltmesiyle `calculate_angle_atan2` fonksiyonu üzerinden hesaplanır:

$$\theta = \left| \operatorname{atan2}(c_y - b_y,\, c_x - b_x) - \operatorname{atan2}(a_y - b_y,\, a_x - b_x) \right| \cdot \frac{180^\circ}{\pi}$$

1. **Gürültü Arındırma (`Moving Average`):** Ham açı zaman serisindeki piksel ve tahmin titremelerini gidermek için kenar dolgulu (*edge-padded*) hareketli ortalama filtresi (`moving_average_filter`, varsayılan pencere boyutu `window_size = 9`) uygulanır.
2. **Tepe ve Çukur Bulma (`scipy.signal.find_peaks`):** Yumuşatılmış açı sinyali üzerinde `find_peaks(smoothed_angle, distance=min_distance, prominence=prom)` ile ekstansiyon tepe noktaları, `-smoothed_angle` üzerinde ise fleksiyon çukur noktaları tespit edilir. Minimum tekrar süresi (`min_rep_duration_sec`) ve hareket açıklığına (*ROM*) uyarlanan dinamik `prominence` eşiği sayesinde mikro titremelerin yanlış tekrar olarak sayılması önlenir.

### 3.3 Kural Tabanlı Bölgesel Form Analizi

Temel form denetimi için biyomekanik ve anatomik açı eşikleri kural tabanlı olarak uygulanır (raporda belirtilen örnek *Squat* diz açısı $< 90^\circ$ veya bel açısının bozulması kuralları dâhil):

- **Bel / Gövde Stabilitesi İhlali:** `hip_torso_angle < 150°` altına düştüğünde (örneğin `VID20261026140133.mp4` videosunun son bölümünde gövde eğiminin `125.0°` seviyesine düşmesi) yalnızca **bel/gövde uzuvları KIRMIZI** renkle işaretlenir; doğru çalışan kollar **YEŞİL** kalır.
- **Sağ–Sol Kol Simetri Sapması:** Ön profil (`FRONT`) çekimlerde sağ ve sol kol açıları arasındaki mutlak fark `14.5°` eşiğini aştığında kollar için simetri uyarısı üretilir.
- **Kontrolsüz Savurma / Tempo İhlali:** Açısal hız türevi ($\left|\Delta \theta / \Delta t\right|$) belirlenen adaptif hız eşiğini aştığında ani ivmelenme (*momentum*) uyarısı kaydedilir.
- **İkinci Aşama Genişletmesi (v4.0 ile Tamamlandı):** Toplanan 3NF zaman serisi açı, koordinat ve simetri verilerinden 18 ve 22 boyutlu biyomekanik öznitelik vektörleri çıkarılarak **Bölüm 6**'da ayrıntılandırılan PyTorch derin öğrenme modellerinin (`ExerciseClassifierNet` ve `FormQualityClassifierNet`) eğitimine doğrudan girdi sağlanmıştır.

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
- **Mevcut `antrenman_analiz.db` Hacmi:**
  - `videos`: **12** antrenman videosu özeti
  - `frames`: **4.581** zaman damgalı video karesi
  - `keypoints`: **151.173** adet 3B eklem koordinatı
  - `angles`: **22.905** adet trigonometrik (`atan2`) ve filtrelenmiş açı kaydı

---

## 5. Deneysel Sonuçlar (12 Antrenman Videosu) ve Zaman Serisi Analizi

Sistemin Çoklu Model (`YOLOv11-Pose + MediaPipe PoseLandmarker`) boru hattı ile analiz edilen 12 gerçek antrenman videosundan elde edilen deneysel sonuçlar aşağıdadır:

| # | Video Dosyası | Algılanan Kadraj | Algılanan Egzersiz | Birincil Eklem Açısı | Tekrar (`find_peaks`) | ROM | Form Doğruluğu ve Biyomekanik Durum |
|---:|---|---|---|---|---:|---:|---|
| 1 | `VID20261012132043.mp4` | Ön Profil (`FRONT`) | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 3 Tekrar | 92.5° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 2 | `VID20261012132100.mp4` | Yan Profil (`SIDE_RIGHT`) | Pec Deck / Machine Chest Fly (Göğüs Açış) | `chest_fly_angle` | 2 Tekrar | 98.5° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 3 | `VID20261016125135.mp4` | Ön Profil (`FRONT`) | Incline Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 4 Tekrar | 147.6° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 4 | `VID20261016125156.mp4` | Ön Profil (`FRONT`) | Incline Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 2 Tekrar | 158.8° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 5 | `VID20261016125216.mp4` | Yan Profil (`SIDE_RIGHT`) | Incline Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 1 Tekrar | 138.9° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 6 | `VID20261016130540.mp4` | Ön Profil (`FRONT`) | Incline Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 3 Tekrar | 158.7° | **%98.8 Doğru** — 5 karede (%1.2) ani açısal ivmelenme notu |
| 7 | `VID20261016130849.mp4` | Yan Profil (`SIDE_RIGHT`) | Incline Chest Press (Üst Göğüs İtiş) | `elbow_angle` | 11 Tekrar | 173.9° | **%99.6 Doğru** — 4 karede (%0.4) ani açısal ivmelenme notu |
| 8 | `VID20261016132744.mp4` | Ön Profil (`FRONT`) | Seated Dumbbell Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 Tekrar | 105.2° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 9 | `VID20261016132804.mp4` | Yan Profil (`SIDE_RIGHT`) | Seated Dumbbell Shoulder Press (Omuz İtiş) | `shoulder_angle` | 2 Tekrar | 172.7° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 10 | `VID20261026140055.mp4` | Yan Profil (`SIDE_LEFT`) | Cable Triceps Pushdown (Arka Kol İtiş) | `elbow_angle` | 4 Tekrar | 81.5° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |
| 11 | `VID20261026140133.mp4` | Yan Profil (`SIDE_RIGHT`) | Cable Triceps Pushdown (Arka Kol İtiş) | `elbow_angle` | 2 Tekrar | 155.9° | **%67.3 Doğru / %32.7 Hatalı** — 88 karede bel/gövde dikliği `< 150°` (Min: `125.0°`, Kırmızı Uyarı) |
| 12 | `VID20261026140145.mp4` | Yan Profil (`SIDE_RIGHT`) | Cable Triceps Pushdown (Arka Kol İtiş) | `elbow_angle` | 7 Tekrar | 95.7° | **%100.0 Doğru** — Kusursuz Yeşil İskelet |

### Zaman Serisi Açı Eğrileri ve Tepe Noktası Analiz Panosu

Aşağıdaki görsel, `plot_analysis_dashboard.py` tarafından doğrudan `antrenman_analiz.db` veritabanındaki 12 videonun ham (`raw_angle_deg`) ve hareketli ortalama (`smoothed_angle_deg`) sinyalleri üzerinden üretilmiştir; tepe (*peak*), çukur (*trough*) ve kırmızı form bozulması bölgelerini göstermektedir:

![12 Antrenman Videosu Zaman Serisi ve Tepe Noktası Analizi](spor_algilama_zaman_serisi_analizi.png)

---

## 6. Katman 2 — Kendi Veri Setimizle Eğitilen PyTorch Derin Öğrenme Modelleri (`egitim_ve_degerlendirme.py`)

### 6.1 İki Katmanlı Derin Öğrenme Mimarisi

Sistem, tek bir hazır model kullanmak yerine **iki katmanlı (hiyerarşik) bir derin öğrenme mimarisi** uygular:

1. **Katman 1 — Ön Eğitimli Poz Kestirimi (*Pre-trained Pose Estimation*):**
   - **YOLOv11-Pose (`yolo11n-pose.pt`):** **MS COCO Keypoints** veri seti üzerinde **300 Epoch** ön eğitimli 17 eklemli ağ; salondaki arka plan kişilerini eleyerek ana sporcu ROI'sini seçer.
   - **MediaPipe PoseLandmarker (`pose_landmarker_full.task`):** **BlazePose** mimarisiyle 33 adet 3 boyutlu eklem noktasını $(x, y, z, \text{visibility} > 0.75)$ çıkarır.
2. **3NF SQLite Öznitelik Çıkarım Köprüsü (*Zero Train-Serving Skew*):**
   - `antrenman_analiz.db` veritabanındaki 12 antrenman videosu (**4.581 kare**, **151.173 eklem**, **22.905 açı**) üzerinde hem eğitim (`egitim_ve_degerlendirme.py`) hem de canlı çıkarım (`TrainedModelInferenceAgent`) aynı `extract_biomechanical_feature_matrix` (18 boyut) ve `extract_form_feature_matrix` (22 boyut) fonksiyonlarını kullanır; böylece **eğitim–servis sapması (*train-serving skew*) sıfırdır**.
3. **Katman 2 — Kendi Veri Setimizle Eğitilen PyTorch Modelleri (`egzersiz_siniflandirma_modeli.pt`):**
   - **Model A (`ExerciseClassifierNet`):** Kayan zaman pencereleri üzerinden 4 egzersiz sınıfını tanıyan **80-Epoch** 1D-CNN + Pencere İstatistik MLP ağı.
   - **Model B (`FormQualityClassifierNet`):** Kare bazlı 22 biyomekanik öznitelik üzerinden doğru/hatalı form sınıflandırması yapan **60-Epoch** `BatchNorm + GELU` MLP ağı.

```mermaid
flowchart LR
    L1["Katman 1: Pre-trained Modeller\n(YOLOv11-Pose MS COCO 300 Epoch\n+ MediaPipe BlazePose 33 Landmark)"] --> DB[("3NF SQLite Veritabani\n12 Video / 4.581 Kare\nantrenman_analiz.db")]
    DB --> FE["Ortak Oznitelik Cikarimi\n18 Temel + 4 Form Ek Oznitelik\n(Zero Train-Serving Skew)"]
    FE -->|"14 View-Invariant Kanal\nwindow=30, stride=5"| MA["Katman 2 - Model A\nExerciseClassifierNet\n(80 Epoch, 1D-CNN + Stat MLP)"]
    FE -->|"22 Biyomekanik Oznitelik\nClass-Weighted [8.0, 1.0]"| MB["Katman 2 - Model B\nFormQualityClassifierNet\n(60 Epoch, BatchNorm + GELU MLP)"]
    MA --> PT["egzersiz_siniflandirma_modeli.pt\n(Ajan 5: TrainedModelInferenceAgent)"]
    MB --> PT
```

### 6.2 Model A (`ExerciseClassifierNet` — 1D-CNN + Pencere İstatistik MLP)

- **Mimari Tasarım:** 18 boyutlu temel biyomekanik matrisin içinden kamera açısına (Ön / Yan profil) ve gövde ölçeğine karşı dayanıklı **14 bakış açısından bağımsız (*view-invariant*) kanal** (`VIEW_INVARIANT_INDICES`) seçilir. Ağ iki paralel koldan beslenir:
  1. **Zamansal Evrişim Kolu (`Conv1d`):** `14 → 24 (k=5) → 32 (k=3)` kanal geçişli `BatchNorm1d + GELU + Dropout(0.30)` blokları ve global *mean + max pooling* (`64` boyut).
  2. **Pencere İstatistik MLP Kolu:** Her pencere için zaman ekseninde `mean, std, min, max` özetlerini (`14 × 4 = 56` boyut) işleyen `Linear(56 → 24) + BatchNorm1d + GELU` katmanı.
  - Birleştirilen `88` boyutlu temsil, `32 → 4` sınıflandırma başlığına aktarılır.
- **Sızıntısız Video Bazlı Bölme (*Leakage-Free Video-Level Split*):** Aynı videoya ait pencerelerin hem eğitim hem test kümesine düşerek yapay yüksek skor üretmesini önlemek için videolar **dosya düzeyinde** kesin olarak ayrılmıştır:
  - **Eğitim Kümesi (8 Video — 640 Pencere):** `VID20261012132043.mp4` (59), `VID20261016125135.mp4` (69), `VID20261016125156.mp4` (54), `VID20261016125216.mp4` (45), `VID20261016130849.mp4` (180), `VID20261016132804.mp4` (61), `VID20261026140133.mp4` (48), `VID20261026140145.mp4` (124).
  - **Hiç Görülmemiş Test Kümesi (4 Video — 211 Pencere):** `VID20261012132100.mp4` (22), `VID20261016130540.mp4` (81), `VID20261016132744.mp4` (58), `VID20261026140055.mp4` (50).
- **Hiperparametreler:**
  - **Epoch:** `80` (Seçilen en iyi checkpoint: **Epoch 52/80**)
  - **Batch Size:** `16`
  - **Optimizasyon:** `AdamW (lr = 1e-3, weight_decay = 1e-2)` + `CosineAnnealingLR`
  - **Kayıp Fonksiyonu:** `Class-Weighted CrossEntropyLoss` (Sınıf ağırlıkları: `[2.7119, 0.4598, 2.6230, 0.9302]`) + `WeightedRandomSampler`
  - **Kayan Pencere Parametreleri:** `window_size = 30`, `stride = 5`, `dropout = 0.30`, `seed = 42`
- **Genel Test Başarımı (Hiç Görülmemiş 4 Test Videosu):**
  - **Pencere Test Accuracy:** **%84.36** (`178 / 211` doğru pencere)
  - **Macro Precision:** **%88.28**
  - **Macro Recall:** **%87.76**
  - **Macro F1-Score:** **%87.69** (Weighted F1: `%84.54`)
  - **Video Bazlı Test Doğruluğu (Majority/Mean Prob Aggregation):** **%100.0 (4 / 4 görülmemiş test videosu doğru sınıflandırıldı)**

#### Model A — 4 Sınıf Bazlı Precision / Recall / F1-Score Tablosu

| Sınıf ID | Egzersiz Sınıfı | Destek (Test Penceresi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Pec Deck Fly** (`Pec Deck / Machine Chest Fly`) | 22 | **%100.00** | **%95.45** | **%97.67** |
| `1` | **Incline Chest Press** (`Üst Göğüs İtiş`) | 81 | **%85.51** | **%72.84** | **%78.67** |
| `2` | **Shoulder Press** (`Seated Dumbbell Shoulder Press`) | 58 | **%67.61** | **%82.76** | **%74.42** |
| `3` | **Triceps Pushdown** (`Cable Triceps Pushdown`) | 50 | **%100.00** | **%100.00** | **%100.00** |
| — | **Macro Ortalama / Genel (211 Pencere)** | **211** | **%88.28** | **%87.76** | **%87.69** |

#### Model A — Hiç Görülmemiş 4 Test Videosu Bazlı Tahmin Sonuçları

| Test Videosu | Gerçek Sınıf | Tahmin Edilen Sınıf | Pencere Doğruluğu | Ortalama Sınıf Olasılığı | Video Sonucu |
|---|---|---|---:|---:|:---:|
| `VID20261012132100.mp4` | Pec Deck Fly | Pec Deck Fly | `%95.45` (`21/22`) | `%67.22` | **Doğru** |
| `VID20261016130540.mp4` | Incline Chest Press | Incline Chest Press | `%72.84` (`59/81`) | `%67.26` | **Doğru** |
| `VID20261016132744.mp4` | Shoulder Press | Shoulder Press | `%82.76` (`48/58`) | `%59.75` | **Doğru** |
| `VID20261026140055.mp4` | Triceps Pushdown | Triceps Pushdown | `%100.00` (`50/50`) | `%90.55` | **Doğru** |

### 6.3 Model B (`FormQualityClassifierNet` — Biyomekanik Form Sınıflandırma MLP)

- **Mimari Tasarım:** 18 temel özniteliğe ek olarak sağ–sol omuz dikey eğimi (`sh_lr_tilt`), sağ–sol kalça dikey eğimi (`hip_lr_tilt`), dirsek dikey asimetrisi (`elbow_asym_y`) ve maksimum açısal hız (`max_abs_ang_vel`) olmak üzere **22 kare bazlı biyomekanik öznitelik** girdi alır; 3 katmanlı `Linear(22 → 64 → 32 → 2) + BatchNorm1d + GELU + Dropout(0.25 / 0.20)` yapısı ile her kare için `Hatalı Form (0)` / `Doğru Form (1)` olasılığı üretir.
- **Sınıf Dengesizliği (*Class Imbalance*) ve Zamansal Blok Bölme:**
  - Veri setindeki **4.486 Doğru Form (`1`)** karşısında **95 Hatalı Form (`0`)** bulunmasından kaynaklanan ~47:1 sınıf dengesizliği problemini çözmek için **`Class-Weighted CrossEntropyLoss [8.0, 1.0]`** uygulanmıştır.
  - Komşu kareler arası sızıntıyı engellemek için rastgele kare bölmesi yerine **Zamansal Blok Bölme (~%75 Train / ~%25 Val)** uygulanmıştır (`VID20261026140133.mp4` içindeki 87 hatalı karenin `61` Train `[182-242]` / `26` Val `[243-268]` blokları, `VID20261016130849.mp4` için `2/2` ve `VID20261016130540.mp4` için `0/4` bitişik zaman blokları):
    - **Train Kümesi:** `3.459` kare (`63` Hatalı Form, `3.396` Doğru Form)
    - **Val Kümesi:** `1.122` kare (`32` Hatalı Form, `1.090` Doğru Form)
- **Hiperparametreler:**
  - **Epoch:** `60` (Seçilen en iyi checkpoint: **Epoch 14/60**)
  - **Batch Size:** `32`
  - **Optimizasyon:** `AdamW (lr = 1e-3, weight_decay = 2e-2)` + `CosineAnnealingLR`
  - **Kayıp Fonksiyonu:** `Class-Weighted CrossEntropyLoss` (`weights = [8.0, 1.0]`)
- **Doğrulama Sonuçları:**
  - **Val Accuracy:** **%98.84** (`1.109 / 1.122` doğru kare)
  - **Macro Precision:** **%89.12** | **Macro Recall:** **%90.30** | **Macro F1-Score:** **%89.70** (Weighted F1: `%98.85`)

#### Model B — Sınıf Bazlı Precision / Recall / F1-Score Tablosu

| Sınıf ID | Form Etiketi | Destek (Val Karesi) | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|
| `0` | **Hatalı Form (`0`)** | 32 | **%78.79** | **%81.25** | **%80.00** |
| `1` | **Doğru Form (`1`)** | 1.090 | **%99.45** | **%99.36** | **%99.40** |
| — | **Macro Ortalama / Genel (1.122 Kare)** | **1.122** | **%89.12** | **%90.30** | **%89.70** |

### 6.4 Eğitim Eğrileri ve Karmaşıklık Matrisleri (*Confusion Matrix*)

Aşağıdaki grafikler `egitim_ve_degerlendirme.py` tarafından saf PyTorch + NumPy + Matplotlib ile `model_egitim_metrikleri.json` kayıtlarından üretilmiştir:

![Epoch vs Loss ve Accuracy](egitim_epoch_loss_accuracy.png)

![Confusion Matrix](egitim_confusion_matrix.png)

---

## 7. Masaüstü Programı (GUI v4.0) Kurulum ve Kullanım Kılavuzu

### 7.1 Gereksinimler

- **Python:** 3.10 veya üzeri
- **Kütüphaneler (`requirements.txt`):** `opencv-python>=4.8.0`, `mediapipe>=0.10.0`, `ultralytics>=8.3.0`, `torch>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.7.0`, `pillow>=10.0.0`
- **Model Ağırlıkları:**
  - Katman 1: `yolo11n-pose.pt` ve `pose_landmarker_full.task`
  - Katman 2: `egzersiz_siniflandirma_modeli.pt` (proje kök dizininde yer alır; istendiğinde yeniden eğitilebilir)

### 7.2 Kurulum Adımları

```bash
# 1. Sanal ortam oluşturun ve aktif edin (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

### 7.3 Masaüstü Arayüzünü Başlatma (GUI v4.0)

Windows'ta doğrudan **`Baslat.bat`** dosyasına çift tıklayabilir veya terminalden aşağıdaki komutu çalıştırabilirsiniz:

```bash
python kas_analiz_arayuzu.py
```

#### Arayüz Kullanım Özellikleri (v4.0)

- **📂 Video Yükle ve Analiz Et:** Seçtiğiniz `.mp4` antrenman videosunu analiz eder, iskelet ve eklem açı yayını video üzerinde oynatır, alt zaman çizelgesinde (*timeline*) ve canlı açı grafiğinde tepe/çukur/hata bölgelerini gösterir. Ayrıca **Ajan 5 (`TrainedModelInferenceAgent`)** aracılığıyla kendi eğittiğimiz PyTorch modellerinin egzersiz güven oranını (`ml_confidence`) ve ML form skorunu (`ml_form_score`) rapor panelinde sunar.
- **🤖 Algılama Modeli Seçicisi:** Üst araç çubuğundan anlık olarak modeller arasında geçiş yapabilirsiniz:
  - **Hibrit (PyTorch + YOLOv11 + MediaPipe)** *(Önerilen — Katman 1 sensör füzyonu + Katman 2 PyTorch Ajan 5 çıkarımı ve sıfır titreme)*
  - **YOLOv11-Pose**
  - **MediaPipe Tasks**
- **🧠 Model Eğitimi & Epoch Raporu (`TrainingReportWindow`):** Üst araç çubuğundaki **"🧠 Model Eğitimi & Epoch Raporu"** butonuyla açılan 3 sekmeli pencerede:
  1. *📈 Epoch vs. Loss & Accuracy Grafiği* (`egitim_epoch_loss_accuracy.png`)
  2. *🎯 Confusion Matrix & Etiket Dağılımı* (`egitim_confusion_matrix.png` + sınıf bazlı Precision/Recall/F1 tablosu)
  3. *⚙️ Model Mimarisi & Yeniden Eğit* (Katman 1 ve Katman 2 özetleri ile **"🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit"** tek tıkla yeniden eğitim ve canlı eğitim logu)
- **🗄️ 3NF Veritabanı Kayıtları & Dışa Aktar (`DatabaseBrowserWindow`):** `antrenman_analiz.db` içindeki `videos`, `frames`, `keypoints` ve `angles` tablolarını canlı inceleme ve CSV/SQL dışa aktarma penceresi.
- **🎥 Canlı Kamera (WebCam):** Web kamerası üzerinden `LiveCameraThreadingSystem` ile gerçek zamanlı iskelet tespiti ve anlık açı/form geri bildirimi başlatır.
- **💾 İşlenmiş Videoyu Kaydet:** İskelet, açı yayı ve biyomekanik uyarıların işlendiği videoyu `.mp4` olarak dışa aktarır.

### 7.4 Komut Satırı İşlemleri (Toplu Analiz, PyTorch Eğitimi ve Grafik Üretimi)

```bash
# downloads/ klasöründeki tüm videoları analiz edip antrenman_analiz.db veritabanına yazar
python kas_analiz_sistemi.py

# 3NF veritabanındaki verilerle Model A (80 Epoch) ve Model B (60 Epoch) PyTorch modellerini eğitir,
# egzersiz_siniflandirma_modeli.pt, model_egitim_metrikleri.json ve eğitim grafiklerini üretir
python egitim_ve_degerlendirme.py

# Veritabanındaki verilerden 12 videoluk zaman serisi analiz görselini üretir
python plot_analysis_dashboard.py
```

### 7.5 Proje Dosya Yapısı

```text
kas_analiz_projesi/
├── kas_analiz_arayuzu.py                  # Tkinter + OpenCV Masaüstü Görsel Analiz Arayüzü (v4.0)
├── kas_analiz_sistemi.py                  # İki Katmanlı Füzyon, 5 Otonom Ajan (Ajan 5 dahil), DB ve Threading Motoru
├── egitim_ve_degerlendirme.py             # Katman 2 PyTorch Eğitim & Değerlendirme (Model A: 80 Epoch, Model B: 60 Epoch)
├── egzersiz_siniflandirma_modeli.pt       # Eğitilmiş PyTorch Model A & Model B Ağırlıkları + Normalizasyon İstatistikleri
├── model_egitim_metrikleri.json           # Epoch Geçmişi, Confusion Matrix, Precision/Recall/F1 ve Test Raporu JSON'u
├── egitim_epoch_loss_accuracy.png         # Model A (80 Epoch) ve Model B (60 Epoch) Epoch vs. Loss/Accuracy Grafiği
├── egitim_confusion_matrix.png            # Model A (4x4) ve Model B (2x2) Karmaşıklık Matrisi Görseli
├── plot_analysis_dashboard.py             # 12 Videoluk Zaman Serisi ve Find-Peaks Analiz Panosu Üreticisi
├── schema_3nf.sql                         # 3NF SQLite Veritabanı Şeması (videos, frames, keypoints, angles)
├── antrenman_analiz.db                    # 12 Antrenman Videosunun İşlenmiş 3NF SQLite Veritabanı
├── spor_algilama_zaman_serisi_analizi.png # 12 Videoluk Zaman Serisi ve Tepe Noktası Analiz Görseli
├── yolo11n-pose.pt                        # Katman 1: Ultralytics YOLOv11-Pose (MS COCO 300 Epoch) Model Ağırlığı
├── pose_landmarker_full.task              # Katman 1: MediaPipe BlazePose 33 Landmark Model Dosyası
├── requirements.txt                       # Python Kütüphane Bağımlılıkları (torch>=2.0.0 dahil)
├── Baslat.bat                             # Windows Tek Tık Masaüstü Programı Başlatıcı
├── GitHub_Yukle.bat                       # Windows Tek Tık GitHub Yükleme Betiği
├── GITHUB_YUKLEME_REHBERI.md              # Adım Adım GitHub Yükleme Kılavuzu
├── .gitignore                             # Git Hariç Tutma Kuralları (venv ve büyük MP4 videoları hariç)
└── README.md                              # Bitirme Projesi Akademik ve Teknik Dokümantasyonu (v4.0)
```

---

## 8. GitHub'a Yükleme

Bu projeyi kendi GitHub hesabınıza aktarmak için **`GitHub_Yukle.bat`** betiğini çalıştırabilir veya ayrıntılı talimatlar için [GITHUB_YUKLEME_REHBERI.md](GITHUB_YUKLEME_REHBERI.md) dosyasını inceleyebilirsiniz.
