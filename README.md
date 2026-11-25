# Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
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
| **Sürüm** | **v3.0** (Çoklu Model Sensör Füzyonu, Otonom Ajanlar ve Masaüstü GUI) |

---

## 1. Proje Özeti

Bu projede, direnç antrenmanlarındaki (*Squat*, *Bicep Curl*, *Pec Deck / Machine Chest Fly*, *Incline Chest Press*, *Seated Dumbbell Shoulder Press*, *Cable Triceps Pushdown*) hareketlerin kayıtlı video dosyaları ve canlı kamera akışları üzerinden analiz edilerek **tekrar (rep) sayısının otonom olarak hesaplanması**, **egzersiz sınıfının ve kamera kadrajının (Ön / Yan profil) tanınması** ve **biyomekanik form bozukluklarının tespit edilmesi** amaçlanmaktadır.

Sistem, Bitirme Projesi Kaynak ve Yöntem Raporu doğrultusunda **iki dönemli (iki aşamalı)** bir mühendislik mimarisi üzerine tasarlanmış ve **v3.0 Çoklu Model & Otonom Ajan** yetenekleriyle masaüstü uygulamasına dönüştürülmüştür:

1. **1. Dönem — Video İşleme Boru Hattı, 3NF SQLite Veritabanı ve Zaman Serisi Analizi:**
   - Sisteme yüklenen antrenman video dosyalarından (`OpenCV`) kareler okunur ve derin öğrenme tabanlı poz tahmin modelleriyle 3 boyutlu iskelet koordinatları çıkarılır.
   - Çıkarılan meta veriler, kare zaman damgaları, eklem koordinatları ve trigonometrik (`atan2`) açı serileri **3. Normal Form (3NF)** kurallarına göre tasarlanmış SQLite veritabanına (`antrenman_analiz.db`) toplu (*batch*) olarak kaydedilir.
   - Kaydedilen açı sinyalleri üzerinde hareketli ortalama (*Moving Average*) ve `scipy.signal.find_peaks` algoritmaları uygulanarak tekrar sayımı ve form doğruluk puanlaması yapılır.
2. **2. Dönem — `threading` Tabanlı Canlı Kamera ve Anlık Form Geri Bildirimi:**
   - Dosya okuma yapısından gerçek zamanlı web kamerası (`WebCam`) akışına geçilerek, tampon (*buffer*) şişmesini ve görüntü gecikmesini (*latency*) sıfırlamak amacıyla **üretici-tüketici (*Producer-Consumer*) `threading` mimarisi** (`LiveCameraThreadingSystem`) ve Tkinter/OpenCV masaüstü arayüzü (`kas_analiz_arayuzu.py`) geliştirilmiştir.
   - Canlı akışta ve kayıtlı videolarda doğru eklemler parlak **YEŞİL**, biyomekanik sınırı ihlal eden uzuvlar ise bölgesel **KIRMIZI** renk ile anlık olarak ekrana çizilir (*render*).

---

## 2. Sistem Akışı ve Çoklu Model / Ajan Mimarisi

### 2.1 Temel Teknik İşlem Akışı

Kullanıcının antrenman verisi sistem içerisinde aşağıdaki uçtan uca teknik adımlardan geçer:

1. **Veri Girişi:** Kullanıcı 1. dönemde video dosyasını (`.mp4`) yükler veya 2. dönemde canlı kamera karşısında egzersizi gerçekleştirir.
2. **Kare Okuma ve Renk Dönüşümü:** `OpenCV` kütüphanesi ile video kareleri (*frames*) okunur, EXIF/yönelim düzeltmesi uygulanır ve `RGB` formatına dönüştürülür.
3. **3B İskelet ve Görünürlük Çıkarımı:** MediaPipe Pose (**BlazePose**) ve **YOLOv11-Pose** modelleri kullanılarak her kare için **33 eklem noktasının** (*landmark*) 3 boyutlu uzaysal koordinatları $(x, y, z)$ ve görünürlük (*visibility*) güven skorları çıkarılır.
4. **Filtreleme ve Optimizasyon:** Düşük güvenilirlik skoruna sahip koordinatlar görünürlük filtresinden geçirilir; performans optimizasyonu için gerektiğinde kare atlama (*frame skipping*) uygulanır.
5. **Trigonometrik İç Açı Hesaplama:** `atan2` fonksiyonu kullanılarak en-boy oranı (*aspect ratio*) düzeltmeli kritik eklem noktaları arasındaki iç açılar (omuz, dirsek, göğüs açıklığı, kalça-gövde, diz-ayak bileği) hesaplanır.
6. **3NF Veritabanı Kaydı:** Elde edilen video meta verileri, kare indeksleri, eklem koordinatları ve eklem açıları SQLite veritabanında 3NF kurallarına uygun tablolarda (`videos`, `frames`, `keypoints`, `angles`) saklanır.
7. **Zaman Serisi Tekrar Sayımı:** Zaman serisi halindeki filtrelenmiş açı verileri üzerinde `scipy.signal.find_peaks` kullanılarak tepe (ekstansiyon) ve çukur (fleksiyon) noktaları tespit edilir ve toplam tekrar (*rep*) sayısı hesaplanır.
8. **Görsel Form Geri Bildirimi:** Anatomik eşik değerleri baz alınarak formun doğruluğu değerlendirilir; 1. dönemde işlenmiş video dosyası üzerine (`islenmis_*.mp4`) çizilirken, 2. dönemde masaüstü arayüzde anlık yeşil/kırmızı iskelet ve zaman çizelgesi uyarıları olarak gösterilir.

### 2.2 v3.0 Çoklu Model (Multi-Model) ve 4 Otonom Ajan Mimarisi

```mermaid
flowchart TD
    A["Video Dosyasi / Canli Kamera (OpenCV)"] --> B["Ajan 1: Ana Sporcu Secici (YOLOv11-Pose)"]
    B -->|"Alan + Merkez + Zamansal IoU ile ROI"| C["Ajan 2: Coklu Model Sensor Fuzyonu"]
    B1["YOLOv11-Pose (17 COCO Eklem)"] --> C
    B2["MediaPipe PoseLandmarker (33 BlazePose Eklem)"] --> C
    C -->|"Guven Agirlikli Fuzyon + Moving Average"| D["Ajan 3: Otonom Hareket ve Kadraj Tanima"]
    D -->|"FRONT / SIDE_LEFT / SIDE_RIGHT + Egzersiz Sinifi"| E["Trigonometrik Aci (atan2) & scipy.signal.find_peaks"]
    E --> F["Ajan 4: Bolgesel Form Denetimi (Yesil / Kirmizi Iskelet)"]
    F --> G[("3NF SQLite Veritabani (videos, frames, keypoints, angles)")]
    F --> H["Tkinter Masaustu Arayuzu & Zaman Serisi Grafigi"]
```

| Ajan / Modül | Sınıf / Bileşen | Görevi ve Teknik Katkısı |
|---|---|---|
| **Ajan 1 — Ana Sporcu Seçici** | `ForegroundSubjectSelectorAgent` (`yolo11n-pose.pt`) | Spor salonundaki arka plan kişilerini ve ayna yansımalarını **Alan Oranı + Merkez Yakınlığı + Zamansal IoU** skorlamasıyla eler. Yan çekimlerde ağır dambıl plakaları yüzü kapatsa bile tüm vücut silüetinden ana sporcuya kilitlenir. |
| **Ajan 2 — Sensör Füzyon ve Sıfır Titreme** | `PoseAndKinematicPipeline` (`YOLOv11-Pose` + `pose_landmarker_full.task`) | Ana sporcunun ROI kutusu içinde MediaPipe 33 eklem noktasını çıkarır, YOLOv11-Pose (17 nokta) ile güven ağırlıklı birleştirir ve kısa pencereli hareketli ortalama filtresi ile eklem çizgilerini sıfır titremeyle (*zero-jitter*) vücudun üzerine oturtur. |
| **Ajan 3 — Hareket ve Kadraj Tanıma** | `ExerciseActionRecognitionAgent` | Bilek-omuz dikey konumu, bilek-dirsek oranı, yatay kol açıklığı, gövde eğimi ve omuz/kalça genişlik oranı üzerinden kamera açısını (`FRONT`, `SIDE_LEFT`, `SIDE_RIGHT`) ve hareketi otonom sınıflandırır. |
| **Ajan 4 — Bölgesel Form ve Tekrar Sayma** | `_evaluate_biomechanical_form` & `count_repetitions_find_peaks` | Hareketin birincil eklem açısı üzerinde açı yayı (*arc*) çizer, yan çekimde kameraya yakın kol/bacağı önceliklendirir ve yalnızca ihlal edilen uzvu **KIRMIZI** boyarken doğru uzuvları **YEŞİL** korur. |

---

## 3. Yöntem

### 3.1 İskelet Tespiti ve Koordinat Çıkarma

Ana yöntem olarak hafif ve CPU üzerinde yüksek performans veren **MediaPipe Pose (BlazePose)** mimarisi kullanılmaktadır. Model, insan vücudunun burun, omuz, dirsek, el bileği, kalça, diz ve ayak bileği dâhil **33 ana eklem noktasını** normalize $(x, y, z)$ koordinatlarıyla tespit eder.

- **Görünürlük Eşik Filtresi (`visibility > 0.75`):** Bitirme Projesi Raporu Bölüm 3.1 uyarınca, antrenman sırasında kadraj dışına çıkan veya ağırlık/makine arkasında kalan uzuvların yarattığı gürültüyü engellemek amacıyla yüksek güvenilirlik referansı olarak `visibility > 0.75` eşiği esas alınır.
- **v3.0 Hibrit Tamamlama:** Çoklu model (`HYBRID`) modunda ise `YOLOv11-Pose` ile ana sporcu ROI'si izole edilip örtülen eklemler anatomik oranlar ve komşu kare interpolasyonuyla desteklendiği için sistem `visibility_threshold = 0.55` alt sınırından itibaren kararlı çalışabilmektedir (`DatabaseManager` katmanında `vis > 0.50` üstü noktalar kaydedilir).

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
- **İkinci Aşama Genişletmesi:** Toplanan 3NF zaman serisi açı ve simetri verilerinden istatistiksel öznitelikler (ROM, tepe/çukur aralığı, açısal hız varyansı, simetri sapması) çıkarılarak ileri aşama makine öğrenmesi sınıflandırma modellerine entegre edilmeye hazır hâle getirilmiştir.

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

Sistemin v3.0 Çoklu Model (`YOLOv11-Pose + MediaPipe PoseLandmarker`) boru hattı ile analiz edilen 12 gerçek antrenman videosundan elde edilen deneysel sonuçlar aşağıdadır:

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

## 6. Masaüstü Programı Kurulum ve Kullanım Kılavuzu

### 6.1 Gereksinimler

- **Python:** 3.10 veya üzeri
- **Kütüphaneler (`requirements.txt`):** `opencv-python>=4.8.0`, `mediapipe>=0.10.0`, `ultralytics>=8.3.0`, `torch>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.7.0`, `pillow>=10.0.0`
- **Model Ağırlıkları:** `yolo11n-pose.pt` ve `pose_landmarker_full.task` (proje kök dizininde yer alır)

### 6.2 Kurulum Adımları

```bash
# 1. Sanal ortam oluşturun ve aktif edin (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

### 6.3 Masaüstü Arayüzünü Başlatma

Windows'ta doğrudan **`Baslat.bat`** dosyasına çift tıklayabilir veya terminalden aşağıdaki komutu çalıştırabilirsiniz:

```bash
python kas_analiz_arayuzu.py
```

#### Arayüz Kullanım Özellikleri

- **📂 Video Yükle ve Analiz Et:** Seçtiğiniz `.mp4` antrenman videosunu analiz eder, iskelet ve eklem açı yayını video üzerinde oynatır, alt zaman çizelgesinde (*timeline*) ve canlı açı grafiğinde tepe/çukur/hata bölgelerini gösterir.
- **🤖 Algılama Modeli Seçicisi:** Üst araç çubuğundan anlık olarak modeller arasında geçiş yapabilirsiniz:
  - **Hibrit (YOLOv11 + MediaPipe)** *(Önerilen — en yüksek isabet ve sıfır titreme)*
  - **YOLOv11-Pose**
  - **MediaPipe Tasks**
- **🎥 Canlı Kamera (WebCam):** Web kamerası üzerinden gerçek zamanlı iskelet tespiti ve anlık açı/form geri bildirimi başlatır.
- **💾 İşlenmiş Videoyu Kaydet:** İskelet, açı yayı ve biyomekanik uyarıların işlendiği videoyu `.mp4` olarak dışa aktarır.

### 6.4 Komut Satırı İşlemleri (Toplu Analiz ve Grafik Üretimi)

```bash
# downloads/ klasöründeki tüm videoları analiz edip antrenman_analiz.db veritabanına yazar
python kas_analiz_sistemi.py

# Veritabanındaki verilerden 12 videoluk zaman serisi analiz görselini üretir
python plot_analysis_dashboard.py
```

### 6.5 Proje Dosya Yapısı

```text
kas_analiz_projesi/
├── kas_analiz_arayuzu.py                  # Tkinter + OpenCV Masaüstü Görsel Analiz Arayüzü (v3.0)
├── kas_analiz_sistemi.py                  # Çoklu Model Füzyonu, 4 Ajan, Sinyal İşleme, DB ve Threading Motoru
├── plot_analysis_dashboard.py             # 12 Videoluk Zaman Serisi ve Find-Peaks Analiz Panosu Üreticisi
├── schema_3nf.sql                         # 3NF SQLite Veritabanı Şeması (videos, frames, keypoints, angles)
├── antrenman_analiz.db                    # 12 Antrenman Videosunun İşlenmiş 3NF SQLite Veritabanı
├── spor_algilama_zaman_serisi_analizi.png # 12 Videoluk Zaman Serisi ve Tepe Noktası Analiz Görseli
├── yolo11n-pose.pt                        # Ultralytics YOLOv11-Pose Model Ağırlığı
├── pose_landmarker_full.task              # MediaPipe BlazePose 33 Landmark Model Dosyası
├── requirements.txt                       # Python Kütüphane Bağımlılıkları
├── Baslat.bat                             # Windows Tek Tık Masaüstü Programı Başlatıcı
├── GitHub_Yukle.bat                       # Windows Tek Tık GitHub Yükleme Betiği
├── GITHUB_YUKLEME_REHBERI.md              # Adım Adım GitHub Yükleme Kılavuzu
├── .gitignore                             # Git Hariç Tutma Kuralları (venv ve büyük MP4 videoları hariç)
└── README.md                              # Bitirme Projesi Akademik ve Teknik Dokümantasyonu
```

---

## 7. GitHub'a Yükleme

Bu projeyi kendi GitHub hesabınıza aktarmak için **`GitHub_Yukle.bat`** betiğini çalıştırabilir veya ayrıntılı talimatlar için [GITHUB_YUKLEME_REHBERI.md](GITHUB_YUKLEME_REHBERI.md) dosyasını inceleyebilirsiniz.
