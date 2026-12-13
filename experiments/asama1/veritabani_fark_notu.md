# Veritabanı Kayıt Farkı Notu (v6.3-baseline `29` vs Depo `24` Video)

Bu not, Aşama 1 Madde 3 uyarınca `v6.3-baseline` etiketindeki `model_egitim_metrikleri.json` raporunda yer alan **`db_videos: 29`** değeri ile GitHub deposundaki `antrenman_analiz.db` dosyasında bulunan **`24` video** arasındaki farkı belgelemektedir.

## 1. Farkın Kaynağı

- `v6.3-baseline` (`0b05168`, `2026-12-03 12:08:34`) eğitimi sırasında yerel çalışma ortamındaki `antrenman_analiz.db` dosyasında **29 video** kaydı bulunuyordu.
- Bu ek **5 kayıt**, eğitim öncesinde masaüstü arayüzünün (`kas_analiz_arayuzu.py`) test edilmesi sırasında açılan harici deneme videolarının veritabanına otomatik yazılmasından kaynaklanmıştı.
- `egitim_ve_degerlendirme.py` içindeki sızıntı koruması (`USER_GYM_TRAIN_VIDEOS` + `USER_GYM_TEST_VIDEOS` beyaz listesi) gereği eğitim/test ayrımında yalnızca 24 kürasyonlu salon videosunun 22 sınıflı haritası esas alınsa da, Model B ve toplam sayaçlarda `db_videos: 29` görünmüştür.
- GitHub push öncesinde (commit `0b05168`) geçici test kayıtlarını depoya almamak için yerel veritabanı `git checkout -- antrenman_analiz.db` ile temiz **24 videoluk** durumuna geri döndürülmüştür; bu nedenle o anki geçici 29 videoluk ara anlık görüntü (*snapshot*) Git geçmişinde saklı değildir.

## 2. Çıkarılan 5 Geçici Video / Tekrarlanabilirlik Kararı

- Çıkarılan 5 kayıt, 24 salon videosu dışında kalan ve eğitim sonrası `git checkout` ile temizlenen geçici arayüz deneme kayıtlarıdır (`downloads/` içindeki 24 videoluk kürasyon setine ait değildir).
- Makale ve yayına hazırlık tutarlılığı ilkesi gereği tüm metriklerin depodaki mevcut **24 videoluk temiz `antrenman_analiz.db`** ve `dataset_cache_v6/user_gym_raw` ham pose öznitelikleri üzerinden **tek komutla birebir yeniden üretilebilmesi** için eğitim `experiments/asama1/run_clean24_raw/` altında yeniden çalıştırılmıştır.
- Not: Kullanıcının sonraki tarihlerde arayüzden açtığı ek videolar yerel makinede `_local_backups/antrenman_analiz_local36.db` (`.gitignore` kapsamında) içine yedeklenmiştir; depoda yalnızca temiz 24 videoluk `antrenman_analiz.db` tutulmaktadır.
