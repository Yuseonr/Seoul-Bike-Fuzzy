# Seoul Bike Fuzzy

Dashboard lokal tugas besar Komputasi Lunak untuk mengestimasi penyewaan sepeda per jam di Seoul. Simulator menampilkan transformasi masukan, membership FCM, Gaussian, bobot Sugeno, consequent linear, dan kontribusi setiap aturan. Halaman Clustering, Parameter, dan Evaluasi menampilkan diagnostik dari model final yang sama.

## Menjalankan dengan uv

Dari root proyek dengan [uv](https://docs.astral.sh/uv/getting-started/installation/) terpasang:

```bash
uv python install 3.13
uv sync --locked
uv run flask --app app run --host 127.0.0.1 --port 5000
```

Buka [dashboard lokal](http://127.0.0.1:5000). Artefak model dan dataset sudah tersedia di repositori. Setelah sinkronisasi pertama, analisis historis dan simulasi dapat berjalan offline. Pengambilan cuaca terkini memerlukan internet. Plotly.js disajikan dari paket Python yang terkunci dan KaTeX 0.16.36 beserta font disimpan di `app/static/vendor/katex/`.

Preset awal memuat kondisi Seoul pada 15 Oktober 2018 pukul 17.00. Estimasi mencapai 1.892,41 penyewaan/jam dengan aktual 1.773 dan aturan dominan R3. Preset layanan tutup menghasilkan keputusan nol. Perubahan input manual melepaskan hubungan dengan observasi historis. Suhu manual menerima −100 hingga 100 °C, kelembapan 0 hingga 100%, dan hujan 0 hingga 500 mm. Input di luar rentang historis memunculkan peringatan ekstrapolasi.

## Alur dashboard

- **Prediksi jam sekarang.** Di halaman Simulator, pilih status layanan, lalu tekan **Ambil cuaca Seoul**. Dashboard mengambil suhu, kelembapan, dan akumulasi hujan cair dari [Open-Meteo](https://open-meteo.com/en/docs) untuk pusat Seoul dan langsung menghitung estimasi. Waktu mengikuti KST (UTC+9). Saat offline, tekan **Pakai jam sekarang**, isi cuaca, lalu hitung estimasi. Status layanan berasal dari pilihan pengguna. Prediksi saat ini memakai model historis 2017–2018.
- **Data historis.** Buka `/data` untuk menelusuri 8.760 observasi pada 365 hari. Filter tanggal, bagian data, layanan, dan hujan berlaku untuk ringkasan, grafik, tabel, dan unduhan CSV. Tombol **Prediksi** pada tabel membawa satu observasi beserta nilai aktualnya ke Simulator. Observasi latih dan validasi ikut digunakan untuk melatih model final. Metrik Evaluasi memakai 1.272 observasi uji.
- **Simulasi A/B.** Buka `/simulations` atau tekan **Bandingkan skenario ini** dari hasil inferensi. Bandingkan estimasi pada jam pilihan, profil 24 jam, dan aturan dominan. Profil menahan cuaca serta status masing-masing skenario tetap selama 24 jam. Tautan **Lihat perhitungan** membuka jejak inferensi skenario.

Jika port 5000 sudah terpakai, ganti `--port 5000` menjadi `--port 5057` dan buka `http://127.0.0.1:5057`.

## Verifikasi model

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Flask memuat artefak model yang tersedia di `artifacts/` saat startup. Pengujian menggunakan baseline 1.272 prediksi data uji, dan `artifacts/model.json` mencatat versi paket serta checksum sumber.

Untuk membuat ulang artefak, sediakan sendiri salinan notebook final yang tepercaya di luar repositori dan jalankan:

```bash
uv run python scripts/export_model.py --notebook /path/to/notebook-final.ipynb
```

Eksportir menjalankan sel komputasi notebook bersama CSV lokal dan memeriksa metrik, urutan centroid, diagnostik clustering, serta kasus acuan sebelum menulis hasil.

| Endpoint | Metode | Hasil |
| --- | --- | --- |
| `/api/history` | GET | Ringkasan, pola jam/bulan, halaman observasi dan unduhan CSV melalui `format=csv` |
| `/api/weather` | GET | Estimasi cuaca per jam untuk pusat Seoul dari Open-Meteo |
| `/api/compare` | POST | Hasil dan profil 24 jam untuk dua objek masukan dalam `cases` |
| `/api/model` | GET | Parameter, konfigurasi, profil aturan dan batas masukan |
| `/api/observations?date=2018-10-15` | GET | Observasi harian data uji dengan offset Seoul `+09:00`. Tambahkan `scope=all` untuk seluruh periode |
| `/api/infer` | POST | Estimasi, jejak perhitungan dan aktual saat observasi cocok |
| `/api/clusters` | GET | Sampel PCA, centroid, membership dan riwayat FCM |
| `/api/evaluation` | GET | Metrik, segmen dan prediksi data uji |
| `/api/scenario` | POST | Grid jam dan suhu 24 × 44 untuk kelembapan dan hujan tertentu |

```bash
curl http://127.0.0.1:5000/api/infer \
  -H 'Content-Type: application/json' \
  -d '{"hour":17,"temperature":19.3,"humidity":49,"rainfall":0,"operating":true,"observation_id":"2018-10-15T17:00:00+09:00"}'
```

## Bukti demonstrasi

Sepuluh [screenshot dashboard](docs/screenshots/) mencakup semua halaman, contoh cuaca terkini, hasil layanan tutup, dan tampilan seluler. Pengujian Chromium mencakup lebar 390, 768, 1024, dan 1440 piksel, termasuk data terfilter, unduhan CSV, simulasi A/B, cuaca terkini, dan alur manual saat cuaca gagal dimuat.

## Data dan lisensi

CSV disalin dari **Seoul Bike Sharing Demand** oleh V. E. Sathishkumar dan Y. Cho, UCI Machine Learning Repository, [DOI 10.24432/C5F62R](https://doi.org/10.24432/C5F62R). Data berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSV asli disimpan dengan encoding `cp1252`. Prediksi, agregat, dan diagnostik turunan berada di `artifacts/`.

Evaluasi mencakup satu kota dan satu tahun. Sebanyak 96 jam layanan tutup memiliki keluaran nol karena aturan operasional. Metrik subset jam buka tersedia terpisah. Lisensi kode ada di `LICENSE`, lisensi KaTeX di direktori vendornya, dan notifikasi lisensi MIT Plotly.js disertakan dalam bundle yang disajikan.
