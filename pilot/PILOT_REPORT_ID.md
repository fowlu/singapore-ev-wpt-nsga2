# Laporan Simulasi Pilot — Penempatan WPT EV Singapura

## Status dan konfigurasi
- Dataset permintaan: 332 subzona; 286 memiliki populasi positif.
- Kandidat: 50 lokasi.
- Matriks jarak yang diperbaiki: 332 × 50, 0 nilai kosong.
- Model asal dengan radius 5 km: 4 subzona positif tidak tercakup; karena kendala cakupan keras, tidak ada solusi layak yang mungkin pada matriks dan kandidat ini.
- Uji sensitivitas komputasional: radius layanan dinaikkan menjadi 8 km. Ini adalah skenario sensitivitas, bukan perubahan yang boleh disembunyikan sebagai konfigurasi asli.
- Perbandingan algoritme: 3 seed berpasangan (0–2), populasi 60, 25 generasi per seed. Setiap hasil akhir dievaluasi ulang memakai simulator analitis WPT.
- Model ML: ExtraTrees yang tersimpan dalam paket; target model adalah keluaran simulator analitis, bukan data pengukuran lapangan.

## Hasil pilot
Di bawah skenario radius 8 km, semua solusi akhir pada ketiga seed untuk kedua metode memenuhi kendala kode setelah evaluasi ulang analitis. Jumlah solusi nondominated yang disimpan per seed:
- ML-assisted: 60, 59, 60.
- Exact-only: 60, 60, 60.

Rata-rata per solusi tersimpan, dihitung dari seluruh 3 seed:
- ML-assisted: objective 1−η_WPT = 0.137552; energi CPU = 3.193504 Wh/hari; latensi = 0.021100 s; simpul aktif = 29.559.
- Exact-only: objective 1−η_WPT = 0.134295; energi CPU = 3.631409 Wh/hari; latensi = 0.031173 s; simpul aktif = 30.956.

Rata-rata galat absolut pada kandidat final ML-assisted terhadap simulator analitis: η_WPT = 0.002869; η_aligned = 0.000396; daya beban = 1014.89 W.

Estimasi hypervolume Monte Carlo dengan titik referensi ternormalisasi 1.05 dan skala objektif (1, 10 Wh/hari, 0.1 s, 50 node), 200.000 titik acak dan seed 123:
- ML-assisted: 0.448427 (SD antar-seed 0.014999).
- Exact-only: 0.428756 (SD antar-seed 0.048263).
- Selisih berpasangan ML−exact: 0.019671; 95% CI [−0.114804, 0.154145]; paired t = 0.6294; p = 0.5934 (n=3).

## Interpretasi
Ini hanya eksperimen pilot; n=3 tidak cukup untuk menyimpulkan keunggulan statistik. Hypervolume bergantung pada normalisasi dan titik referensi yang ditetapkan. Hasil tidak membuktikan percepatan oleh ML; eksperimen ini tidak mengukur runtime secara sistematis. Nilai daya dan efisiensi adalah keluaran model, bukan validasi perangkat fisik. Model CPU, proksi permintaan berbasis populasi, kapasitas 30 kendaraan/node, dan radius 8 km merupakan asumsi/skenario.

## File
- `pilot_seed_metrics.csv`: metrik per seed dan metode.
- `pilot_paired_statistics.csv`: uji berpasangan hypervolume.
- `pilot_objective_comparison.png`: grafik perbandingan objektif.
- `pilot_hypervolume.png`: grafik hypervolume per seed.
- `results_pilot_ml/` dan `results_pilot_exact/`: hasil mentah dari pilot.
- `results_ml_100x100/`: tiga seed awal dari percobaan lebih besar yang berhenti karena batas waktu; tidak digunakan sebagai perbandingan utama.
