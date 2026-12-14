# Laporan Hasil NSGA-II Berpasangan: 20 Random Seed

## 1. Konfigurasi eksperimen

- **Jumlah seed:** 20 pasang, seed 0–19; setiap seed dijalankan pada kedua metode.
- **Metode:** NSGA-II berbantuan surrogate ExtraTrees (ML-assisted) dibandingkan dengan NSGA-II *exact-only* yang menggunakan simulator analitis selama pencarian.
- **Anggaran per seed:** populasi 60 individu, 25 generasi; operator crossover/mutasi serta kendala sama pada kedua metode.
- **Skenario spasial:** radius pelayanan 8 km, 332 subzona permintaan, 286 subzona berpopulasi positif, dan 50 kandidat. Radius 8 km merupakan skenario pilot/sensitivitas, bukan baseline 5 km.
- **Verifikasi:** populasi akhir dievaluasi ulang menggunakan simulator analitis; nilai objektif yang digunakan untuk perhitungan HV adalah nilai exact pada solusi non-dominated yang tersimpan.
- **Estimasi hypervolume:** 200.000 titik Monte Carlo bersama, seed 123, skala normalisasi `(1, 10 Wh/hari, 0,1 s, 50 node)` dan titik referensi ternormalisasi 1,05.
- Waktu komputasi tidak diukur secara sistematis; karenanya hasil ini tidak menunjukkan percepatan runtime.

## 2. Hasil hypervolume

| Metrik | ML-assisted | Exact-only |
|---|---:|---:|
| Rata-rata HV | 0.468462 | 0.454575 |
| Simpangan baku antar-seed | 0.024076 | 0.030118 |

Selisih rata-rata berpasangan **ML − exact = 0.013887**, dengan IK 95% **[-0.000737, 0.028512]**. Uji *paired t-test* menghasilkan *t*(19) = **1.9875**, *p* = **0.0615**. Uji normalitas Shapiro–Wilk untuk selisih HV menghasilkan *p* = 0.1724; uji Wilcoxon signed-rank sebagai pemeriksaan tambahan menghasilkan *p* = **0.1327**. Kedua uji tidak mencapai signifikansi 0,05 dan interval kepercayaan mencakup nol; oleh sebab itu, **20 seed ini belum membuktikan keunggulan HV ML-assisted secara statistik**.

## 3. Objektif rata-rata pada seluruh solusi tersimpan

Rata-rata di bawah dihitung dengan menggabungkan semua solusi non-dominated yang tersimpan dari 20 seed untuk tiap metode. Simpangan baku antarbaris bukan simpangan baku antar-seed; nilai per-seed tersedia dalam `per_seed_metrics.csv`.

| Objektif (nilai lebih rendah lebih baik) | ML-assisted | Exact-only |
|---|---:|---:|
| `1 − η_WPT` | 0.130221 | 0.126303 |
| Energi CPU (Wh/hari) | 3.219095 | 3.418060 |
| Latensi kontrol (s) | 0.022934 | 0.027134 |
| Node aktif | 28.959343 | 29.760833 |

Dengan demikian, *exact-only* menghasilkan `1 − η_WPT` yang lebih rendah (efisiensi WPT rata-rata lebih tinggi), sedangkan ML-assisted menghasilkan rata-rata energi CPU, latensi, dan jumlah node yang lebih rendah. Hasil ini memperlihatkan trade-off; tidak ada metode yang dominan pada semua objektif.

## 4. Kelayakan dan galat surrogate

- Seluruh seed pada kedua metode mempunyai 60/60 individu populasi akhir yang lulus evaluasi kendala exact di bawah skenario radius 8 km.
- Jumlah solusi non-dominated tersimpan per seed: ML-assisted **52–60** (rata-rata 57.80); exact-only **60** pada setiap seed.
- Di seluruh baris solusi Pareto ML-assisted tersimpan, rata-rata galat absolut adalah **0.002449** untuk η_WPT, **0.000742** untuk η_aligned, dan **856.41 W** untuk daya beban. Ini mengukur kesesuaian surrogate terhadap simulator analitis, bukan terhadap perangkat fisik.

## 5. Batas interpretasi

Ini adalah **eksperimen 20-seed pada populasi 60 dan 25 generasi**, bukan eksperimen rencana penuh 200 individu × 300 generasi. Radius 8 km diperlukan untuk skenario perbandingan karena empat subzona berpopulasi positif tidak mempunyai kandidat dalam radius 5 km pada matriks jarak saat ini. Nilai HV bergantung pada normalisasi, titik referensi, dan estimasi Monte Carlo yang dilaporkan. Model permintaan tetap menggunakan proksi populasi, jarak merupakan pendekatan, dan keluaran WPT berasal dari simulator analitis. Klaim percepatan komputasi atau kesiapan penerapan lapangan tidak didukung oleh eksperimen ini.

## 6. Berkas yang disertakan

- `per_seed_metrics.csv`: metrik kedua metode untuk setiap seed.
- `paired_hypervolume_by_seed.csv`: HV ML-assisted dan exact-only serta selisih per pasangan seed.
- `summary_statistics.csv`: statistik deskriptif dan uji selisih berpasangan.
- `pooled_objective_and_error_summary.csv`: rata-rata objektif gabungan dan galat surrogate.
- `hypervolume_20_seeds.png`, `objectives_20_seeds.png`: grafik ringkasan.
- `results_20seed_ml/`, `results_20seed_exact/`: Pareto front, riwayat generasi, dan ringkasan tiap seed.
- `reproducible_project/`: kode, model surrogate, serta input yang diperlukan untuk menjalankan eksperimen yang sama.
