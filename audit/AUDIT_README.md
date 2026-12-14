# Paket untuk audit metodologi penelitian

Paket ini berisi kode simulator WPT, model prosesor, model spasial, formulasi masalah, inti NSGA-II, konfigurasi, skrip analisis, data turunan utama, serta hasil optimasi dan validasi yang tersedia.

## Berkas kode utama
- code/wpt_model.py: model kopling, rangkaian SS, dan metrik WPT.
- code/processor_model.py: model daya, energi, dan latensi prosesor.
- code/spatial_model.py: cakupan dan kapasitas spasial.
- code/problem.py: definisi variabel keputusan, objektif, dan kendala.
- code/nsga2_core.py: implementasi NSGA-II.
- code/config.py: parameter, rentang variabel, dan konfigurasi eksperimen.
- code/prepare_inputs.py: pembentukan/pemrosesan input.
- code/run_nsga.py: pelaksanaan optimasi.
- code/baseline.py: evaluasi baseline.
- code/analyze.py dan code/sensitivity.py: analisis hasil.

## Catatan ML
Berkas results_ml_surrogate_validation.csv disertakan bila tersedia, tetapi arsip kode sumber asli tidak memuat skrip pelatihan surrogate ML secara eksplisit. Jangan mengasumsikan detail implementasi ML hanya dari CSV. Minta penulis menyediakan skrip ML yang menghasilkan berkas tersebut jika audit memerlukan reproduksi penuh.

## Batas interpretasi
Hasil NSGA-II yang disertakan adalah hasil komputasional model yang ada, bukan pengukuran lapangan. Audit harus membedakan implementasi aktual dari usulan metodologis, memeriksa konsistensi kode dengan persamaan, dan tidak mengarang eksperimen atau hasil.
