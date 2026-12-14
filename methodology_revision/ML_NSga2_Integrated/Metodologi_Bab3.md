# 3. METODOLOGI PENELITIAN

## 3.1 Arsitektur Penelitian dan Data

Penelitian ini menggunakan simulasi komputasional deterministik untuk menghubungkan model resonant inductive wireless power transfer (RIWPT), model komputasi edge, dan cakupan spasial kandidat simpul pengisian EV di Singapura. Alurnya ialah prapemrosesan data, pembangkitan data berlabel dari simulator RIWPT, pelatihan surrogate machine learning (ML), evaluasi populasi melalui surrogate di dalam loop NSGA-II, lalu verifikasi ulang kandidat akhir menggunakan simulator analitis. Model komputasi edge serta kendala spasial dievaluasi pada setiap kandidat. Label ML merupakan keluaran simulator, bukan pengukuran perangkat keras atau lapangan.

Data populasi kendaraan listrik tahun 2024 (26.339 kendaraan) bersumber dari agregasi dataset LTA, sedangkan populasi penduduk subzona (332 titik; total 4.044.340 jiwa) diturunkan dari Census of Population 2020. Kandidat simpul bukan stasiun pengisian yang telah beroperasi: 50 lokasi dibentuk dari sampling jalan setiap sekitar 2 km dan pengelompokan K-Means. Jaringan jalan bersumber dari National Map Line; batas subzona mengacu pada geometri URA. Permintaan aktual per lokasi maupun catatan sesi pengisian tidak tersedia. Oleh sebab itu, populasi digunakan hanya sebagai proksi spasial:

$$
w_i=\frac{N_i}{\sum_{r=1}^{n}N_r},\qquad \hat e_i=26\,339w_i,\qquad q_i^{\mathrm{peak}}=0.02\hat e_i,\qquad Q_{\mathrm{peak}}=\sum_iq_i^{\mathrm{peak}}=526.78.
$$

Di sini, \(N_i\) adalah populasi subzona ke-i, \(w_i\) bobot populasi, \(\hat e_i\) estimasi alokasi stok EV, dan faktor 0,02 merupakan asumsi skenario fraksi kendaraan yang memerlukan pengisian serentak, bukan hasil pengukuran. Model menggunakan radius cakupan 5 km dan kapasitas agregat 30 kendaraan per simpul aktif. Kolom sesi harian yang diturunkan dari asumsi interval pengisian tidak digunakan sebagai kendala atau objektif; optimasi memakai proksi kendaraan puncak serentak. Jarak pada berkas yang tersedia merupakan aproksimasi berbasis geometri jalan dengan faktor detur 1,15, bukan shortest path pada graf jalan bertopologi tervalidasi.

Matriks jarak yang tersedia berukuran 332 × 50 dan memuat 1.235 nilai kosong; 10 dari 286 subzona berpopulasi positif tidak memiliki kandidat dengan jarak valid paling banyak 5 km pada matriks ini, dan empat di antaranya sama sekali tidak memiliki jarak valid. Nilai kosong tidak dapat dianggap sebagai bukti bahwa suatu lokasi berada di luar cakupan. Oleh karena itu, kelayakan geografis belum dapat dinyatakan tuntas sampai matriks jarak diperbaiki atau cakupan semua subzona dibuktikan dengan data jarak yang valid.

## 3.2 Pemodelan Elektromagnetik RIWPT

Topologi yang dimodelkan adalah kompensasi seri-seri (SS). Frekuensi operasi \(f\) dikonversi ke Hz sebelum perhitungan, dengan \(\omega=2\pi f\). Kapasitor tidak menjadi gen keputusan independen, tetapi ditetapkan untuk resonansi ideal:

$$
C_1=\frac{1}{\omega^2L_1},\qquad C_2=\frac{1}{\omega^2L_2}.
$$

Mutual inductance dihitung menggunakan solusi eliptik untuk dua loop koaksial pada jarak efektif, disertai koreksi empiris untuk offset lateral dan kemiringan. Dengan jari-jari kumparan \(a=0.25\) m dan \(b=0.20\) m, jumlah lilitan \(N_1=N_2=10\), jarak vertikal \(d\), offset \(\Delta x,\Delta y\), serta sudut kemiringan \(\theta\), digunakan:

$$
z=\sqrt{d^2+\Delta x^2+\Delta y^2},\quad \rho=\sqrt{\Delta x^2+\Delta y^2},\quad \kappa=\frac{2\sqrt{ab}}{\sqrt{(a+b)^2+z^2}}.
$$

$$
M_0=\frac{\mu_0N_1N_2\sqrt{ab}}{\kappa}\left[(2-\kappa^2)K(\kappa^2)-2E(\kappa^2)\right],\quad M=\frac{M_0\cos^2\theta}{1+[\rho/(0.35(a+b))]^2},\quad k_c=\frac{M}{\sqrt{L_1L_2}}.
$$

\(K\) dan \(E\) adalah integral eliptik lengkap jenis pertama dan kedua; \(k_c\) adalah koefisien kopling. Faktor koreksi offset dan tilt merupakan pendekatan cepat implementasi, bukan penyelesaian numerik penuh integral Neumann untuk geometri miring.

Impedansi primer dan sekunder serta persamaan fasornya dinyatakan sebagai:

$$
Z_1=R_1+j\left(\omega L_1-\frac{1}{\omega C_1}\right),\quad Z_2=R_2+R_L+j\left(\omega L_2-\frac{1}{\omega C_2}\right),\quad \begin{bmatrix}Z_1&j\omega M\\j\omega M&Z_2\end{bmatrix}\begin{bmatrix}I_1\\I_2\end{bmatrix}=\begin{bmatrix}V_{\mathrm{in}}\\0\end{bmatrix}.
$$

Arus diperoleh dari penyelesaian sistem tersebut. Daya aktif masukan dan daya beban sekunder dihitung dengan:

$$
P_{\mathrm{in}}=\operatorname{Re}(V_{\mathrm{in}}I_1^*),\qquad P_L=|I_2|^2R_L,\qquad \eta_{\mathrm{WPT}}=\operatorname{clip}\left(\frac{P_L}{P_{\mathrm{in}}}\eta_{\mathrm{inv}}\eta_{\mathrm{rect}},0,1\right).
$$

Efisiensi aligned dihitung kembali dengan \(\Delta x=\Delta y=\theta=0\). Parameter model meliputi \(f=81.39\text{–}90\) kHz, \(L_1=35\text{–}45\) µH, \(L_2=65\text{–}75\) µH, \(d=100\text{–}250\) mm, offset pada tiap sumbu ±100 mm, dan \(\theta=\pm10^\circ\). Digunakan \(R_1=R_2=0.15\) Ω, \(R_L=12\) Ω, \(V_{\mathrm{in}}=240\) V RMS, serta efisiensi inverter dan rectifier masing-masing 0,97. Kendala kode ialah \(\eta_{\mathrm{aligned}}\geq0.85\) dan \(P_L\geq7.700\) W. Karena \(P_L\) adalah daya pada beban AC sekunder sebelum rugi rectifier, kendala ini belum membuktikan daya DC 7,7 kW sampai ke baterai EV.

## 3.3 Machine Learning dan Surrogate Model

Karena label lapangan tidak tersedia, target ML dibangkitkan dengan menjalankan simulator RIWPT analitis pada ruang keputusan yang sama dengan NSGA-II. Fitur adalah $\mathbf{z}=[f,L_1,L_2,d,\Delta x,\Delta y,\theta]$, sedangkan kapasitor dihitung dari kondisi resonansi dan tidak dipelajari sebagai fitur bebas. Targetnya adalah koefisien kopling $k_c$, efisiensi WPT $\eta_{\mathrm{WPT}}$, efisiensi aligned $\eta_{\mathrm{aligned}}$, dan daya beban $P_L$. Dataset dibangkitkan secara deterministik dengan seed 42, terdiri atas 20.000 sampel acak dalam batas keputusan dan dua himpunan stress-test batas masing-masing 1.500 sampel. Himpunan acak dibagi menjadi data latih, validasi, dan uji dengan rasio 70:15:15; stress-test batas digunakan terpisah agar kinerja di dekat batas variabel dapat diperiksa.

Regresi linear digunakan sebagai baseline dan dibandingkan dengan ExtraTreesRegressor. Model dipilih berdasarkan rata-rata NRMSE per-target pada himpunan validasi acak, dengan RMSE setiap target dibagi rentang target validasi agar satuan watt tidak mendominasi target tak berdimensi; konfigurasi ExtraTrees yang terpilih memakai 200 pohon, max_depth = 14, min_samples_leaf = 6, dan random_state = 42. Model ini dilatih pada 14.000 sampel dan dievaluasi tanpa pelatihan ulang pada 3.000 sampel uji acak. Pada data uji acak, MAE/RMSE/$R^2$ ExtraTrees untuk $k_c$ adalah 0,00846/0,01104/0,9758; untuk efisiensi WPT, 0,00321/0,00508/0,9825; untuk efisiensi aligned, 0,00104/0,00142/0,9925; dan untuk daya beban, 1.075,02 W/1.579,86 W/0,9849.

Pada stress-test batas, RMSE untuk $k_c$ adalah 0,01355, untuk efisiensi WPT 0,01538, untuk efisiensi aligned 0,00251, dan untuk daya beban 4.154,09 W. Kinerja pada batas dilaporkan terpisah dari uji acak.

Surrogate digunakan langsung dalam evaluasi objektif dan kendala WPT pada setiap generasi NSGA-II. Untuk mengurangi risiko prediksi terlalu optimistis, batas bawah konservatif dibentuk dengan mengurangkan kuantil ke-95 galat absolut dari prediksi efisiensi dan daya. Margin hasil kalibrasi ialah 0,02067 untuk $\eta_{\mathrm{WPT}}$, 0,00373 untuk $\eta_{\mathrm{aligned}}$, dan 6.112,50 W untuk $P_L$. Margin tersebut merupakan heuristik konservatif berdasarkan galat validasi acak dan stress-test kalibrasi, bukan jaminan probabilistik formal. Objektif WPT selama pencarian menggunakan $1-\eta_{\mathrm{WPT,LCB}}$; kendala efisiensi aligned dan daya juga memakai batas bawah terkait. Setelah evolusi, seluruh kandidat akhir dihitung ulang oleh simulator analitis, dan himpunan Pareto akhir hanya diambil dari kandidat yang tetap feasible menurut evaluasi eksak. Dengan demikian, ML benar-benar berada di dalam loop optimasi, sementara simulator asli tetap menjadi acuan verifikasi. Namun, pada benchmark lokal 10.000 evaluasi kandidat, model analitis tervectorisasi memerlukan sekitar 0,093 s, sedangkan jalur surrogate memerlukan 0,151 s. Integrasi ini belum menunjukkan percepatan komputasi; manfaat kecepatan harus diuji dengan simulator berfidelitas lebih tinggi atau implementasi yang lebih mahal.

## 3.4 Model Komputasi dan Optimasi Multiobjektif

Vektor keputusan menggabungkan delapan variabel kontinu elektromagnetik/prosesor, dua variabel diskret, dan 50 variabel biner aktivasi simpul:

$$
\mathbf{x}=[f,L_1,L_2,d,\Delta x,\Delta y,\theta,V_{DD},s,c,y_1,\ldots,y_{50}].
$$

Indeks frekuensi CPU \(s\in\{0,1,2,3\}\) mewakili 40, 80, 160, atau 240 MHz; jumlah core \(c\in\{1,2\}\); dan \(y_j=1\) jika kandidat j aktif. Rentang \(V_{DD}\) adalah 3,0–3,6 V. Beban kerja acuan terdiri dari 1,32 × 10⁶ instruksi per siklus kontrol dan \(CPI=1.5\). Jumlah instruksi diskalakan dengan faktor heuristik yang bergantung pada frekuensi/kopling WPT, misalignment, tilt, dan beban rata-rata \(\bar q=Q_{\mathrm{peak}}/n_a\), dengan \(n_a=\sum_jy_j\):

$$
W(\mathbf{x})=\left[1+0.30\frac{|f-85|}{5}+0.55\,\operatorname{clip}\left(\frac{k_c}{0.30},0,2\right)+0.20\frac{\sqrt{\Delta x^2+\Delta y^2}}{100\,\mathrm{mm}}+0.10\frac{|\theta|}{10^\circ}\right]\left[1+0.75\frac{\bar q}{30}\right].
$$

Dengan \(N_I=1.32\times10^6W\), jumlah siklus \(N_C=CPI\,N_I\). Faktor paralelisasi ialah \(p(1)=1\) dan \(p(2)=1.6\), sehingga latensi per siklus kontrol, daya CPU, dan energi kontrol dimodelkan sebagai:

$$
t_{\mathrm{ctrl}}=\frac{N_C}{f_{\mathrm{CPU}}p(c)},\quad P_{\mathrm{CPU}}=[A V_{DD}^2 f_{\mathrm{CPU}}+B V_{DD}][1+0.90(c-1)],\quad E_{\mathrm{ctrl}}=P_{\mathrm{CPU}}t_{\mathrm{ctrl}}(1+0.05),
$$

dengan \(f_{\mathrm{CPU}}\) dalam Hz, \(A=5.3030\times10^{-11}\) W/(V²·Hz), dan \(B=0.0092\) W/V mengikuti koefisien implementasi. Pada faktor beban kerja \(W\), \(f\) dinyatakan dalam kHz. Energi CPU harian seluruh simpul aktif dihitung sebagai \(E_{\mathrm{CPU,day}}=n_aE_{\mathrm{ctrl}}(86400/T_{\mathrm{ctrl,period}})/3600\) Wh/hari, dengan periode kontrol 1 s. Pengali daya dua-core sebesar 1,90, CPI, faktor paralelisasi, dan beban kerja adalah asumsi model, bukan pengukuran firmware saat berjalan; angka energi absolut perlu kalibrasi perangkat keras.

Keputusan geografis hanya dinilai melalui cakupan radius. Untuk jarak aproksimasi \(D_{ij}\), definisikan \(A_{ij}=1\) jika \(D_{ij}\leq5\) km dan nol selainnya. Semua subzona dengan populasi positif harus tercakup oleh sedikitnya satu simpul aktif; kendala kapasitas yang digunakan adalah agregat, \(Q_{\mathrm{peak}}\leq30n_a\). Kode tidak mengoptimalkan variabel assignment permintaan-ke-simpul atau kapasitas setiap simpul setelah assignment; beban dibagi rata untuk membentuk \(\bar q\). Dengan demikian, model ini merupakan seleksi lokasi berbasis cakupan dan kapasitas agregat, bukan facility-location assignment penuh.

NSGA-II meminimalkan empat objektif:

$$
\min\mathbf{F}_{\mathrm{ML}}(\mathbf{x})=[1-\hat{\eta}_{\mathrm{WPT,LCB}},\ E_{\mathrm{CPU,day}},\ t_{\mathrm{ctrl}},\ n_a].
$$

Di dalam loop, $\hat{\eta}_{\mathrm{WPT,LCB}}$ adalah prediksi efisiensi yang dikurangi margin galat. Setelah optimasi, kandidat dihitung ulang dan dibandingkan menggunakan $\mathbf{F}_{\mathrm{exact}}=[1-\eta_{\mathrm{WPT}},E_{\mathrm{CPU,day}},t_{\mathrm{ctrl}},n_a]$ dari simulator analitis.

Pelanggaran kendala dijumlahkan setelah dinormalisasi terhadap batas masing-masing. Dalam pencarian ML, $\eta_{\mathrm{aligned}}$ dan $P_L$ pada dua suku terkait diganti dengan batas bawah prediksi; pada verifikasi akhir, keduanya diganti dengan keluaran simulator eksak:

$$
CV=v_{\mathrm{cov}}+v_{\mathrm{cap}}+v_{\mathrm{lat}}+v_{\eta}+v_P+v_V.
$$

$$
v_{\mathrm{cov}}=\frac{n_{\mathrm{miss}}}{\max(n_{\mathrm{pos}},1)},\qquad v_{\mathrm{cap}}=\frac{\max(0,Q_{\mathrm{peak}}-30n_a)}{\max(Q_{\mathrm{peak}},1)}.
$$

$$
v_{\mathrm{lat}}=\frac{\max(0,1000t_{\mathrm{ctrl}}-100)}{100},\qquad v_{\eta}=\frac{\max(0,0.85-\eta_{\mathrm{aligned}})}{0.85}.
$$

$$
v_P=\frac{\max(0,7700-P_L)}{7700},\qquad v_V=\frac{\max(0,V_{\min}(s)-V_{DD})}{3.6-3.0}.
$$

Di sini, \(n_{\mathrm{miss}}\) adalah jumlah subzona berpopulasi positif yang tidak tercakup dan \(n_{\mathrm{pos}}\) jumlah seluruh subzona berpopulasi positif. Solusi dengan \(CV\leq10^{-12}\) dianggap feasible dan diprioritaskan terhadap solusi infeasible (*constraint-domination*); solusi feasible diurutkan dengan non-dominated sorting dan crowding distance. Dua solusi dibandingkan melalui dominasi Pareto, yaitu tidak lebih buruk pada semua objektif dan lebih baik pada sedikitnya satu objektif.

Rancangan eksperimen utama menggunakan populasi 200 individu, maksimum 300 generasi, probabilitas crossover 0,90, indeks distribusi SBX 15, indeks mutasi polinomial 20, dan 20 seed independen (0–19). Operator kontinu digunakan untuk variabel kontinu; crossover/mutasi diskret untuk indeks CPU dan jumlah core; serta operator biner untuk 50 status simpul. Setelah integrasi ML, konfigurasi penuh ini harus dijalankan ulang; uji integrasi awal yang telah dieksekusi menggunakan 40 individu, 10 generasi, dan seed 1 untuk memastikan alur surrogate-ke-NSGA-II serta verifikasi eksak bekerja. Uji awal tersebut belum menghasilkan kandidat feasible, sehingga tidak diperlakukan sebagai hasil eksperimen utama.

## 3.5 Validasi dan Evaluasi

Baseline memakai \(f=85\) kHz, \(L_1=40\) µH, \(L_2=70\) µH, celah 150 mm, misalignment nol, \(V_{DD}=3.3\) V, CPU 160 MHz, dua core, dan seluruh 50 kandidat aktif. Baseline dan solusi Pareto harus dihitung menggunakan fungsi simulator, asumsi, input spasial, serta toleransi kendala yang sama. Evaluasi mencakup pemeriksaan batas fisik \(0\leq\eta\leq1\), konsistensi daya rangkaian, latensi/energi berdasarkan workload, cakupan 5 km, dan kapasitas agregat. Seluruh kandidat akhir dan kandidat dekat batas kelayakan dihitung ulang oleh simulator eksak sebelum status Pareto/feasible ditetapkan.

Kode analisis menghitung ulang himpunan non-dominated gabungan lintas seed dan memperkirakan hypervolume (HV) menggunakan 40.000 sampel Monte Carlo, normalisasi objektif bersama, titik referensi 1,05, dan seed evaluasi 123. Solusi kompromi dipilih sebagai solusi dengan jarak Euclidean terkecil terhadap titik ideal setelah normalisasi objektif:

$$
\tilde f_{im}=\frac{f_{im}-f_m^{\min}}{f_m^{\max}-f_m^{\min}},\qquad D_i=\sqrt{\sum_{m=1}^{4}\tilde f_{im}^{2}},\qquad i^*=\arg\min_iD_i.
$$

Nilai HV dan solusi kompromi yang tersimpan bersifat sementara sampai hasil dihasilkan ulang dengan matriks jarak final yang konsisten. Perbandingan antar-runs perlu memakai rentang normalisasi dan titik referensi yang sama. Analisis sensitivitas dan robustness Monte Carlo belum dapat dinyatakan telah dilaksanakan: skrip sensitivitas yang disertakan masih berupa templat. Verifikasi integrasi ML pada uji awal melaporkan galat absolut rata-rata antara prediksi dan simulator pada populasi akhir sebesar 0,00270 untuk efisiensi WPT, 0,00061 untuk efisiensi aligned, dan 955,26 W untuk daya beban; angka ini hanya berasal dari 40 kandidat uji integrasi dan bukan pengganti evaluasi test-set. Uji awal belum menemukan solusi feasible karena kendala spasial pada matriks yang tersedia belum dapat dipastikan terpenuhi. Hasil eksperimen utama 200 × 300 pada 20 seed perlu dijalankan setelah matriks jarak diperbaiki. Tidak dilakukan klaim tentang validasi elektromagnetik eksperimen fisik, pengukuran prosesor, permintaan aktual, shortest-path jalan tervalidasi, aliran daya jaringan, atau optimasi assignment fasilitas penuh.
