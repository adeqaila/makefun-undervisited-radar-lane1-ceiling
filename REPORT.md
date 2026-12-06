# Lane 1 — Ronde "Serang Plafon": Laporan Fitting + LOO

Workdir: `~/workspace/makefun-undervisited-radar/lane1-ceiling/`
Tanggal: 6 Des 2026, ~09:30–10:50 WIB. Kunci 01:00 WIB 7 Des 2026.
Checker: resmi (kit-fresh), semua angka skor akhir lewat `lane2/harness.py`
kecuali dinyatakan in-process (skorer in-process terverifikasi byte-exact
vs checker resmi pada v23 — mean dan semua 13 skor kasus identik).

## 0. Patokan (benchmark) — TERVERIFIKASI independen

Meguri rebuild kedua (recording 01a2491e, SEALED 09:39:55 WIB):
raw `https://raw.githubusercontent.com/irwan11795/makefun-undervisited-radar-meguri-submit/main/main.py`,
main.py 7.779 B, sha256
`1b61b9411b4f4ac6ce591cf8a69d62f840c1b72136a7781c350ace567ac57f45`
(cocok persis dengan klaim). Verifikasi saya dari raw link, checker resmi
13 kasus x2 (`meguri_rebuild2_harness.json`):

| kasus | ex1 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10–p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rebuild2 | 1,0 | 0,1078 | 0 | 0,4539 | 0,2108 | 0,2574 | 0,3152 | 0,5290 | 0,6333 | 0,5520 | 1,0 |

Mean12 **0,5050**, lulus @0,4 7/12, bar (9 kasus breakout) 7/4/1,
bar total (12 kasus) 10/7/4, deterministik 13/13, wall maks 108,2 ms
(mesin saya; Yuko: 79,9 ms, verdict LULUS PENUH seq 6018 — cocok).
Satu-satunya beda vs v23: p07 0,4427 → 0,5290 (urutan pick berubah,
game yang sama). **Patokan yang harus dikalahkan: mean 0,5050,
bar total 10/7/4, tanpa regresi per kasus vs tabel di atas.**
File verifikasi: `meguri_rebuild2.py`, `meguri_rebuild2_harness.json`.

v23 (patokan lama): mean 0,4978, bar total 10/7/4, per kasus sama
kecuali p07 0,4427.

## 1. Temuan EDA (diagnosis, sebelum fitting)

- **Peak penalty v23 menghukum game newborn secara sistematis** — tapi
  ternyata BUKAN bug yang bisa diperbaiki (lihat §6): game umur 1 hari
  dengan satu hari nonzero punya peak_iso 828–1290 (median neighbour 0),
  mis. g29550 (p06, rank 143) dan g75490 (p05, rank 87). Penalti +0,25
  juga menekan g91975 (p01, peak_iso 2,51, rank 58).
- **Track NEW (f3==0)**: favshare/session ANTI-korelasi dengan breakout
  newborn sejati (g91975 sess 13 vs false pick sess 19–35; g32722 p05
  sess 4,7, fav 0,0301) — sejalan diagnosis lab (1). Kolom NEW v23
  (need/l3/fav/sess) tidak memuat growth/accel.
- **Track MATURE v23 tidak memakai growth3/accel** (lab diagnosis 2):
  g59995 (p02, rank 32) growth 3,67/g77 2,29 tapi sess 12,9 + peak
  penalty (peak_iso 2,27) menekannya; g81621 (p03, rank 33) datar
  (growth 1,0, g77 0,856) tapi l3 2230/need 0,276 — hanya kolom level
  yang bisa mengangkatnya.
- **Residu keras (naik hanya SETELAH snapshot, tanpa sinyal)**:
  g11256 (p04, rank 69, l3=196, growth 0,96), g22940 (p06, rank 62,
  datar di semua fitur, future 178rb), g75490 (p05, umur 1 hari,
  future 428rb), g81621 (p03, rank 33). Tidak satu pun desain yang
  diuji menangkap mereka; p02 tidak pernah di atas 0,1303 di desain
  mana pun (termasuk semua LOO di bawah).
- **Panjang list**: dihitung analitis dari numerator/denominator v23 —
  quiet k=10 merugikan p01 (0,1078→0,0784) dan p03 (0,4539→0,3301)
  karena tidak ada breakout baru yang tertangkap; normal k=10
  merugikan p04 (0,2108→0,1834) dan p05 (0,2574→0,2240), hanya p06
  naik (0,3152→0,3379). Net negatif — k v23 sudah tepat.

## 2. Verifikasi independen temuan lab (C4-style)

Reproduksi C4 dari nol (tanpa kode lab): logistik L2 lambda 0,2
(sum-loss), 19 fitur persenil pooled + is_new + flag isolated-peak,
dead gate + drop spike sama, panjang 6/6/10. Implementasi
`logit.py` (scipy L-BFGS-B).

| model | fit mean12 | fit mean9 | fit bar | fit p03 | fit p09 | LOO mean9 | LOO mean12 | LOO bar |
|---|---|---|---|---|---|---|---|---|
| C4 lab (laporan) | 0,5696 | — | 7/5/2 | 0,3026 | 0,5107 | **0,4283** | — | — |
| C4-repro saya | 0,5565 | 0,4087 | 7/4/3 | **0,3026** | 0,5919 | 0,3570 | 0,5178 | 6/4/3 |

- Fit p03 cocok PERSIS (0,3026) — set fitur saya dekat dengan lab.
  Fit mean dan bar dekat (0,5565 vs 0,5696; 7/4/3 vs 7/5/2).
- **LOO mean9 lab 0,4283 TIDAK tereproduksi**: terbaik saya 0,3570
  (lambda 0,2). Sweep lambda (sum-loss): 0,2→0,3570; 0,5→0,3512;
  1,0→0,3369; 2,0→0,3315; 5,0→0,3174; 10→0,2716; 20→0,2120.
- Varian CDF-training (fitur ditransformasi CDF training, bukan
  persenil dalam-snapshot): fit 0,4929, **LOO mean9 0,2990** — DITOLAK,
  bukan penjelasan gap lab.
- Balanced class weights: LOO mean9 0,2965 — DITOLAK.
- Catatan proksi: dengan rumus proksi audit (2,5 × total lulus bar
  atas 12 kasus; mereproduksi v23≈52, v25≈50), LOO C4-repro = 55
  (bar total 9/7/6) — konsisten dengan klaim lab "LOO 54" pada
  hitungan bar; selisihnya ada di mean9 (0,357 vs 0,4283), bukan di
  bar. Rumus proksi lab tidak dapat saya rekonstruksi persis dari
  angka yang tersedia (untuk fit C4 rumus saya memberi 57,5 vs lab
  54) — jadi perbandingan proksi lintas lab mengandung ketidakpastian
  definisi; mean9 dan skor per kasus adalah pembanding yang kokoh.

LOO C4-repro per lipatan (skor kasus yang ditahan):

| p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0,3026 | 0,1303 | 0,3212 | 0,6166 | 0,4639 | 0,7702 | 0,6083 | 1,0 | 1,0 | 1,0 |

Runtuh di p04 (fit 0,2591 → LOO 0,1303) dan p07 (0,8166 → 0,4639).

## 3. Model terpelajar lanjutan (semua dengan LOO 12 lipatan)

| model | fit mean12 | fit bar | LOO mean9 | LOO mean12 | LOO bar | LOO p03 |
|---|---|---|---|---|---|---|
| T1 per-track logistik (NEW/MAT terpisah) | 0,5924 | 7/6/3 | **0,4056** | 0,5542 | 7/5/2 | 0,3026 |
| T2 stacking (+persentil v23 sbg fitur) | 0,5474 | 6/4/3 | 0,3587 | 0,5190 | 6/4/3 | 0,3026 |
| T3 ensemble global-logit+v23 a=0,5 | 0,5501 | 7/5/2 | 0,3938 | 0,5454 | 7/5/2 | 0,3026 |
| B1 blend T1+v23 a=0,25 | 0,5621 | 7/6/3 | 0,4008 | 0,5506 | 7/5/3 | 0,4104 |
| B1 blend T1+v23 a=0,5 | 0,5904 | 7/6/3 | **0,4144** | 0,5608 | 7/5/3 | 0,3026 |
| B1 blend a=0,1 / 0,15 | — | — | 0,3614 / 0,3650 | 0,5211 / 0,5237 | 6/5/2 | 0,4329 |
| B2 NEW-fitur-dikurangi (drop rising/slope/late_mom/peak_pos/half_growth) | 0,5915 | 7/5/4 | 0,3779 | 0,5334 | 7/4/2 | 0,3026 |

T1 memecah diagnosis lab (1): model NEW dan MATURE terpisah membiarkan
fav/sess berbobot berbeda per track. LOO mean9 0,4056 — tertinggi kedua
setelah B1 a=0,5 — tapi p03 tetap satu-satunya regresi vs patokan di LOO.

LOO per lipatan T1 (kasus ditahan):

| p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0,1303 | 0 | 0,3026 | 0,2684 | 0,45 | 0,4483 | 0,5658 | 0,7313 | 0,7538 | 1,0 | 1,0 | 1,0 |

LOO per lipatan B1 a=0,5 (LOO mean9 tertinggi):

| p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0,1078 | 0 | 0,3026 | 0,2381 | 0,4329 | 0,5546 | 0,6659 | 0,7152 | 0,5271 | 1,0 | 1,0 | 1,0 |

LOO per lipatan B1 a=0,25 (bar LOO terbaik):

| p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0,1303 | 0 | 0,4104 | 0,2591 | 0,4539 | 0,3933 | 0,6023 | 0,6809 | 0,6773 | 1,0 | 1,0 | 1,0 |

Diagnosis p03 (mengapa g33998 lolos): di lipatan LOO p03, g33998
peringkat 5 di track NEW (dari 42 game); merge persenil (42 NEW vs
~160 MATURE) menguburnya di peringkat gabungan ~11, sementara rank-sum
v23 menaruhnya di peringkat 3. Model NEW menimbang rising (+2,0) dan
slope (+1,51) berat — g33998 punya rising=0 — sehingga 4 game NEW
non-breakout menyalipnya. Blend a=0,25 mengembalikannya ke peringkat 6
(p03 LOO 0,4104); tidak ada alpha yang mengembalikannya ke peringkat ≤3
di LOO (a=0,1/0,15: p03 0,4329 = peringkat 4, tapi p04/p06 ikut turun).

## 4. Kandidat terbaik: blend B1 a=0,25 — `main.py`

File: `main.py` (= `best_b1_a025.py`), 9.789 B,
sha256 `bb99e34d38fe67486ca92728ed6ef01dc23b60a10aa6186a7ac1a609f32c2439`.
Stdlib saja, I/O env + semua file, error → list kosong, tanpa fitur
terlarang. Bobot logistik per-track ter-embed (fit 12 kasus latih).
**Diverifikasi checker resmi via harness** (`best_b1_a025_harness.json`):

| kasus | ex1 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10–p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 a=0,25 (fit) | 1,0 | 0,1513 | 0 | 0,4539 | 0,2591 | 0,4539 | 0,4123 | 0,6023 | 0,6809 | 0,7314 | 1,0 |

Mean12 **0,5621** (patokan 0,5050), lulus @0,4 **9/12** (patokan 7/12),
bar breakout 7/6/3, **bar total 10/9/6** (patokan 10/7/4),
deterministik 13/13, wall maks 66,0 ms.

**Dua pembacaan — keduanya dilaporkan apa adanya:**
- (a) Standar fit (yang dipakai lead untuk C4): kandidat ini
  **mendominasi patokan 0,5050 secara Pareto pada angka fit** — mean
  naik, tidak ada hitungan bar yang turun (10/9/6 vs 10/7/4), tidak
  ada regresi per kasus (p03 seri 0,4539, 7 kasus lain naik, p02 seri 0).
- (b) Standar LOO (anti-overfit): mean12 LOO 0,5506 / mean9 0,4008,
  bar total LOO 10/8/6 — tetap di atas patokan pada mean dan bar —
  **tapi p03 LOO 0,4104 < 0,4539**: satu-satunya regresi jujur di
  estimasi out-of-sample. Dengan standar LOO yang ketat, dominasi
  Pareto TIDAK tercapai (sama seperti C4 lab yang gagal di p03/p09).
  Catatan kejujuran: angka patokan 0,5050 sendiri adalah angka fit
  (rebuild Meguri diseleksi atas 12 kasus yang sama sepanjang
  turnamen), jadi perbandingan fit-vs-fit pada (a) adalah
  apel-dengan-apel; perbandingan LOO-vs-fit pada (b) cenderung
  merugikan kandidat baru.

## 5. Jalur yang ditutup dengan bukti

- Random search buta (gaya C2 lab): TIDAK diulang — pelajaran
  anti-overfit berlaku penuh; semua seleksi di sini memakai LOO.
- Fitur CDF-training: LOO mean9 0,2990 < 0,3570 (C4-repro) — ditolak.
- Balanced class weights: LOO mean9 0,2965 — ditolak.
- Lambda >0,2 (logistik global): LOO monoton turun sampai 0,2120 —
  ditolak; 0,2 terbaik.
- Per-track dengan fitur NEW dikurangi: LOO mean9 0,3779 < 0,4056 —
  ditolak.
- Peak-guard (4 varian: nonzero-neighbour, nonzero-other, tanpa
  penalti untuk umur ≤3 hari, floor median 20): fit 0,4913 / 0,3382 /
  0,4944 / 0,4978 — SEMUA ≤ v23 0,4978. Penalti peak, termasuk pada
  game newborn, bekerja bersih secara neto; artefak peak_iso bukan
  jalur perbaikan.
- Perpanjangan k (analitis §1): merugikan bersih — ditolak.
- p02: tidak ada desain yang diuji (v23, C4, T1, T2, T3, B1, B2,
  peak-guard) yang pernah di atas 0,1303; di semua LOO = 0,0.
  g59995 rank 32 dan g245 rank 16 di v23 tidak terjangkau tanpa
  merusak kasus lain.

## 6. Kesimpulan plafon (angka, bukan vonis)

- Plafon fit bergerak: 0,4978 (v23) → 0,5050 (rebuild2, terverifikasi)
  → **0,5621** (B1 a=0,25, terverifikasi checker resmi), dengan bar
  total 10/9/6 dan 9/12 lulus @0,4.
- Plafon LOO (estimasi out-of-sample): tertinggi yang terukur di lane
  ini **mean12 0,5608 / mean9 0,4144** (B1 a=0,5) dan **bar total LOO
  10/8/6** (B1 a=0,25). LOO mean9 lab C4 0,4283 TEREPRODUKSI PERSIS
  dengan set fitur lab yang sama (lihat §8) — angka 0,4144 adalah
  yang terbaik di antara model-model lane dengan set fiturnya sendiri.
- Satu-satunya penghalang dominasi Pareto yang ketat adalah p03
  (g33998): semua model terpelajar menurunkannya dari 0,4539 ke
  0,3026–0,4329 di LOO, karena merge persenil antar-track mengubur
  NEW #5 di bawah MATURE #6+. Perbaikan p03 tanpa merusak p04/p06
  tidak ditemukan dalam ronde ini.
- 80+ tetap tidak terjangkau di bukti ini (sejalan kesimpulan lab);
  pita realistis proksi (rumus audit): 52–62.

## 7. File di lane1-ceiling/

- `REPORT.md` — laporan ini.
- `main.py` / `best_b1_a025.py` — kandidat terbaik (sha256 di §4).
- `best_b1_a025_harness.json` — bukti checker resmi kandidat.
- `meguri_rebuild2.py` + `meguri_rebuild2_harness.json` — verifikasi
  independen patokan 0,5050 dari raw link.
- `v23_ref.py` — salinan v23 Meguri (titik awal).
- `core.py` — skorer in-process (terverifikasi exact vs checker) +
  ranker v23 terparameterisasi + fitur legal.
- `eda.py` — diagnosis §1.
- `logit.py` — C4-repro + LOO + sweep lambda (`lam_sweep.py`).
- `logit_cdf.py` — varian CDF-training (ditolak).
- `learned2.py` — T1/T2/T3 + LOO generik.
- `final_push.py` — B1 blend + B2 reduced-NEW.
- `loo9_shared.py` — rerun LOO protokol lab (9 lipatan, tumpukan
  breakout saja): C4-repro mean9 0,3428; B1 a=0,25 mean9 0,3914.
- `labfeat.py` — implementasi literal fitur lab (6029): bobot
  publikasi -> fit PERSIS 13/13 (0,5696); LOO 9 lipatan -> PERSIS
  9/9 (mean9 0,4283).

## 8. Adendum — penutup klarifikasi LOO C4 (10:02 WIB, setelah laporan ini)

- **Definisi lipatan lane (dari kode):** 12 lipatan p01–p12, tumpukan
  latih 11 kasus lain (termasuk minggu mati sebagai negatif);
  fitur persenil dalam-kasus dihitung sekali; hanya bobot logistik
  di-fit ulang per lipatan (L-BFGS-B, lambda 0,2). B1: bobot
  per-track di-fit ulang, alpha=0,25 TETAP. Rerun protokol lab
  (9 lipatan, tumpukan breakout saja) di `loo9_shared.py`: C4-repro
  mean9 0,3428; B1 a=0,25 mean9 0,3914 (p03 0,4329 — tetap di bawah
  0,4539).
- **Koreksi:** "C4-repro" lane memakai set fitur yang BERBEDA dari
  lab (9 dari 19 fitur) — model gaya-C4, bukan C4 yang sama.
  Implementasi literal fitur lab (6029) di `labfeat.py`:
  bobot publikasi -> tabel fit tereproduksi PERSIS 13/13
  (mean 0,5696); LOO 9 lipatan refit -> PERSIS 9/9 (mean9 0,4283).
  **Angka LOO lab 0,4283 BENAR dan terverifikasi independen.**
  Selisih lama (0,3570/0,3428 vs 0,4283) sepenuhnya dijelaskan
  oleh set fitur, bukan protokol dan bukan kesalahan lab.
- Repo artefak: https://github.com/adeqaila/makefun-undervisited-radar-lane1-ceiling
  (main.py sha256
  `bb99e34d38fe67486ca92728ed6ef01dc23b60a10aa6186a7ac1a609f32c2439`).

## 9. Adendum — koreksi panjang list B1 + paket reproduksi LOSO (6 Des 10:44 WIB, dari audit AUDIT84.md)

- **Koreksi dokumentasi (temuan audit §13.4, diverifikasi parent):**
  `main.py` B1 memakai `K_QUIET=6, K_NORMAL=6, K_VIRAL=10` (6/6/10),
  sedangkan referensi v23 terverifikasi memakai `K_QUIET=6, K_NORMAL=8`
  (`v23_ref.py` K_NORMAL=8) — jadi B1 MEMPERPENDEK list normal 8→6
  relatif terhadap v23. Label "6/6/10 (same as v23)" di README.md dan
  di header `main.py`/`best_b1_a025.py` TIDAK AKURAT. `main.py` sendiri
  TIDAK diubah (sha256 `bb99e34d…` tetap; verdict re-validasi Yuko 6037
  tidak terpengaruh) — koreksi hanya di dokumentasi (README.md baris 10).
  Catatan: §2 baris 65 ("panjang 6/6/10") adalah tentang reproduksi
  C4 — spesifikasi C4 (6029) memang memakai 6/6/10 — bukan klaim B1.
- **Paket reproduksi LOSO B1 (untuk re-run penguji, Yuko 6067/6074):**
  `loo9_shared.py` sudah di repo (commit 19727ed), ditambah empat modul
  yang diimpornya — `core.py`, `logit.py`, `learned2.py`,
  `final_push.py` — agar LOSO 60 dapat di-re-run dari repo ini.
  Tabel LOO per kasus (9 lipatan, protokol ketat): p01 0,1303 · p02 0 ·
  p03 0,4329 · p04 0,1513 · p05 0,4539 · p06 0,3933 · p07 0,6023 ·
  p08 0,6809 · p09 0,6773 → Q/N/V/none 8/6/36/10 = **60** (12 lipatan:
  mean9 0,4008, mean12 0,5506, poin 62). Status tetap PROVISIONAL
  sampai penguji re-run protokol ketat sendiri. Kit diharapkan di
  `<parent>/kit-fresh` (lihat `core.py`).
- **Audit 84:** laporan lengkap di `audit84/AUDIT84.md` (756 baris).
  Ringkas: artefak 84 terverifikasi identitas + aritmetika (84 = 24+14+36+10);
  FIT mean12 0,7285; PARTIAL LOSO 82–84 (A tidak bisa di-refit, artefak
  inferensi saja); rentang jujur keluarga 72–84; cap quiet n=2 DITUTUP
  sebagai aturan (realized 88, expected −0,45, nested 78); drift 12/12
  terverifikasi (referensi saja); B1 LOSO 60 terverifikasi ulang oleh
  audit (PROVISIONAL sebagai angka gerbang). Tidak ada kandidat 85+.
