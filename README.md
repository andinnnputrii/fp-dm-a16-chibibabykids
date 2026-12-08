# FP Data Mining Kelompok A-16 — Market Basket Analysis Toko Chibibabykids

Task: **Association Rules (Apriori)** · Framework: **CRISP-DM**

## Isi folder

| File | Keterangan |
|---|---|
| `FP-DM-A-16-REPORT.pdf` | Laporan final project (BAB I–V, daftar pustaka, lampiran). |
| `FP-DM-A-16-LINKSTREAMLIT.pdf` | Link aplikasi Streamlit. |
| `FP-DM-A-16-DATASET.csv` | Dataset mentah (ekspor TikTok Shop/Tokopedia, 46.629 baris × 65 kolom, sep `;`, latin1). **Berisi data pribadi pembeli — jangan diunggah ke GitHub publik.** |
| `FP-DM-A-16-KODEPROGRAM.ipynb` | Notebook lengkap (sudah berisi output): Data Understanding → Data Preparation → Modeling (Apriori 3 skenario + FP-Growth) → Evaluation (Fisher + BH, validasi temporal, sensitivitas, segmentasi kanal) → ekspor hasil ke `streamlit_app/data/`. |
| `streamlit_app/app.py` | Aplikasi Streamlit 8 halaman (EDA, modeling, evaluasi, rekomendasi, Apriori interaktif). |
| `streamlit_app/data/` | Hasil notebook tanpa data pribadi (Order ID dianonimkan). Dibaca oleh app. |
| `streamlit_app/requirements.txt` | Library untuk Streamlit Cloud. |
| `gambar/` | Grafik dari notebook untuk ditempel di laporan (EDA, heatmap lift, perbandingan skenario, scatter rules). |

## Menjalankan notebook
1. Taruh `FP-DM-A-16-DATASET.csv` satu folder dengan notebook (di Colab: upload ke `/content`).
2. Colab: jalankan `!pip install mlxtend` di sel pertama. Lokal: `pip install pandas numpy matplotlib scipy mlxtend`.
3. Run All (±10 detik). Folder `streamlit_app/data/` dan `gambar/` akan dibuat/diperbarui otomatis.

## Menjalankan Streamlit di laptop
```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (gratis)
1. Buat repository GitHub baru (boleh public), misal `fp-dm-a16-chibibabykids`.
2. Upload **isi folder `streamlit_app/`** saja: `app.py`, `requirements.txt`, `.gitignore`, dan folder `data/`.
   JANGAN upload `FP-DM-A-16-DATASET.csv` (ada nama, no. HP, alamat pembeli).
3. Buka https://share.streamlit.io → login dengan GitHub → **Create app** → pilih repo, branch `main`, main file `app.py`.
4. (Opsional) Advanced settings → Python 3.12 atau 3.13.
5. Klik **Deploy**, tunggu 2–5 menit. Salin URL `https://<nama>.streamlit.app`.
6. Tulis URL tersebut di dokumen, export sebagai **FP-DM-A-16-LINKSTREAMLIT.pdf**.

Jika deploy gagal karena versi library, ganti `==` pada `requirements.txt` menjadi `>=` lalu deploy ulang.
