"""
FP Data Mining Kelompok A-16 — Market Basket Analysis Toko Chibibabykids
Aplikasi Streamlit untuk menampilkan hasil EDA, Apriori, evaluasi, dan rekomendasi bisnis.
Semua data di folder data/ dihasilkan oleh notebook FP-DM-A-16-KODEPROGRAM.ipynb (tanpa data pribadi pembeli).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

st.set_page_config(page_title="MBA Chibibabykids – FP DM A-16", page_icon="🎒", layout="wide")

DATA = Path(__file__).parent / "data"
BIRU, ORANYE, ABU = "#257de0", "#f47230", "#9c9c9c"
SKENARIO = {"Skenario 1": (0.0015, 0.10), "Skenario 2": (0.0020, 0.15), "Skenario 3": (0.0050, 0.20)}
SKENARIO_TERPILIH = "Skenario 2"


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    d = {}
    for f in DATA.glob("*.csv"):
        d[f.stem] = pd.read_csv(f)
    d["ringkasan"] = json.load(open(DATA / "ringkasan_mentah.json"))
    d["basket"]["tanggal"] = pd.to_datetime(d["basket"]["tanggal"])
    d["basket"]["items_list"] = d["basket"]["items"].str.split("|")
    d["item_bersih"]["Created Time"] = pd.to_datetime(d["item_bersih"]["Created Time"])
    return d


D = load()
basket = D["basket"]


def bar_h(series, title, xlab="", color=BIRU, fmt=None):
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=color,
                           text=[fmt(v) if fmt else f"{v:,}" for v in s.values], textposition="outside",
                           hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_layout(title=title, height=max(260, 28 * len(s) + 90), margin=dict(l=10, r=40, t=50, b=10),
                      xaxis_title=xlab, plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    return fig


@st.cache_data
def mine(items_tuple, min_sup, min_conf):
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit_transform([list(t) for t in items_tuple]), columns=te.columns_)
    fi = apriori(X, min_support=min_sup, use_colnames=True)
    if len(fi) == 0 or fi["itemsets"].map(len).max() < 2:
        return fi, pd.DataFrame(), len(X)
    r = association_rules(fi, metric="confidence", min_threshold=min_conf)
    r = r[r["lift"] > 1].copy()
    r["antecedent"] = r["antecedents"].map(lambda s: " + ".join(sorted(s)))
    r["consequent"] = r["consequents"].map(lambda s: " + ".join(sorted(s)))
    fi["itemset"] = fi["itemsets"].map(lambda s: " + ".join(sorted(s)))
    fi["length"] = fi["itemsets"].map(len)
    return fi, r.sort_values("lift", ascending=False), len(X)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🎒 Chibibabykids MBA")
st.sidebar.caption("FP Data Mining – Kelompok A-16\nAssociation Rules (Apriori) · CRISP-DM")
halaman = st.sidebar.radio("Halaman", [
    "1. Ringkasan Proyek", "2. Data Understanding", "3. Data Preparation", "4. EDA (data bersih)",
    "5. Modeling: Apriori", "6. Evaluasi & Validasi", "7. Rekomendasi Bisnis", "8. Coba Apriori Sendiri"])
st.sidebar.divider()
st.sidebar.caption("Sumber data: ekspor riwayat pesanan TikTok Shop & Tokopedia Toko Chibibabykids "
                   "(Apr 2023 – Okt 2026). Data pribadi pembeli tidak ditampilkan.")

R = D["ringkasan"]
rek = D["rekap_cleaning"]
perb = D["perbandingan_skenario"]
rules_final = D["rules_skenario2"]

# ================================================================== 1
if halaman.startswith("1"):
    st.title("Analisis Pola Kombinasi Pembelian Produk dengan Algoritma Apriori")
    st.subheader("Studi kasus: Toko Chibibabykids (perlengkapan anak & sekolah)")
    c = st.columns(4)
    c[0].metric("Baris data mentah", f"{R['baris_transaksi']:,}")
    c[1].metric("Transaksi siap analisis", f"{len(basket):,}")
    c[2].metric("Kelompok produk (item)", basket["items_list"].explode().nunique())
    c[3].metric(f"Aturan asosiasi ({SKENARIO_TERPILIH})", len(rules_final))
    st.markdown("""
**Masalah bisnis.** Paket *bundling* dan rekomendasi *cross-selling* (terutama saat *live streaming* TikTok)
masih disusun berdasarkan intuisi. Proyek ini mencari kombinasi produk yang **benar-benar sering dibeli bersama**
dalam satu pesanan.

**Rumusan masalah**
1. Bagaimana mengolah data mentah transaksi agar siap dianalisis dengan Association Rules?
2. Bagaimana pola kombinasi pembelian yang terbentuk berdasarkan support, confidence, dan lift?
3. Rekomendasi bundling & cross-selling apa yang dapat diterapkan?

**Alur CRISP-DM** → Business Understanding → Data Understanding → Data Preparation → Modeling (Apriori, 3 skenario)
→ Evaluation (signifikansi statistik + validasi temporal 2026) → Deployment (aplikasi ini).
""")
    st.info("**Temuan utama:** 86% pesanan hanya berisi 1 jenis produk. Pola terkuat adalah **paket bekal sekolah** "
            "(Kotak Makan Tritan + Tas Bekal + Botol Minum + Alat Makan). Pesanan multi-produk bernilai rata-rata "
            "**2,3× lebih besar**, dan peluang pesanan multi-produk tertinggi ada di kanal **LIVE**.")

# ================================================================== 2
elif halaman.startswith("2"):
    st.title("Data Understanding")
    c = st.columns(4)
    c[0].metric("Dimensi file mentah", f"{R['dimensi_mentah'][0]:,} × {R['dimensi_mentah'][1]}")
    c[1].metric("Baris transaksi (tanpa metadata)", f"{R['baris_transaksi']:,}")
    c[2].metric("Order ID unik", f"{R['order_unik']:,}")
    c[3].metric("Periode", f"{R['periode'][0][:10]} s.d. {R['periode'][1][:10]}")
    st.warning("Baris pertama file adalah **deskripsi kolom** dari sistem ekspor marketplace (bukan transaksi) → dibuang.")

    st.subheader("Kelengkapan tiap atribut (65 kolom)")
    prof = D["profil_kolom"]
    fig = px.bar(prof.sort_values("missing_%"), x="missing_%", y="kolom", orientation="h",
                 color_discrete_sequence=[BIRU], height=1100, labels={"missing_%": "% nilai kosong", "kolom": ""})
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(prof, width="stretch", height=1100, hide_index=True)

    st.subheader("Distribusi atribut kunci (baris)")
    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_h(pd.Series(R["status"]), "Order Status"), width="stretch")
    c2.plotly_chart(bar_h(pd.Series(R["order_channel"]), "Order Channel"), width="stretch")
    c1.plotly_chart(bar_h(pd.Series(R["purchase_channel"]), "Purchase Channel"), width="stretch")
    c2.plotly_chart(bar_h(pd.Series(R["return_type"]), "Cancelation/Return Type"), width="stretch")
    st.plotly_chart(bar_h(pd.Series(R["product_category_top15"]), "15 Product Category teratas (kategori platform)"),
                    width="stretch")
    st.markdown(f"""
**Masalah kualitas data yang ditemukan**
- Kolom 100% kosong: *Checked Marked by*, *Tokopedia Invoice Number*; hampir kosong: *Seller Note*, *Zipcode*.
- Kolom pembatalan/retur kosong secara wajar (hanya terisi saat batal/retur) → bukan missing yang diimputasi.
- Status pesanan beragam (Selesai, Dibatalkan, Dikirim, Perlu dikirim).
- **{R['bubble_wrap']} baris "TAMBAHAN BUBBLE WRAP"** (jasa pengemasan, bukan produk).
- `Product Category` platform tidak konsisten ({R['n_product_category']} kategori) dan `Product Name` berupa
  {R['n_product_name']} judul SEO yang panjang → perlu standardisasi kelompok produk.
- Ada produk di luar perlengkapan anak (deodoran, pakaian dewasa, snack).
- Kolom data pribadi (nama, telepon, alamat) tidak dipakai dan tidak ditampilkan.
""")

# ================================================================== 3
elif halaman.startswith("3"):
    st.title("Data Preparation")
    st.subheader("Rekap tahapan pembersihan")
    st.dataframe(rek, width="stretch", hide_index=True)
    fig = go.Figure(go.Funnel(y=rek["Tahap"], x=rek["Sisa Order ID"], marker_color=BIRU,
                              textinfo="value+percent initial"))
    fig.update_layout(title="Sisa Order ID di setiap tahap", height=380, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Standardisasi Product Name → Kelompok Produk")
    st.caption("Pemetaan berbasis kata kunci; urutan aturan memprioritaskan paket/set dan tas bekal. "
               "Material stainless dan tritan dipisah karena lini produk & harga berbeda.")
    mp = D["mapping_kelompok"]
    pilih = st.selectbox("Lihat judul produk pada kelompok:", sorted(mp["Kelompok Produk"].unique()))
    st.dataframe(mp[mp["Kelompok Produk"] == pilih], width="stretch", hide_index=True)

    st.subheader("Transformasi ke keranjang transaksi & one-hot encoding")
    dist = basket["n_kelompok"].value_counts().sort_index()
    c1, c2 = st.columns([2, 3])
    c1.dataframe(pd.DataFrame({"jumlah transaksi": dist, "persen": (dist / dist.sum() * 100).round(2)}),
                 width="stretch")
    fig = px.bar(x=dist.index.astype(str), y=dist.values, labels={"x": "Jumlah kelompok produk per pesanan", "y": "Transaksi"},
                 color_discrete_sequence=[BIRU], title="Distribusi ukuran keranjang")
    c2.plotly_chart(fig, width="stretch")
    st.markdown("Contoh matriks biner (5 transaksi multi-item pertama):")
    contoh = basket[basket.n_kelompok >= 2].head(5)
    te = TransactionEncoder()
    st.dataframe(pd.DataFrame(te.fit_transform(contoh["items_list"]), columns=te.columns_, index=contoh["order"]).astype(int),
                 width="stretch")
    st.info("Transaksi 1-item **tetap dipakai** karena support harus dihitung dari seluruh transaksi. "
            "Membuangnya membuat support & confidence terlihat besar secara semu (lihat halaman Evaluasi).")

# ================================================================== 4
elif halaman.startswith("4"):
    st.title("Exploratory Data Analysis (setelah preparation)")
    tmin, tmax = basket["tanggal"].min().date(), basket["tanggal"].max().date()
    c1, c2 = st.columns([3, 2])
    rentang = c1.slider("Rentang tanggal", tmin, tmax, (tmin, tmax))
    kanal_opsi = sorted(basket["order_channel"].dropna().unique())
    kanal_pilih = c2.multiselect("Order Channel", kanal_opsi, default=kanal_opsi)
    b = basket[(basket.tanggal.dt.date.between(*rentang)) & basket.order_channel.isin(kanal_pilih)]
    if len(b) == 0:
        st.warning("Tidak ada transaksi pada filter ini.")
        st.stop()
    c = st.columns(4)
    c[0].metric("Transaksi", f"{len(b):,}")
    c[1].metric("% pesanan multi-produk", f"{(b.n_kelompok >= 2).mean():.1%}")
    c[2].metric("Rata-rata nilai order", f"Rp{b.nilai_order.mean():,.0f}")
    c[3].metric("Rata-rata kelompok/pesanan", f"{b.n_kelompok.mean():.2f}")

    sup = b["items_list"].explode().value_counts() / len(b)
    st.plotly_chart(bar_h(sup, "Support tiap kelompok produk (proporsi transaksi)", fmt=lambda v: f"{v:.1%}"),
                    width="stretch")
    bulan = b.set_index("tanggal").resample("MS").size()
    fig = px.line(x=bulan.index, y=bulan.values, labels={"x": "", "y": "Transaksi"}, title="Transaksi per bulan",
                  color_discrete_sequence=[BIRU], markers=True)
    st.plotly_chart(fig, width="stretch")
    st.caption("Puncak selalu di **Juni–Juli** (tahun ajaran baru), kenaikan dimulai April.")

    st.subheader("Perbandingan kanal pesanan")
    k = basket.groupby("order_channel").agg(transaksi=("order", "size"),
                                            pct_multi=("n_kelompok", lambda x: (x >= 2).mean() * 100),
                                            nilai=("nilai_order", "mean")).reset_index()
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(k, x="order_channel", y="pct_multi", text=k.pct_multi.round(1), color_discrete_sequence=[BIRU],
                           labels={"order_channel": "", "pct_multi": "% pesanan multi-produk"},
                           title="% pesanan berisi ≥2 kelompok produk"), width="stretch")
    c2.plotly_chart(px.bar(k, x="order_channel", y="nilai", text=(k.nilai / 1000).round(0).astype(int).astype(str) + "rb",
                           color_discrete_sequence=[BIRU], labels={"order_channel": "", "nilai": "Rp"},
                           title="Rata-rata nilai order"), width="stretch")

    st.subheader("Nilai order: 1 produk vs multi-produk")
    v = b.assign(tipe=np.where(b.n_kelompok >= 2, "≥2 kelompok", "1 kelompok"))
    st.plotly_chart(px.box(v, x="tipe", y="nilai_order", color_discrete_sequence=[BIRU], points=False,
                           labels={"tipe": "", "nilai_order": "Nilai order (Rp)"}), width="stretch")

    st.subheader("Motif/karakter terlaris")
    it = D["item_bersih"]
    it = it[it["Created Time"].dt.date.between(*rentang) & it["Order Channel"].isin(kanal_pilih)]
    mot = it[it.Motif != "Lainnya/Polos"]["Motif"].value_counts().head(15)
    st.plotly_chart(bar_h(mot, "15 motif terlaris (baris item)"), width="stretch")
    st.caption("Pada pesanan multi-produk yang memuat ≥2 item bermotif, **60,5%** semua itemnya bermotif sama → "
               "pelanggan suka set karakter yang serasi.")

# ================================================================== 5
elif halaman.startswith("5"):
    st.title("Modeling: Algoritma Apriori")
    st.markdown("""
| Skenario | min_support | min_confidence | Karakter |
|---|---|---|---|
| 1 | 0,15% | 10% | rendah – pola luas |
| 2 | 0,20% | 15% | menengah – **terpilih** |
| 3 | 0,50% | 20% | tinggi – pola dominan |

Rumus: **Support(A∪B)** = n(A∩B)/N · **Confidence(A⇒B)** = Support(A∪B)/Support(A) · **Lift(A⇒B)** = Confidence/Support(B).
Hanya aturan dengan **lift > 1** yang dipertahankan.
""")
    sk = st.radio("Pilih skenario", list(SKENARIO), index=1, horizontal=True)
    k = sk.split()[-1]
    fi, rr = D[f"itemsets_skenario{k}"], D[f"rules_skenario{k}"]
    c = st.columns(4)
    c[0].metric("Frequent itemset", len(fi))
    c[1].metric("Itemset ≥2 item", int((fi.length >= 2).sum()))
    c[2].metric("Aturan (lift>1)", len(rr))
    c[3].metric("Aturan signifikan", int(rr["signifikan"].sum()))

    tab1, tab2, tab3 = st.tabs(["Frequent itemset", "Association rules", "Visualisasi"])
    with tab1:
        panjang = st.multiselect("Panjang itemset", sorted(fi.length.unique()), default=sorted(fi.length.unique()))
        f = fi[fi.length.isin(panjang)].sort_values(["length", "support"], ascending=[False, False])
        f = f.assign(jumlah_transaksi=(f.support * len(basket)).round().astype(int))
        st.dataframe(f, width="stretch", hide_index=True)
    with tab2:
        semua_item = sorted(basket["items_list"].explode().unique())
        c1, c2, c3 = st.columns(3)
        item_f = c1.multiselect("Mengandung item", semua_item)
        min_lift = c2.slider("Lift minimum", 1.0, float(max(2.0, rr.lift.max())), 1.0, 0.1)
        hanya_sig = c3.checkbox("Hanya yang signifikan", value=True)
        f = rr[rr.lift >= min_lift]
        if hanya_sig:
            f = f[f.signifikan]
        for it_ in item_f:
            f = f[f.antecedent.str.contains(it_, regex=False) | f.consequent.str.contains(it_, regex=False)]
        kol = ["antecedent", "consequent", "support", "confidence", "lift", "leverage", "conviction", "p_adj_BH"]
        st.dataframe(f[kol].round(4), width="stretch", hide_index=True)
        st.download_button("Unduh CSV", f[kol].to_csv(index=False), f"rules_{sk}.csv")
    with tab3:
        fig = px.scatter(rr, x="support", y="confidence", size="lift", color="lift", color_continuous_scale="Blues",
                         hover_data={"antecedent": True, "consequent": True, "lift": ":.2f"},
                         title="Support vs confidence (ukuran & warna = lift)")
        st.plotly_chart(fig, width="stretch")
        top = rr[rr.consequent.str.count(r"\+") == 0].sort_values("lift", ascending=False).head(15)
        top = top.assign(rule=top.antecedent + " ⇒ " + top.consequent)
        st.plotly_chart(bar_h(top.set_index("rule")["lift"], "15 aturan (consequent 1 item) dengan lift tertinggi",
                              fmt=lambda v: f"{v:.2f}"), width="stretch")

# ================================================================== 6
elif halaman.startswith("6"):
    st.title("Evaluasi & Validasi")
    st.subheader("Perbandingan skenario")
    st.dataframe(perb, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(perb, x="Skenario", y="Rules (lift>1)", text="Rules (lift>1)", color_discrete_sequence=[BIRU],
                           title="Jumlah aturan"), width="stretch")
    m = perb.melt(id_vars="Skenario", value_vars=["% signifikan", "% stabil di 2026"])
    c2.plotly_chart(px.bar(m, x="Skenario", y="value", color="variable", barmode="group",
                           color_discrete_sequence=[BIRU, ORANYE], text=m.value.round(1),
                           labels={"value": "%", "variable": ""}, title="Kualitas & stabilitas"), width="stretch")
    st.markdown("""
**Mengapa Skenario 2?** Skenario 3 hanya menghasilkan 9 aturan dan kehilangan pola paket 4 item, sehingga terlalu sempit
untuk menyusun bundling. Skenario 1 menambah 14 aturan tetapi dengan support ≥0,15% (≈43 transaksi) dan confidence rata-rata
lebih rendah. Skenario 2 mempertahankan 82% aturan Skenario 1, confidence rata-rata lebih tinggi, dan selisih persentase
signifikan/stabil dengan skenario lain hanya ±2–3 poin.
""")
    st.subheader("Validasi temporal (train: Apr 2023–Des 2025 → test: Jan–Okt 2026)")
    vk = st.radio("Skenario", list(SKENARIO), index=1, horizontal=True, key="v")
    v = D[f"validasi_skenario{vk.split()[-1]}"]
    c = st.columns(3)
    c[0].metric("Aturan dari data train", len(v))
    c[1].metric("Tetap lift > 1 di 2026", f"{v['tetap_lift>1'].mean():.1%}")
    c[2].metric("Rata-rata selisih confidence", f"{(v.confidence - v.confidence_test).abs().mean():.3f}")
    lim = float(max(v.lift.max(), v.lift_test.max())) * 1.05
    fig = px.scatter(v, x="lift", y="lift_test", color="tetap_lift>1", color_discrete_map={True: BIRU, False: ORANYE},
                     hover_data=["antecedent", "consequent"], labels={"lift": "Lift (train)", "lift_test": "Lift (test 2026)"},
                     log_x=True, log_y=True, title="Lift train vs test")
    fig.add_shape(type="line", x0=1, y0=1, x1=lim, y1=lim, line=dict(dash="dot", color=ABU))
    fig.add_hline(y=1, line_color=ABU)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(v.round(4), width="stretch", hide_index=True)

    st.subheader("Peta lift pasangan kelompok produk")
    lm = D["lift_pasangan"].set_index(D["lift_pasangan"].columns[0])
    urut = basket["items_list"].explode().value_counts().index[:12]
    lm = lm.loc[urut, urut]
    fig = px.imshow(np.log2(lm.astype(float)), color_continuous_scale="RdBu", zmin=-2.5, zmax=2.5, aspect="auto",
                    labels={"color": "log2(lift)"})
    fig.update_traces(text=lm.round(2).astype(str).replace("nan", ""), texttemplate="%{text}",
                      hovertemplate="%{y} & %{x}: lift %{text}<extra></extra>")
    fig.update_layout(height=600)
    st.plotly_chart(fig, width="stretch")
    st.caption("Biru = saling melengkapi (lift>1), merah = saling menggantikan (lift<1). Sel kosong = <20 transaksi bersama.")

    st.subheader("Analisis sensitivitas: membuang transaksi 1-item")
    st.markdown("""
| Data | N | Support | Confidence | Lift (Kotak Makan Tritan ⇒ Tas Bekal) |
|---|---|---|---|---|
| Semua transaksi (dipakai) | 28.933 | 0,0209 | 0,155 | 1,685 |
| Hanya multi-item | 4.002 | 0,1512 | 0,368 | 1,206 |

Membuang transaksi 1-item membuat support & confidence terlihat jauh lebih besar, tetapi populasinya berubah menjadi
"pembeli >1 jenis produk" saja, sehingga tidak menggambarkan seluruh pelanggan.
""")

# ================================================================== 7
elif halaman.startswith("7"):
    st.title("Rekomendasi Bisnis")
    tab0, tab1, tab2, tab3 = st.tabs(["⭐ Aturan Terpilih & Dampak", "📦 Paket Bundling", "🛒 Cross-selling (cek keranjang)",
                                      "🎥 Strategi Live & Musim"])
    with tab0:
        at = D["aturan_terpilih"]
        st.markdown("""
**Aturan final yang diserahkan ke pemilik toko.** Dari 63 aturan Skenario 2, aturan harus: signifikan (p_adj < 0,05),
lift > 1 di data train **dan** data 2026, consequent 1 item, tidak redundan, dan antecedent maksimal 2 item.
Lalu dipilih dua jenis: **jangkauan luas** (support ≥ 1%) untuk bundling & etalase, dan **presisi tinggi**
(confidence ≥ 60%) untuk skrip host live.
""")
        tampil = at.assign(aturan=at.antecedent + " ⇒ " + at.consequent)[
            ["kode", "aturan", "peran", "support", "confidence", "lift", "lift_2026", "pesanan_target_2025"]]
        st.dataframe(tampil.round(3), width="stretch", hide_index=True)
        st.subheader("Simulasi dampak (bukan prediksi)")
        st.caption("Pesanan target = pesanan 2025 yang berisi antecedent tetapi belum berisi consequent. "
                   "Tambahan omzet = target × konversi × rata-rata nilai item consequent pada 2025. "
                   "Angka antar-aturan tidak dijumlahkan karena sasaran bisa tumpang tindih.")
        konv = st.slider("Asumsi % pelanggan yang menerima tawaran", 1, 30, 10) / 100
        sim = at.assign(tambahan=lambda d: d.pesanan_target_2025 * konv * d.nilai_item_consequent)
        sim = sim.assign(aturan=sim.kode + ": " + sim.antecedent + " ⇒ " + sim.consequent)
        st.plotly_chart(bar_h(sim.set_index("aturan")["tambahan"], f"Estimasi tambahan omzet per tahun (konversi {konv:.0%})",
                              xlab="Rp", fmt=lambda v: f"Rp{v/1e6:,.1f} jt"), width="stretch")
    with tab1:
        bd = D["bundling"]
        st.markdown("Itemset dengan **lift > 1 pada seluruh data dan tetap > 1 pada data 2026** layak dijadikan paket.")
        st.dataframe(bd[bd.layak_bundling].drop(columns="layak_bundling").round(4), width="stretch", hide_index=True)
        st.markdown("""
**Usulan paket**
1. **Paket Bekal Lengkap** – Kotak Makan Tritan + Tas Bekal + Botol Minum Tritan (+ Alat Makan). Pola terkuat & paling stabil.
2. **Paket Siap Sekolah PAUD/TK** dan **Paket Siap Sekolah SD** – Tas Ransel + Tas Bekal + Kotak Makan + Botol (dibedakan jenjang).
3. **Paket Bekal + Alat Tulis** – Kotak Makan Tritan + Tas Bekal + Tempat Pensil.
4. **Paket Stainless** – Botol Minum Stainless + Kotak Makan Stainless (lift pasangan 4,1; volume kecil, segmen premium).
5. Susun paket dengan **motif/karakter yang sama** (60,5% pesanan multi-produk bermotif seragam).
""")
    with tab2:
        st.markdown("Pilih produk yang sudah ada di keranjang pelanggan → sistem menampilkan produk yang paling layak ditawarkan "
                    f"berdasarkan aturan signifikan {SKENARIO_TERPILIH}.")
        cs = D["cross_sell"]
        semua_item = sorted(set(" + ".join(cs.antecedent).split(" + ")))
        keranjang = st.multiselect("Isi keranjang", semua_item, default=["Tas Bekal"])
        if keranjang:
            kset = set(keranjang)
            cocok = cs[cs.antecedent.map(lambda a: set(a.split(" + ")) <= kset) & ~cs.consequent.isin(kset)]
            if len(cocok):
                cocok = (cocok.sort_values(["confidence", "lift"], ascending=False)
                         .drop_duplicates("consequent")[["consequent", "antecedent", "confidence", "lift", "support"]])
                for _, r in cocok.iterrows():
                    st.success(f"Tawarkan **{r.consequent}** — {r.confidence:.0%} pelanggan dengan "
                               f"[{r.antecedent}] juga membelinya (lift {r.lift:.2f}).")
            else:
                st.info("Belum ada aturan signifikan untuk kombinasi ini. Coba tambah/ubah item.")
        st.dataframe(cs[["antecedent", "consequent", "support", "confidence", "lift", "conviction"]].round(4),
                     width="stretch", hide_index=True)
    with tab3:
        k = D["kanal"]
        st.dataframe(k, width="stretch", hide_index=True)
        st.dataframe(D["segmen_kanal"], width="stretch", hide_index=True)
        st.markdown("""
- **LIVE** menghasilkan proporsi pesanan multi-produk tertinggi (17,3%) dan nilai order rata-rata tertinggi →
  fokuskan skrip cross-selling di sesi live: setiap kali Tas Bekal/Kotak Makan ditampilkan, host langsung menawarkan
  pasangannya (Kotak Makan/Tas Bekal, Botol, Alat Makan).
- **Video** hampir selalu 1 produk (3,6%) → gunakan video untuk produk tunggal / paket jadi, bukan cross-selling.
- **Musim**: transaksi naik sejak April dan memuncak **Juni–Juli** → siapkan stok paket dan materi promo bundling
  paling lambat Mei.
- Pesanan multi-produk bernilai rata-rata **Rp526 rb vs Rp229 rb** (2,3×) → menaikkan porsi pesanan multi-produk
  berdampak langsung ke omzet per pesanan.
""")

# ================================================================== 8
elif halaman.startswith("8"):
    st.title("Coba Apriori Sendiri")
    st.caption("Algoritma Apriori dijalankan ulang secara langsung pada data keranjang dengan parameter pilihan Anda.")
    c1, c2, c3 = st.columns(3)
    ms = c1.number_input("min_support", 0.0005, 0.2, 0.002, 0.0005, format="%.4f")
    mc = c2.number_input("min_confidence", 0.01, 1.0, 0.15, 0.01)
    kanal_opsi = sorted(basket["order_channel"].dropna().unique())
    kp = c3.multiselect("Order Channel", kanal_opsi, default=kanal_opsi)
    tmin, tmax = basket["tanggal"].min().date(), basket["tanggal"].max().date()
    rentang = st.slider("Rentang tanggal", tmin, tmax, (tmin, tmax))
    b = basket[basket.order_channel.isin(kp) & basket.tanggal.dt.date.between(*rentang)]
    if len(b) < 50:
        st.warning("Transaksi terlalu sedikit.")
        st.stop()
    fi, rr, n = mine(tuple(tuple(x) for x in b["items_list"]), ms, mc)
    c = st.columns(3)
    c[0].metric("Transaksi", f"{n:,}")
    c[1].metric("Frequent itemset", len(fi))
    c[2].metric("Aturan (lift>1)", len(rr))
    if len(rr):
        st.dataframe(rr[["antecedent", "consequent", "support", "confidence", "lift", "conviction"]].round(4),
                     width="stretch", hide_index=True)
    else:
        st.info("Tidak ada aturan dengan parameter ini. Turunkan min_support atau min_confidence.")
