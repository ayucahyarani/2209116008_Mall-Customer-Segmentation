import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Mall Customer Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Tema visual: navy, biru, dan latar terang
st.markdown("""
<style>
    .stApp { background: #F5F7FB; }
    [data-testid="stHeader"] { background: rgba(245,247,251,0.9); }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E8ECF3; }
    .block-container { padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1500px; }
    h1, h2, h3 { color: #172B4D; }
    .main-title { font-size: 2rem; font-weight: 750; color: #172B4D; margin-bottom: .15rem; }
    .sub-title { color: #64748B; font-size: .95rem; margin-bottom: 1.2rem; }
    .eyebrow { color: #2563EB; font-size: .75rem; font-weight: 750; letter-spacing: .10em; text-transform: uppercase; }
    .section-note { color: #64748B; font-size: .88rem; margin-top: -.45rem; margin-bottom: 1rem; }
    .insight-card {
        background: #FFFFFF; border: 1px solid #E5EAF2; border-left: 4px solid #2563EB;
        padding: 1rem 1.1rem; border-radius: 10px; min-height: 118px;
    }
    .insight-label { color: #64748B; font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
    .insight-text { color: #243B5A; font-size: .91rem; margin-top: .4rem; line-height: 1.5; }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E5EAF2; padding: 14px 16px;
        border-radius: 12px; box-shadow: 0 2px 8px rgba(23,43,77,.035);
    }
    div[data-testid="stMetricLabel"] { color: #64748B; }
    div[data-testid="stMetricValue"] { color: #172B4D; }
    .panel {
        background: #FFFFFF; border: 1px solid #E5EAF2; padding: 1rem 1.1rem;
        border-radius: 12px; margin-bottom: .8rem;
    }
    .small-muted { color: #64748B; font-size: .82rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #E5EAF2; }
    .stTabs [data-baseweb="tab"] { background: #FFFFFF; border-radius: 8px 8px 0 0; padding: 10px 16px; }
    .stTabs [aria-selected="true"] { color: #1D4ED8; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 2. SUMBER DATA DAN MODEL
# =========================================================
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "ayucahyarani/Data-Mining/main/Mall_Customers.csv"
)
MODEL_PATH = Path(__file__).parent / "mall_customer_segmentation_pipeline.joblib"

FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
CLUSTER_COLORS = ["#2563EB", "#0F766E", "#7C3AED", "#D97706", "#DB2777", "#64748B"]

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

try:
    df = load_data()
except Exception as e:
    st.error("Dataset gagal dimuat. Periksa koneksi internet dan alamat dataset.")
    st.exception(e)
    st.stop()

try:
    model_artifact = load_model()
except Exception as e:
    st.error("File model gagal dibaca. Periksa kecocokan versi NumPy, scikit-learn, dan joblib dengan lingkungan saat model dibuat.")
    st.exception(e)
    st.stop()

if model_artifact is not None:
    pipeline = model_artifact["pipeline"]
    model_features = model_artifact["features"]
    df["Cluster"] = pipeline.predict(df[model_features])
else:
    pipeline = None
    model_features = FEATURES

# =========================================================
# 3. FILTER
# =========================================================
st.sidebar.markdown("## Filter Dashboard")
st.sidebar.caption("Gunakan filter untuk melihat karakteristik kelompok pelanggan.")
gender_options = ["Semua"] + sorted(df["Gender"].dropna().unique().tolist())
selected_gender = st.sidebar.selectbox("Gender pelanggan", gender_options)
filtered = df.copy()
if selected_gender != "Semua":
    filtered = filtered[filtered["Gender"] == selected_gender]

st.sidebar.divider()
st.sidebar.markdown("**Tentang dashboard**")
st.sidebar.caption("Analisis eksploratif dan segmentasi pelanggan menggunakan K-Means.")
st.sidebar.caption("Dataset: Mall Customers · 200 observasi")
st.sidebar.caption("Fitur clustering: usia, pendapatan tahunan, dan Spending Score.")

# =========================================================
# 4. HEADER DAN KPI
# =========================================================
st.markdown('<div class="eyebrow">CUSTOMER ANALYTICS · K-MEANS</div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">Mall Customer Segmentation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Ringkasan karakteristik pelanggan dan eksplorasi hasil segmentasi untuk mendukung pemahaman kelompok pelanggan.</div>',
    unsafe_allow_html=True
)

if filtered.empty:
    st.warning("Tidak ada data untuk filter yang dipilih.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total pelanggan", f"{len(filtered):,}", help="Jumlah baris pelanggan setelah filter.")
k2.metric("Rata-rata usia", f"{filtered['Age'].mean():.1f} tahun")
k3.metric("Rata-rata pendapatan", f"${filtered['Annual Income (k$)'].mean():.1f}k")
k4.metric("Rata-rata Spending Score", f"{filtered['Spending Score (1-100)'].mean():.1f}")

# =========================================================
# 5. TAB DASHBOARD
# =========================================================
tab_overview, tab_distribution, tab_composition, tab_relationship, tab_cluster, tab_prediction = st.tabs([
    "Overview", "Distribusi", "Komposisi", "Hubungan", "Segmentasi", "Uji Model"
])

# ------------------------- OVERVIEW -----------------------
with tab_overview:
    left, right = st.columns([1.45, 1])
    with left:
        st.subheader("Sebaran pelanggan berdasarkan cluster")
        if "Cluster" in filtered.columns:
            cluster_counts = (
                filtered["Cluster"].value_counts().sort_index()
                .rename_axis("Cluster").reset_index(name="Jumlah")
            )
            fig = px.bar(
                cluster_counts, x="Cluster", y="Jumlah", text="Jumlah",
                color="Cluster", color_discrete_sequence=CLUSTER_COLORS,
                labels={"Jumlah": "Jumlah pelanggan", "Cluster": "Cluster"}
            )
            fig.update_layout(
                height=315, showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#334155")
            )
            fig.update_traces(marker_line_width=0, textposition="outside")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Tambahkan file model untuk menampilkan hasil cluster.")
    with right:
        st.subheader("Ringkasan temuan")
        st.markdown(
            '<div class="insight-card"><div class="insight-label">Interpretasi</div>'
            '<div class="insight-text">Dashboard merangkum sebaran usia, pendapatan tahunan, Spending Score, serta hasil pengelompokan pelanggan.</div></div>',
            unsafe_allow_html=True
        )
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="insight-card"><div class="insight-label">Insight</div>'
            '<div class="insight-text">Cluster membantu memperlihatkan kelompok pelanggan dengan kombinasi karakteristik yang berbeda. Perbedaan tersebut perlu dibaca melalui profil tiap cluster.</div></div>',
            unsafe_allow_html=True
        )
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="insight-card"><div class="insight-label">Actionable insight</div>'
            '<div class="insight-text">Gunakan profil cluster sebagai dasar menyusun hipotesis strategi pemasaran, lalu evaluasi efektivitasnya menggunakan data transaksi aktual.</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="small-muted">Catatan metodologis: Spending Score merupakan skor yang disediakan dalam dataset, bukan nominal transaksi atau ukuran profitabilitas pelanggan.</div>',
        unsafe_allow_html=True
    )

# ------------------------- DISTRIBUSI --------------------
with tab_distribution:
    st.subheader("Pilar 1 · Distribusi")
    st.markdown('<div class="section-note">Melihat pola sebaran dan rentang nilai pada setiap variabel numerik.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    chart_specs = [
        ("Age", "Distribusi usia", "Usia (tahun)"),
        ("Annual Income (k$)", "Distribusi pendapatan tahunan", "Pendapatan (ribu USD)"),
        ("Spending Score (1-100)", "Distribusi Spending Score", "Spending Score")
    ]
    for col, (field, title, xlabel) in zip([c1, c2, c3], chart_specs):
        with col:
            fig = px.histogram(filtered, x=field, nbins=15, title=title, color_discrete_sequence=["#3976D2"])
            fig.update_layout(height=300, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_title=xlabel, yaxis_title="Jumlah pelanggan")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("**Interpretasi**")
    st.write("Histogram memperlihatkan bagaimana pelanggan tersebar pada rentang usia, pendapatan tahunan, dan Spending Score.")
    st.markdown("**Insight**")
    st.write("Puncak histogram menunjukkan rentang nilai yang paling sering muncul. Sebaran yang lebar menunjukkan karakteristik pelanggan yang beragam.")
    st.markdown("**Actionable Insight**")
    st.write("Gunakan rentang dan konsentrasi data ini untuk memahami karakteristik umum pelanggan sebelum menelaah profil cluster secara lebih spesifik.")

# ------------------------- KOMPOSISI ---------------------
with tab_composition:
    st.subheader("Pilar 2 · Komposisi")
    st.markdown('<div class="section-note">Menunjukkan proporsi kelompok kategori di dalam data yang sedang difilter.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        gender_counts = filtered["Gender"].value_counts().rename_axis("Gender").reset_index(name="Jumlah")
        fig = px.pie(gender_counts, names="Gender", values="Jumlah", hole=.62, title="Komposisi gender", color_discrete_sequence=["#2563EB", "#A5B4FC"])
        fig.update_layout(height=350, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)")
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        if "Cluster" in filtered.columns:
            cc = filtered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah")
            fig = px.pie(cc, names="Cluster", values="Jumlah", hole=.62, title="Komposisi cluster", color_discrete_sequence=CLUSTER_COLORS)
            fig.update_layout(height=350, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)")
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    if not gender_counts.empty:
        top_gender = gender_counts.iloc[0]["Gender"]
        pct = gender_counts.iloc[0]["Jumlah"] / len(filtered) * 100
        st.markdown("**Interpretasi**")
        st.write(f"Pada data yang sedang ditampilkan, kelompok gender terbanyak adalah {top_gender} dengan proporsi {pct:.1f}%.")
        st.markdown("**Insight**")
        st.write("Grafik menunjukkan komposisi gender, tetapi tidak membuktikan bahwa gender menyebabkan perbedaan perilaku belanja.")
        st.markdown("**Actionable Insight**")
        st.write("Gunakan informasi ini sebagai deskripsi karakteristik pelanggan. Hindari menetapkan strategi hanya berdasarkan gender tanpa menguji kebutuhan dan respons pelanggan.")

# ------------------------- HUBUNGAN ----------------------
with tab_relationship:
    st.subheader("Pilar 3 · Hubungan antarvariabel")
    st.markdown('<div class="section-note">Scatter plot dan korelasi Spearman digunakan untuk mengeksplorasi pola hubungan, bukan sebab-akibat.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(filtered, x="Age", y="Spending Score (1-100)", color="Gender", title="Usia dan Spending Score", color_discrete_sequence=["#2563EB", "#F59E0B"], opacity=.8)
        fig.update_layout(height=380, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        fig = px.scatter(filtered, x="Annual Income (k$)", y="Spending Score (1-100)", color="Gender", title="Pendapatan dan Spending Score", color_discrete_sequence=["#2563EB", "#F59E0B"], opacity=.8)
        fig.update_layout(height=380, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    age_corr = filtered["Age"].corr(filtered["Spending Score (1-100)"], method="spearman")
    income_corr = filtered["Annual Income (k$)"].corr(filtered["Spending Score (1-100)"], method="spearman")
    r1, r2 = st.columns(2)
    r1.metric("Spearman · Usia vs Spending Score", f"{age_corr:.3f}" if pd.notna(age_corr) else "Tidak tersedia")
    r2.metric("Spearman · Pendapatan vs Spending Score", f"{income_corr:.3f}" if pd.notna(income_corr) else "Tidak tersedia")
    st.markdown("**Interpretasi**")
    st.write("Koefisien Spearman menunjukkan arah dan kekuatan hubungan monoton antarvariabel.")
    st.markdown("**Insight**")
    st.write("Nilai korelasi mendekati -1 atau +1 menunjukkan hubungan monoton yang lebih kuat; nilai mendekati 0 menunjukkan hubungan monoton yang lemah. Korelasi tidak membuktikan sebab-akibat.")
    st.markdown("**Actionable Insight**")
    st.write("Gunakan pola ini sebagai bahan eksplorasi. Pengaruh strategi pemasaran perlu diuji dengan data transaksi aktual atau eksperimen yang sesuai.")

# ------------------------- SEGMENTASI --------------------
with tab_cluster:
    st.subheader("Pilar 4 · Perbandingan dan profil cluster")
    st.markdown('<div class="section-note">Membandingkan ukuran dan karakteristik rata-rata pelanggan pada setiap kelompok hasil K-Means.</div>', unsafe_allow_html=True)
    if model_artifact is None:
        st.warning("File model belum ditemukan. Letakkan file mall_customer_segmentation_pipeline.joblib di folder yang sama dengan app.py.")
    else:
        st.caption(f"Model K-Means dengan K = {model_artifact['k_final']}")
        cluster_counts = filtered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah pelanggan")
        fig = px.bar(cluster_counts, x="Cluster", y="Jumlah pelanggan", color="Cluster", text="Jumlah pelanggan", color_discrete_sequence=CLUSTER_COLORS, title="Jumlah pelanggan per cluster")
        fig.update_layout(height=330, showlegend=False, margin=dict(l=8, r=8, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)")
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        profile = filtered.groupby("Cluster").agg(
            Jumlah_Pelanggan=("CustomerID", "count"),
            Rata_rata_Usia=("Age", "mean"),
            Rata_rata_Pendapatan=("Annual Income (k$)", "mean"),
            Rata_rata_Spending_Score=("Spending Score (1-100)", "mean")
        ).round(2)
        st.markdown("**Profil setiap cluster**")
        st.dataframe(profile, use_container_width=True)
        st.markdown("**Interpretasi**")
        st.write("Setiap cluster memiliki kombinasi karakteristik usia, pendapatan tahunan, dan Spending Score yang berbeda.")
        st.markdown("**Insight**")
        st.write("Perbedaan profil membantu mengidentifikasi kelompok pelanggan dengan karakteristik tertentu. Kelompok dengan pendapatan dan Spending Score tinggi dapat dipertimbangkan sebagai prioritas potensial, bukan otomatis pelanggan paling menguntungkan.")
        st.markdown("**Actionable Insight**")
        st.write("Rancang hipotesis strategi sesuai profil kelompok. Contohnya, uji program loyalitas pada kelompok dengan Spending Score tinggi dan uji promosi yang relevan pada kelompok dengan Spending Score rendah. Evaluasi hasilnya menggunakan data transaksi aktual.")

# ------------------------- UJI MODEL ---------------------
with tab_prediction:
    st.subheader("Uji model · Eksplorasi cluster pelanggan")
    st.markdown('<div class="section-note">Masukkan tiga fitur yang digunakan model untuk melihat cluster tempat kombinasi karakteristik tersebut dikelompokkan.</div>', unsafe_allow_html=True)
    if model_artifact is None:
        st.info("Fitur ini aktif setelah file model ditambahkan.")
    else:
        with st.form("prediction_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=30)
            with p2:
                income = st.number_input("Pendapatan tahunan (ribu USD)", min_value=0.0, max_value=300.0, value=70.0)
            with p3:
                score = st.number_input("Spending Score", min_value=1, max_value=100, value=65)
            submitted = st.form_submit_button("Temukan cluster", type="primary")
        if submitted:
            new_customer = pd.DataFrame([{
                "Age": age,
                "Annual Income (k$)": income,
                "Spending Score (1-100)": score
            }])[model_features]
            prediction = pipeline.predict(new_customer)[0]
            st.success(f"Kombinasi karakteristik tersebut dikelompokkan ke Cluster {prediction}.")
            st.caption("Ini adalah penempatan ke cluster berdasarkan tiga nilai yang dimasukkan, bukan prediksi Spending Score atau nilai transaksi.")

# =========================================================
# 6. CATATAN DAN FOOTER
# =========================================================
st.divider()
st.markdown(
    '<div class="small-muted">Sumber: Mall Customers dataset · Metode: K-Means clustering. '
    'Spending Score merupakan skor yang tersedia dalam dataset, bukan nominal transaksi aktual. '
    'Annual Income menunjukkan pendapatan pelanggan, bukan pendapatan mal. '
    'Hasil segmentasi tidak secara langsung mengukur profitabilitas atau hubungan sebab-akibat.</div>',
    unsafe_allow_html=True
)
