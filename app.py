"""
Customer Segmentation Dashboard — Kelompok 4
Frontend refresh compatible with the current main branch APIs.
Core data/ML modules are intentionally kept unchanged.
"""
from pathlib import Path
import hashlib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_preprocessing import load_dataset, validate_dataset, prepare_dataset
from src.feature_selection import select_features, get_feature_set_information
from src.scaling import preprocess_features, get_preprocessing_scenarios
from src.clustering import run_kmeans, get_cluster_sizes
from src.kmedoids_model import run_kmedoids
from sklearn.metrics import silhouette_score, davies_bouldin_score
from src.evaluation import evaluate_clustering
from src.cluster_profiling import (
    create_clustered_dataset, get_cluster_distribution, get_cluster_profile
)
from src.visualization import load_experiment_results
from src.export import dataframe_to_csv_bytes, create_excel_export

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "Bank_Personal_Loan_Modelling.csv"
RESULTS_PATH = ROOT / "results" / "experiments" / "experiment_results.csv"

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Design system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#17243A; --muted:#6B778C; --line:#E7EBF1; --orange:#E87524; --orange-soft:#FFF3E9; --navy:#17243A; --canvas:#F6F8FB; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:var(--canvas); }
[data-testid="stHeader"] { background:rgba(246,248,251,.92); }
.block-container { padding-top:1.65rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:var(--ink); }
h1 { font-size:2rem!important; font-weight:800!important; }
h2 { font-size:1.45rem!important; font-weight:800!important; }
h3 { font-size:1.08rem!important; font-weight:750!important; }
p,li { color:#46546A; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.38rem .45rem; border-radius:9px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#F5F7FA; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:15px 17px; border-radius:13px; box-shadow:0 2px 8px rgba(25,39,62,.025); }
[data-testid="stMetricLabel"] { color:#748096; font-size:.78rem; font-weight:600; }
[data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:800; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px; border-color:var(--line); background:#fff; }
.stButton > button, .stDownloadButton > button { border-radius:9px; font-weight:700; min-height:2.55rem; }
.stButton > button[kind="primary"] { background:var(--orange); border-color:var(--orange); }
.stButton > button[kind="primary"]:hover { background:#D96518; border-color:#D96518; }
.stDownloadButton > button { background:#fff; border:1px solid #F0A16B; color:#B95614; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
hr { border-color:var(--line); }
.eyebrow { color:var(--orange); text-transform:uppercase; letter-spacing:.13em; font-size:.68rem; font-weight:800; margin-bottom:.35rem; }
.page-subtitle { color:var(--muted); margin-top:-.65rem; margin-bottom:1.15rem; font-size:.93rem; }
.hero { background:linear-gradient(115deg,#17243A 0%,#263C5A 100%); padding:25px 28px; border-radius:17px; color:#fff; margin-bottom:18px; }
.hero h2 { color:#fff!important; margin:0 0 5px 0; }
.hero p { color:#D8E0EC; margin:0; }
.info-card { background:#fff; border:1px solid var(--line); border-radius:13px; padding:16px 18px; height:100%; }
.info-card h4 { margin:0 0 7px 0; font-size:.94rem; }
.info-card p { margin:0; font-size:.84rem; line-height:1.55; }
.step-pill { display:inline-block; border:1px solid #F4C7A8; color:#B95614; background:var(--orange-soft); padding:4px 9px; border-radius:30px; font-size:.72rem; font-weight:700; }
.small-muted { color:var(--muted); font-size:.8rem; }
.footer { border-top:1px solid var(--line); margin-top:2rem; padding-top:1rem; color:#8993A3; font-size:.75rem; }
</style>
""", unsafe_allow_html=True)

# ---------- State and helpers ----------
DEFAULTS = {
    "dataset": None, "validation": None, "dataset_name": None,
    "selected_feature_set": "FS1", "selected_preprocessing": "P1",
    "processed_features": None, "preprocessing_completed": False,
    "clustering_model": None, "cluster_labels": None,
    "clustered_dataset": None, "clustering_metrics": None,
    "cluster_sizes": None, "clustering_config": None, "dataset_fingerprint": None,
    "clustering_model_name": None,
    "active_model_choice": "K-Means", "active_k_choice": 3, "active_seed_choice": 0,
    "cluster_anchor_indices": None, "cluster_projection": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

def clear_downstream():
    for key in ["processed_features", "preprocessing_completed", "clustering_model",
                "cluster_labels", "clustered_dataset", "clustering_metrics",
                "cluster_sizes", "clustering_config", "clustering_model_name", "cluster_anchor_indices", "cluster_projection"]:
        st.session_state[key] = DEFAULTS[key]

def set_dataset(raw, name, fingerprint=None):
    report = validate_dataset(raw)
    if not report.get("is_valid"):
        st.session_state.dataset = None
        st.session_state.validation = report
        st.session_state.dataset_name = name
        clear_downstream()
        return False
    st.session_state.dataset = prepare_dataset(raw)
    st.session_state.validation = report
    st.session_state.dataset_name = name
    st.session_state.dataset_fingerprint = fingerprint or name
    clear_downstream()
    return True

def section_title(title, description=None):
    st.markdown(f"## {title}")
    if description:
        st.markdown(f'<div class="page-subtitle">{description}</div>', unsafe_allow_html=True)

def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def show_validation(report):
    if not report:
        return
    for item in report.get("information", []) or []:
        st.info(item)
    for item in report.get("warnings", []) or []:
        st.warning(item)

def show_empty_state(message, next_step="Unggah dataset melalui panel di sebelah kiri untuk melanjutkan."):
    st.info(f"**Belum tersedia.** {message}\n\n{next_step}")

def metric_cards(items):
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help=help_text)

def persist_model_choice():
    st.session_state["active_model_choice"] = st.session_state.get("clustering_model_choice", "K-Means")

def persist_k_choice():
    st.session_state["active_k_choice"] = int(st.session_state.get("clustering_k", 3))

def persist_seed_choice():
    st.session_state["active_seed_choice"] = int(st.session_state.get("clustering_seed", 0))

def get_projection_data(X, labels, model_name, model, medoid_indices=None, max_points=2500):
    from sklearn.decomposition import PCA
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[0] != len(labels) or values.shape[1] < 2:
        raise ValueError("PCA membutuhkan minimal dua fitur dan jumlah baris yang sesuai dengan label.")
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(values)
    full = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": np.asarray(labels).astype(str)})
    if len(full) > max_points:
        rng = np.random.default_rng(17)
        chosen = []
        labels_array = np.asarray(labels)
        for cluster_id in np.unique(labels_array):
            members = np.flatnonzero(labels_array == cluster_id)
            quota = max(1, int(round(max_points * len(members) / len(full))))
            chosen.extend(rng.choice(members, size=min(quota, len(members)), replace=False).tolist())
        if len(chosen) > max_points:
            chosen = rng.choice(chosen, size=max_points, replace=False).tolist()
        full = full.iloc[sorted(chosen)]
    if model_name == "K-Means":
        anchors = pca.transform(np.asarray(model.cluster_centers_, dtype=float))
        anchor_labels = [str(i) for i in range(len(anchors))]
        anchor_type = "Centroid"
    else:
        if not medoid_indices:
            raise ValueError("Indeks medoid tidak tersedia.")
        anchors = pca.transform(values[np.asarray(medoid_indices, dtype=int)])
        anchor_labels = [str(x) for x in sorted(np.unique(labels))]
        anchor_type = "Medoid"
    anchor_df = pd.DataFrame(anchors, columns=["PC1", "PC2"])
    anchor_df["Cluster"] = anchor_labels
    anchor_df["Jenis"] = anchor_type
    return full, anchor_df, float(pca.explained_variance_ratio_.sum())

def describe_skewness(value):
    """Interpretasi ringkas koefisien skewness secara deskriptif."""
    if not np.isfinite(value):
        return "Distribusi belum dapat dinilai."
    if value > 0.5:
        return "Distribusi menceng ke kanan; sebagian nilai tinggi membentuk ekor distribusi."
    if value < -0.5:
        return "Distribusi menceng ke kiri; sebagian nilai rendah membentuk ekor distribusi."
    return "Distribusi relatif simetris."


def make_distribution_figure(series, column_name):
    """Histogram dan kurva kepadatan untuk satu variabel numerik."""
    from scipy.stats import gaussian_kde

    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("Tidak ada nilai numerik yang dapat divisualisasikan.")
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=values, nbinsx=30, histnorm="probability density",
        name="Frekuensi relatif", marker_color="#E87524", opacity=0.62,
    ))
    if values.size > 1 and np.nanstd(values) > 0:
        sample = values if values.size <= 5000 else values[np.linspace(0, values.size - 1, 5000, dtype=int)]
        try:
            kde = gaussian_kde(sample)
            x_grid = np.linspace(float(np.min(values)), float(np.max(values)), 250)
            fig.add_trace(go.Scatter(
                x=x_grid, y=kde(x_grid), mode="lines", name="Kurva kepadatan",
                line=dict(color="#253B5A", width=2.5),
            ))
        except (ValueError, np.linalg.LinAlgError):
            pass
    fig.update_layout(
        title=dict(text=f"Distribusi {column_name}", x=0.02),
        xaxis_title=column_name, yaxis_title="Kepadatan probabilitas",
        barmode="overlay", height=390, margin=dict(l=12, r=12, t=55, b=12),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def find_medoid_indices(labels, distance_matrix, model_result=None):
    labels = np.asarray(labels)
    cluster_ids = sorted(np.unique(labels))
    # Gunakan indeks medoid yang dikembalikan FasterPAM bila tersedia.
    selected = None
    if model_result is not None:
        selected = getattr(model_result, "medoids", None)
        if selected is None:
            selected = getattr(model_result, "medoid_indices", None)
    if selected is not None:
        selected = np.asarray(selected, dtype=int).reshape(-1)
        if len(selected) == len(cluster_ids) and np.all((selected >= 0) & (selected < len(labels))):
            return selected.tolist()
    # Fallback: medoid aktual untuk setiap partisi, yaitu observasi
    # dengan total jarak intra-cluster minimum.
    indices = []
    for cluster_id in cluster_ids:
        members = np.flatnonzero(labels == cluster_id)
        intra = distance_matrix[np.ix_(members, members)]
        indices.append(int(members[np.argmin(intra.sum(axis=1))]))
    return indices

def interpretation_for_metrics(metrics):
    sil = metrics.get("silhouette_score")
    dbi = metrics.get("davies_bouldin_index")
    notes = []
    if sil is not None:
        if sil >= 0.5:
            notes.append("Silhouette menunjukkan pemisahan cluster relatif kuat.")
        elif sil >= 0.25:
            notes.append("Silhouette menunjukkan struktur cluster cukup terlihat, meskipun sebagian kelompok masih berdekatan.")
        elif sil >= 0:
            notes.append("Silhouette menunjukkan pemisahan cluster masih lemah.")
        else:
            notes.append("Silhouette negatif menunjukkan sebagian anggota lebih dekat dengan cluster lain.")
    if dbi is not None:
        notes.append("Davies-Bouldin yang lebih rendah menunjukkan cluster cenderung lebih kompak dan terpisah.")
    return " ".join(notes)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<div class="eyebrow">Kelompok 4 · Sains Data</div>', unsafe_allow_html=True)
    st.markdown("### ◈ Customer Segmentation")
    st.caption("Bank Customer Analysis")
    st.divider()
    pages = [
        "Dashboard", "Data & EDA", "Preprocessing",
        "Clustering", "Evaluation", "Cluster Profiling", "Export"
    ]
    page = st.radio("WORKSPACE", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("**Dataset aktif**")
    uploaded = st.file_uploader(
        "Unggah dataset nasabah (CSV)", type=["csv"],
        help="Dataset harus memiliki struktur kolom Bank Personal Loan Modelling."
    )
    if uploaded is not None:
        try:
            uploaded.seek(0)
            raw = load_dataset(uploaded)
            fingerprint = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.dataset_fingerprint != fingerprint or st.session_state.dataset is None:
                if set_dataset(raw, uploaded.name, fingerprint):
                    st.success("Dataset berhasil divalidasi.")
                else:
                    st.error("Dataset tidak lolos validasi. Periksa pesan di halaman Data & EDA.")
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
    if st.session_state.dataset is None:
        if st.button("Gunakan dataset bawaan", use_container_width=True, type="primary"):
            try:
                raw = load_dataset(DATA_PATH)
                if set_dataset(raw, DATA_PATH.name, "builtin:" + DATA_PATH.name):
                    st.rerun()
            except Exception as exc:
                st.error(f"Dataset bawaan tidak dapat dimuat: {exc}")
    else:
        st.success("Dataset siap dianalisis")
        st.caption(st.session_state.dataset_name or "Dataset")
        st.caption(f"{len(st.session_state.dataset):,} baris · {len(st.session_state.dataset.columns)} kolom")
        if st.button("Reset analisis", use_container_width=True):
            clear_downstream()
            st.rerun()
    st.divider()
    st.caption("Alur: Data → Preprocessing → Clustering → Evaluation → Profiling → Export")

df = st.session_state.dataset
validation = st.session_state.validation

# ---------- Dashboard ----------
if page == "Dashboard":
    page_header("OVERVIEW", "Dashboard", "Ringkasan kondisi dataset dan progres analisis segmentasi nasabah.")
    st.markdown("""
    <div class="hero">
      <div class="eyebrow" style="color:#FFB27D">CUSTOMER ANALYTICS WORKSPACE</div>
      <h2>Ubah data nasabah menjadi insight yang terukur.</h2>
      <p>Eksplorasi karakteristik, uji konfigurasi K-Means, dan pahami profil setiap segmen.</p>
    </div>""", unsafe_allow_html=True)
    if df is None:
        show_empty_state("Belum ada dataset yang dimuat.")
        st.markdown("#### Alur kerja analisis")
        cols = st.columns(4)
        cards = [
            ("01 · Data & EDA", "Periksa struktur, kualitas, dan distribusi data."),
            ("02 · Preprocessing", "Tentukan Feature Set dan skenario scaling."),
            ("03 · Clustering", "Pilih K-Means atau K-Medoids dan tentukan nilai K."),
            ("04 · Insight & Export", "Evaluasi, profilkan cluster, lalu unduh hasil.")
        ]
        for c, (t, d) in zip(cols, cards):
            with c:
                st.markdown(f'<div class="info-card"><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    else:
        metric_cards([
            ("Total nasabah", f"{len(df):,}", None),
            ("Variabel", str(len(df.columns)), None),
            ("Missing values", f"{int(df.isna().sum().sum()):,}", None),
            ("Model terakhir", st.session_state.clustering_model_name or "Belum dijalankan", "Algoritma pada hasil clustering interaktif terakhir")
        ])
        st.write("")
        left, right = st.columns([1.35, 1])
        with left:
            with st.container(border=True):
                section_title("Distribusi usia", "Sebaran umur nasabah pada dataset aktif.")
                if "Age" in df:
                    fig = px.histogram(df, x="Age", nbins=24, color_discrete_sequence=["#E87524"])
                    fig.update_layout(title="Distribusi usia nasabah", height=285, margin=dict(l=10,r=10,t=45,b=10), xaxis_title="Usia (tahun)", yaxis_title="Jumlah nasabah")
                    st.plotly_chart(fig, use_container_width=True)
        with right:
            with st.container(border=True):
                section_title("Kepemilikan produk", "Proporsi nasabah yang memiliki produk bank.")
                product_cols = [c for c in ["Securities Account","CD Account","Online","CreditCard","Personal Loan"] if c in df]
                if product_cols:
                    vals = [float(df[c].mean() * 100) for c in product_cols]
                    fig = px.bar(x=product_cols, y=vals, color=product_cols, text=[f"{v:.1f}%" for v in vals],
                        color_discrete_sequence=["#E87524","#F4A261","#253B5A","#7890A8","#C9D4E2"])
                    fig.update_layout(title="Proporsi kepemilikan produk bank",showlegend=False,height=285,margin=dict(l=5,r=5,t=45,b=5),xaxis_title="Produk",yaxis_title="Proporsi nasabah (%)")
                    st.plotly_chart(fig,use_container_width=True)
                    st.caption("Persentase menunjukkan proporsi nasabah yang memiliki masing-masing produk; satu nasabah dapat memiliki lebih dari satu produk.")
        with st.container(border=True):
            section_title("Pratinjau dataset", "Sepuluh baris pertama dari data yang telah lolos validasi.")
            st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.markdown("#### Status tahapan analisis")
        stages = [
            ("Dataset", "Selesai", True),
            ("Preprocessing", "Selesai" if st.session_state.preprocessing_completed else "Menunggu", st.session_state.preprocessing_completed),
            (st.session_state.clustering_model_name or "Clustering", "Selesai" if st.session_state.clustering_metrics is not None else "Menunggu", st.session_state.clustering_metrics is not None),
            ("Evaluasi eksperimen", "Tersedia" if RESULTS_PATH.exists() else "Belum tersedia", RESULTS_PATH.exists()),
            ("Cluster profiling", "Siap" if st.session_state.clustered_dataset is not None else "Menunggu", st.session_state.clustered_dataset is not None),
            ("Ekspor", "Siap" if st.session_state.clustered_dataset is not None else "Menunggu", st.session_state.clustered_dataset is not None),
        ]
        cols = st.columns(3)
        for i,(name,status,done) in enumerate(stages):
            with cols[i%3]:
                st.markdown(f'<div class="info-card"><span class="step-pill">{"✓" if done else "○"} {status}</span><h4 style="margin-top:10px">{name}</h4></div>',unsafe_allow_html=True)
        show_validation(validation)

# ---------- Data & EDA ----------
elif page == "Data & EDA":
    page_header("01 · DATA UNDERSTANDING", "Data & Exploratory Data Analysis", "Kenali struktur, kelengkapan, dan pola awal sebelum membentuk cluster.")
    if df is None:
        show_empty_state("Dataset perlu dimuat sebelum eksplorasi.")
    else:
        metric_cards([
            ("Jumlah baris", f"{len(df):,}", None),
            ("Jumlah kolom", str(df.shape[1]), None),
            ("Missing values", f"{int(df.isna().sum().sum()):,}", None),
            ("Duplikasi baris", f"{int(df.duplicated().sum()):,}", None)
        ])
        tabs = st.tabs(["Ringkasan", "Distribusi", "Korelasi", "Audit domain & outlier", "Data mentah"])
        with tabs[0]:
            section_title("Struktur variabel", "Tipe data, kelengkapan, dan jumlah nilai unik setiap kolom.")
            structure = pd.DataFrame({
                "Nama kolom": df.columns,
                "Tipe data": df.dtypes.astype(str).values,
                "Missing": df.isna().sum().values,
                "Nilai unik": df.nunique(dropna=False).values
            })
            st.dataframe(structure,use_container_width=True,hide_index=True)
            st.caption("Missing menunjukkan jumlah nilai kosong; Nilai unik menghitung banyaknya nilai berbeda pada kolom.")
            section_title("Statistik deskriptif", "Ringkasan numerik dan kategori dari dataset aktif.")
            st.dataframe(df.describe(include="all").T,use_container_width=True)
            st.caption("Untuk kolom numerik, tabel memuat rata-rata, simpangan baku, minimum, kuartil, median, dan maksimum.")
            show_validation(validation)
        with tabs[1]:
            numeric = [c for c in df.select_dtypes(include=np.number).columns if c not in ["ID", "ZIP Code"]]
            if numeric:
                selected = st.selectbox("Variabel numerik", numeric, key="eda_distribution_feature")
                values = pd.to_numeric(df[selected], errors="coerce").dropna()
                skew_value = float(values.skew()) if len(values) > 2 else float("nan")
                q1, q3 = values.quantile([0.25, 0.75])
                iqr = q3 - q1
                outlier_count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
                m1, m2, m3 = st.columns(3)
                m1.metric("Skewness", f"{skew_value:.3f}" if np.isfinite(skew_value) else "—")
                m2.metric("Median", f"{values.median():,.2f}")
                m3.metric("Kandidat outlier (IQR)", f"{outlier_count:,}", help="Jumlah nilai di luar batas 1,5 × IQR; bukan berarti otomatis harus dihapus.")
                st.caption(describe_skewness(skew_value))
                fig = make_distribution_figure(values, selected)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown(f"#### Box plot {selected}")
                box = go.Figure(go.Box(y=values, name=selected, boxpoints="outliers", marker_color="#E87524", line_color="#253B5A"))
                box.update_layout(title=f"Sebaran dan nilai ekstrem {selected}", yaxis_title=selected, height=300, margin=dict(l=12, r=12, t=50, b=12), showlegend=False)
                st.plotly_chart(box, use_container_width=True)
            if "Education" in df:
                counts = df["Education"].value_counts().sort_index().rename_axis("Education").reset_index(name="Jumlah nasabah")
                st.markdown("#### Jumlah nasabah menurut tingkat pendidikan")
                fig_education = px.bar(counts, x="Education", y="Jumlah nasabah", text="Jumlah nasabah", color_discrete_sequence=["#253B5A"])
                fig_education.update_layout(title="Distribusi tingkat pendidikan nasabah", xaxis_title="Tingkat pendidikan", yaxis_title="Jumlah nasabah", height=300, margin=dict(l=12, r=12, t=50, b=12))
                st.plotly_chart(fig_education, use_container_width=True)
            if not numeric:
                st.info("Tidak ada variabel numerik untuk ditampilkan.")
        with tabs[2]:
            corr_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in ["ID", "ZIP Code"]]
            corr = df[corr_cols].corr()
            st.markdown("#### Matriks korelasi Pearson")
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(title="Korelasi antarvariabel numerik", height=570, margin=dict(l=10, r=10, t=55, b=10), coloraxis_colorbar_title="Korelasi")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Nilai mendekati 1 menunjukkan hubungan linear positif, mendekati −1 negatif, dan mendekati 0 hubungan linear yang lemah.")
        with tabs[3]:
            st.markdown("#### Pemeriksaan nilai domain")
            st.caption("Audit ini menandai nilai yang perlu ditinjau. Tidak ada baris atau outlier yang dihapus otomatis.")
            domain_rows = []
            for col in ["Income", "CCAvg", "Mortgage"]:
                if col in df.columns:
                    values = pd.to_numeric(df[col], errors="coerce")
                    domain_rows.append({"Variabel": col, "Nilai negatif": int((values < 0).sum()), "Nilai nol": int((values == 0).sum()), "Nilai positif": int((values > 0).sum()), "Missing/non-numerik": int(values.isna().sum())})
            if domain_rows:
                st.dataframe(pd.DataFrame(domain_rows), use_container_width=True, hide_index=True)
                st.caption("Income, CCAvg, dan Mortgage merupakan fitur finansial. Nilai negatif tidak sesuai domain dan ditolak pada preprocessing. Nilai nol tetap dipertahankan sebagai kondisi yang mungkin valid.")
            if "Experience" in df.columns:
                exp = pd.to_numeric(df["Experience"], errors="coerce")
                st.metric("Experience negatif", f"{int((exp < 0).sum()):,}")
                st.caption("Experience tidak digunakan pada FS1–FS4. Nilai negatif ditampilkan sebagai temuan kualitas data, bukan otomatis diubah.")
            if "ZIP Code" in df.columns:
                zip_values = pd.to_numeric(df["ZIP Code"], errors="coerce")
                st.markdown("#### Audit ZIP Code")
                z1, z2, z3 = st.columns(3)
                z1.metric("ZIP unik", f"{zip_values.nunique():,}")
                z2.metric("ZIP kosong/tidak numerik", f"{int(zip_values.isna().sum()):,}")
                z3.metric("ZIP di luar rentang", f"{int((zip_values.notna() & ((zip_values < 0) | (zip_values > 99999))).sum()):,}")
                st.caption("ZIP Code diperlakukan sebagai atribut geografis/identifikasi dan tidak dimasukkan ke feature set clustering.")
            st.markdown("#### Ringkasan kandidat outlier dengan metode IQR")
            outlier_rows = []
            for col in df.select_dtypes(include=np.number).columns:
                if col in ["ID", "ZIP Code"]:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if vals.empty:
                    continue
                q1, median, q3 = vals.quantile([.25, .5, .75])
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                count = int(((vals < lower) | (vals > upper)).sum()) if iqr > 0 else 0
                outlier_rows.append({"Variabel": col, "Q1": q1, "Median": median, "Q3": q3, "Batas bawah": lower, "Batas atas": upper, "Kandidat outlier": count, "Persentase (%)": count / len(vals) * 100})
            if outlier_rows:
                st.dataframe(pd.DataFrame(outlier_rows).round(3), use_container_width=True, hide_index=True)
                st.download_button("Unduh audit IQR (CSV)", data=dataframe_to_csv_bytes(pd.DataFrame(outlier_rows)), file_name="audit_outlier_iqr.csv", mime="text/csv")
            st.info("Kandidat outlier berdasarkan batas 1,5 × IQR bukan bukti kesalahan data. Pertimbangkan konteks bisnis dan distribusi sebelum menentukan perlakuan. Proyek ini tidak melakukan penghapusan outlier otomatis.")
        with tabs[4]:
            st.markdown("#### Seluruh baris dataset")
            st.dataframe(df,use_container_width=True,height=520,hide_index=True)
            st.download_button("Unduh dataset aktif (CSV)",data=dataframe_to_csv_bytes(df),file_name="dataset_aktif.csv",mime="text/csv")

# ---------- Preprocessing / feature selection ----------
elif page == "Preprocessing":
    page_header("02 · FEATURE ENGINEERING", "Preprocessing & Feature Selection", "Pilih variabel dan metode transformasi untuk analisis cluster.")
    if df is None:
        show_empty_state("Muat dataset terlebih dahulu.")
    else:
        fs_col, p_col = st.columns([1,1])
        with fs_col:
            fs = st.selectbox("Feature Set",["FS1","FS2","FS3","FS4"],index=["FS1","FS2","FS3","FS4"].index(st.session_state.selected_feature_set))
        with p_col:
            scenarios=get_preprocessing_scenarios()
            p = st.selectbox("Skenario preprocessing",list(scenarios),index=list(scenarios).index(st.session_state.selected_preprocessing))
        info=get_feature_set_information(fs)
        scenario=scenarios[p]
        features=select_features(df,fs)
        st.markdown("#### Konfigurasi terpilih")
        c1,c2,c3=st.columns(3)
        c1.metric("Feature Set",fs)
        c2.metric("Jumlah fitur",str(len(info["features"])))
        c3.metric("Metode scaling",scenario["scaler"])
        with st.container(border=True):
            st.markdown(f"**{info['name']}**")
            st.caption("Variabel yang menjadi masukan clustering:")
            chips=" ".join([f'<span class="step-pill">{x}</span>' for x in features.columns])
            st.markdown(chips,unsafe_allow_html=True)
            st.markdown(f"**Transformasi:** {scenario['transformation']}  ·  **Scaler:** {scenario['scaler']}")
        with st.expander("Keterangan fitur dan transformasi", expanded=False):
            a,b=st.columns(2)
            with a:
                st.markdown("**Feature Selection**")
                st.write("Kelompok fitur menentukan variabel yang digunakan untuk membentuk cluster.")
                st.write("ID, ZIP Code, dan Personal Loan tidak disertakan dalam pembentukan cluster.")
            with b:
                st.markdown("**Preprocessing**")
                descriptions={
                    "P1":"StandardScaler menstandarkan fitur numerik menggunakan rata-rata dan simpangan baku.",
                    "P2":"RobustScaler melakukan scaling dengan statistik median dan rentang antarkuartil sehingga lebih tahan terhadap nilai ekstrem.",
                    "P3":"Log1p diterapkan pada Income, CCAvg, dan Mortgage sebelum StandardScaler."
                }
                st.write(descriptions[p])
        with st.expander("Daftar fitur dalam konfigurasi"):
            st.dataframe(pd.DataFrame({"Fitur":features.columns}),use_container_width=True,hide_index=True)
        
        if st.button("Terapkan konfigurasi preprocessing",type="primary",use_container_width=True):
            try:
                processed,scaler=preprocess_features(features,p)
                st.session_state.selected_feature_set=fs
                st.session_state.selected_preprocessing=p
                st.session_state.processed_features=processed
                st.session_state.preprocessing_completed=True
                # Hasil model lama tidak valid setelah konfigurasi berubah.
                for key in ["clustering_model","cluster_labels","clustered_dataset","clustering_metrics","cluster_sizes","clustering_config","clustering_model_name"]:
                    st.session_state[key]=None
                st.success("Preprocessing berhasil diterapkan.")
            except Exception as exc:
                st.error(f"Preprocessing gagal: {exc}")
        if st.session_state.preprocessing_completed and st.session_state.processed_features is not None:
            st.divider()
            section_title("Hasil preprocessing")
            processed=st.session_state.processed_features
            metric_cards([("Baris",f"{processed.shape[0]:,}",None),("Fitur",str(processed.shape[1]),None),("Missing values",str(int(processed.isna().sum().sum())),None)])
            st.markdown("#### Pratinjau data setelah transformasi")
            st.dataframe(processed.head(12),use_container_width=True,hide_index=True)
            st.download_button("Unduh hasil preprocessing (CSV)",data=dataframe_to_csv_bytes(processed),file_name="hasil_preprocessing.csv",mime="text/csv")

# ---------- Clustering ----------
elif page == "Clustering":
    page_header("03 · MODELING", "Clustering", "Pilih algoritma K-Means atau K-Medoids, lalu tentukan konfigurasi segmentasi nasabah.")
    if df is None:
        show_empty_state("Muat dataset terlebih dahulu.")
    elif not st.session_state.preprocessing_completed:
        show_empty_state("Tahap preprocessing belum selesai.", "Buka halaman Preprocessing, pilih Feature Set dan skenario, lalu terapkan konfigurasi.")
    else:
        cfg1, cfg2 = st.columns(2)
        cfg1.metric("Feature Set", st.session_state.selected_feature_set)
        cfg2.metric("Preprocessing", st.session_state.selected_preprocessing)

        with st.container(border=True):
            section_title("Parameter model")
            if "clustering_model_choice" not in st.session_state:
                st.session_state["clustering_model_choice"] = st.session_state["active_model_choice"]
            if "clustering_k" not in st.session_state:
                st.session_state["clustering_k"] = st.session_state["active_k_choice"]
            if "clustering_seed" not in st.session_state:
                st.session_state["clustering_seed"] = st.session_state["active_seed_choice"]
            model_choice = st.selectbox(
                "Pilih algoritma clustering", ["K-Means", "K-Medoids"],
                key="clustering_model_choice", on_change=persist_model_choice,
                help="K-Means menggunakan centroid, sedangkan K-Medoids menggunakan medoid berupa observasi aktual.",
            )
            c1, c2 = st.columns(2)
            k = c1.selectbox("Jumlah cluster (K)", list(range(2, 11)),
                key="clustering_k", on_change=persist_k_choice)
            seed = c2.selectbox("Random state", list(range(10)),
                key="clustering_seed", on_change=persist_seed_choice)
            run = st.button(f"Jalankan {model_choice}", type="primary", use_container_width=True)

        current_config = st.session_state.clustering_config
        if current_config and current_config.get("model") != model_choice:
            st.caption("Jalankan algoritma yang dipilih untuk memperbarui hasil clustering.")

        if run:
            try:
                with st.spinner(f"Menjalankan {model_choice} dan menghitung metrik evaluasi..."):
                    X = st.session_state.processed_features
                    if model_choice == "K-Means":
                        model, labels = run_kmeans(X, n_clusters=int(k), random_state=int(seed))
                        metrics = evaluate_clustering(X, labels, model=model)
                    else:
                        model, labels, distances = run_kmedoids(X, n_clusters=int(k), random_state=int(seed))
                        medoid_indices = find_medoid_indices(labels, distances, model_result=model)
                        metrics = {
                            "inertia": None,
                            "silhouette_score": float(silhouette_score(distances, labels, metric="precomputed")),
                            "davies_bouldin_index": float(davies_bouldin_score(np.asarray(X, dtype=float), labels)),
                            "n_clusters": int(len(np.unique(labels))),
                            "n_samples": int(len(labels)),
                        }
                    if model_choice == "K-Means":
                        medoid_indices = None
                    sizes = get_cluster_sizes(labels)
                    clustered = create_clustered_dataset(df, labels)
                    projection, anchors, explained = get_projection_data(
                        X, labels, model_choice, model, medoid_indices
                    )

                st.session_state.clustering_model = model
                st.session_state.clustering_model_name = model_choice
                st.session_state.cluster_labels = labels
                st.session_state.clustered_dataset = clustered
                st.session_state.clustering_metrics = metrics
                st.session_state.cluster_sizes = sizes
                st.session_state.cluster_anchor_indices = medoid_indices
                st.session_state.cluster_projection = {
                    "points": projection, "anchors": anchors,
                    "explained_variance": explained,
                }
                st.session_state.active_model_choice = model_choice
                st.session_state.active_k_choice = int(k)
                st.session_state.active_seed_choice = int(seed)
                st.session_state.clustering_config = {
                    "model": model_choice,
                    "feature_set": st.session_state.selected_feature_set,
                    "preprocessing": st.session_state.selected_preprocessing,
                    "n_clusters": int(k),
                    "random_state": int(seed),
                }
                st.success(f"{model_choice} selesai dijalankan.")
            except Exception as exc:
                st.error(f"{model_choice} gagal dijalankan: {exc}")

        config = st.session_state.clustering_config
        result_matches_choice = bool(
            config
            and config.get("model") == model_choice
            and config.get("n_clusters") == int(k)
            and config.get("random_state") == int(seed)
            and config.get("feature_set") == st.session_state.selected_feature_set
            and config.get("preprocessing") == st.session_state.selected_preprocessing
        )
        if config and not result_matches_choice:
            st.caption("Hasil belum sesuai dengan konfigurasi terpilih. Jalankan clustering kembali.")
        if st.session_state.clustering_metrics is not None and result_matches_choice:
            metrics = st.session_state.clustering_metrics
            st.divider()
            section_title(f"Hasil {model_choice}")
            metric_items = []
            if model_choice == "K-Means":
                metric_items.append(("Inertia", f"{metrics['inertia']:,.3f}", "Jumlah kuadrat jarak ke centroid; digunakan untuk K-Means."))
            metric_items.extend([
                ("Silhouette Score", f"{metrics['silhouette_score']:.4f}", "Lebih tinggi umumnya menunjukkan cluster lebih kompak dan terpisah."),
                ("Davies-Bouldin Index", f"{metrics['davies_bouldin_index']:.4f}", "Lebih rendah umumnya lebih baik."),
            ])
            metric_cards(metric_items)
            st.caption(interpretation_for_metrics(metrics))
            st.caption(f"Konfigurasi: {config['model']} · {config['feature_set']} · {config['preprocessing']} · K={config['n_clusters']} · seed={config['random_state']}")
            dist = get_cluster_distribution(st.session_state.clustered_dataset).reset_index()
            dist.columns = ["Cluster", "Jumlah Nasabah", "Persentase (%)"]
            a, b = st.columns([1, 1])
            with a:
                st.markdown("#### Jumlah dan proporsi anggota cluster")
                st.dataframe(dist, use_container_width=True, hide_index=True)
            with b:
                st.markdown("#### Komposisi cluster")
                fig = px.pie(dist, names="Cluster", values="Jumlah Nasabah", hole=.55, color_discrete_sequence=["#E87524", "#253B5A", "#F4A261", "#7890A8", "#C9D4E2"])
                fig.update_layout(title="Proporsi nasabah pada setiap cluster", height=300, margin=dict(l=5, r=5, t=45, b=5))
                st.plotly_chart(fig, use_container_width=True)
            projection_data = st.session_state.get("cluster_projection")
            if projection_data:
                st.markdown("#### Proyeksi dua dimensi hasil clustering")
                st.caption(
                    f"Dua komponen PCA menjelaskan {projection_data['explained_variance']*100:.1f}% variasi data. "
                    "Lingkaran menunjukkan sampel nasabah, sedangkan tanda X menunjukkan centroid atau medoid. "
                    "Maksimal 2.500 sampel ditampilkan agar grafik tetap responsif."
                )
                points = projection_data["points"]
                anchors = projection_data["anchors"]
                fig = px.scatter(points, x="PC1", y="PC2", color="Cluster", opacity=0.58,
                    color_discrete_sequence=["#E87524","#253B5A","#F4A261","#7890A8","#C9D4E2"])
                fig.update_traces(marker=dict(size=5, symbol="circle"))
                fig.add_trace(go.Scatter(
                    x=anchors["PC1"], y=anchors["PC2"], mode="markers+text",
                    text=anchors["Cluster"], textposition="top center",
                    name="Centroid" if model_choice == "K-Means" else "Medoid",
                    marker=dict(symbol="x", size=17, color="#111827", line=dict(width=2))
                ))
                fig.update_layout(height=450, margin=dict(l=10,r=10,t=15,b=10),
                    xaxis_title="Komponen Utama 1 (PC1)", yaxis_title="Komponen Utama 2 (PC2)")
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Pratinjau dataset dengan label cluster")
            st.caption("Kolom Cluster menunjukkan kelompok yang diberikan oleh algoritma pada setiap nasabah.")
            st.dataframe(st.session_state.clustered_dataset.head(20), use_container_width=True, hide_index=True)

# ---------- Evaluation ----------
elif page == "Evaluation":
    page_header("04 · MODEL EVALUATION", "Evaluation", "Bandingkan kualitas cluster berdasarkan metrik evaluasi dan konfigurasi eksperimen.")
    if not RESULTS_PATH.exists():
        show_empty_state("File experiment_results.csv tidak ditemukan.","Pastikan eksperimen utama telah dijalankan dan hasil CSV tersedia di results/experiments/.")
    else:
        try:
            results=load_experiment_results(RESULTS_PATH)
            section_title("Hasil eksperimen K-Means", f"{len(results):,} percobaan")
            metric_cards([("Total eksperimen",f"{len(results):,}",None),("Feature Set",str(results.feature_set.nunique()),None),("Preprocessing",str(results.preprocessing.nunique()),None),("Rentang K",f"{results.n_clusters.min()}–{results.n_clusters.max()}",None)])
            with st.expander("Panduan membaca metrik",expanded=False):
                a,b,c=st.columns(3)
                a.markdown("**Inertia**"); a.write("Jumlah kuadrat jarak data ke centroid. Digunakan untuk membaca penurunan inertia pada Elbow.")
                b.markdown("**Silhouette**"); b.write("Menilai kekompakan dan pemisahan cluster. Nilai lebih tinggi lebih baik.")
                c.markdown("**Davies-Bouldin**"); c.write("Menilai kemiripan antarcluster. Nilai lebih rendah lebih baik.")
            fs=st.selectbox("Feature Set",["FS1","FS2","FS3","FS4"],key="eval_fs")
            prep=st.selectbox("Preprocessing",["P1","P2","P3"],key="eval_p")
            filtered=results[(results.feature_set==fs)&(results.preprocessing==prep)]
            if filtered.empty:
                st.warning("Tidak ada hasil untuk kombinasi ini.")
            else:
                grouped=filtered.groupby("n_clusters",as_index=False).agg(
                    inertia=("inertia","mean"),
                    silhouette_score=("silhouette_score","mean"),
                    davies_bouldin_index=("davies_bouldin_index","mean")
                )
                st.markdown("#### Perubahan metrik terhadap jumlah cluster")
                g1,g2,g3=st.columns(3)
                for col,key,title,color in [
                    (g1,"inertia","Inertia","#E87524"),
                    (g2,"silhouette_score","Silhouette Score","#253B5A"),
                    (g3,"davies_bouldin_index","Davies-Bouldin","#7890A8")
                ]:
                    with col:
                        st.markdown(f"**{title}**")
                        fig=px.line(grouped,x="n_clusters",y=key,markers=True)
                        fig.update_traces(line_color=color,marker_color=color)
                        fig.update_layout(title=f"{title} terhadap jumlah cluster",height=260,margin=dict(l=5,r=5,t=45,b=5),xaxis_title="Jumlah cluster (K)",yaxis_title=title)
                        st.plotly_chart(fig,use_container_width=True)
                st.markdown("#### Rata-rata metrik untuk setiap nilai K")
                st.dataframe(grouped.round(5),use_container_width=True,hide_index=True)
                st.caption("Silhouette lebih tinggi umumnya lebih baik; Davies-Bouldin lebih rendah umumnya lebih baik. Inertia digunakan untuk melihat pola penurunan pada metode Elbow.")
                elbow_path = ROOT / "kontribusi" / "hindi" / "evaluasi" / "elbow_k1_k10.csv"
                if elbow_path.exists():
                    try:
                        elbow_reference = pd.read_csv(elbow_path)
                        # Nama kolom mengikuti artefak kontribusi: fs, pp, k, inertia_mean.
                        elbow_reference = elbow_reference.rename(columns={"fs": "feature_set", "pp": "preprocessing", "k": "n_clusters", "inertia_mean": "inertia"})
                        required_elbow = {"feature_set", "preprocessing", "n_clusters", "inertia"}
                        if required_elbow.issubset(elbow_reference.columns):
                            elbow_subset = elbow_reference[(elbow_reference.feature_set == fs) & (elbow_reference.preprocessing == prep)].copy()
                            if not elbow_subset.empty:
                                elbow_subset = elbow_subset.sort_values("n_clusters")
                                st.markdown("#### Kurva Elbow dengan baseline K=1")
                                elbow_fig = px.line(elbow_subset, x="n_clusters", y="inertia", markers=True)
                                elbow_fig.update_layout(title=f"Elbow {fs} · {prep} (artefak evaluasi K=1–10)", xaxis_title="Jumlah cluster (K)", yaxis_title="Inertia", height=320, margin=dict(l=10,r=10,t=50,b=10))
                                st.plotly_chart(elbow_fig, use_container_width=True)
                                st.caption("Kurva ini memakai artefak elbow_k1_k10.csv agar baseline K=1 terlihat. K=1 tidak ditambahkan ke 1.080 percobaan utama (K=2–10).")
                    except Exception as elbow_error:
                        st.warning(f"Artefak Elbow K=1–10 tidak dapat dibaca: {elbow_error}")
            st.divider()
            st.markdown("#### Perbandingan kelompok fitur")
            kfs=st.selectbox("Jumlah K",list(range(2,11)),index=1,key="eval_kfs")
            comp_fs=results[(results.preprocessing==prep)&(results.n_clusters==kfs)].groupby("feature_set",as_index=False)[["inertia","silhouette_score","davies_bouldin_index"]].mean()
            st.markdown("##### Tabel metrik berdasarkan Feature Set")
            st.dataframe(comp_fs.round(5),use_container_width=True,hide_index=True)
            st.caption("Rata-rata metrik untuk setiap Feature Set pada preprocessing dan K yang dipilih.")
            st.markdown("#### Perbandingan metode preprocessing")
            fs_p=st.selectbox("Feature Set pembanding",["FS1","FS2","FS3","FS4"],key="eval_fs_p")
            comp_p=results[(results.feature_set==fs_p)&(results.n_clusters==kfs)].groupby("preprocessing",as_index=False)[["inertia","silhouette_score","davies_bouldin_index"]].mean()
            st.markdown("##### Tabel metrik berdasarkan preprocessing")
            st.dataframe(comp_p.round(5),use_container_width=True,hide_index=True)
            st.caption("Rata-rata metrik untuk setiap metode preprocessing pada Feature Set dan K yang dipilih.")
            with st.expander("Tampilkan seluruh hasil eksperimen"):
                st.markdown("#### Tabel seluruh hasil eksperimen")
                st.dataframe(results,use_container_width=True,height=500,hide_index=True)
            st.download_button("Unduh seluruh hasil eksperimen (CSV)",data=dataframe_to_csv_bytes(results),file_name="hasil_evaluasi_kmeans.csv",mime="text/csv")

            comparison_path = ROOT / "results" / "perbandingan" / "perbandingan_20_fitting.csv"
            summary_path = ROOT / "results" / "perbandingan" / "ringkasan_perbandingan.csv"
            if comparison_path.exists() and summary_path.exists():
                st.divider()
                section_title("Perbandingan K-Means dan K-Medoids", "Hasil eksperimen pembanding yang tersedia; konfigurasi mengikuti berkas metadata eksperimen.")
                comparison = pd.read_csv(comparison_path)
                summary = pd.read_csv(summary_path, index_col=0)
                st.caption("Konfigurasi pembanding: FS1 · P2 · K=3 · 10 random state untuk setiap algoritma.")
                if not comparison.empty and {"metode", "silhouette", "dbi", "waktu_clustering"}.issubset(comparison.columns):
                    st.markdown("#### Ringkasan hasil per algoritma")
                    st.dataframe(summary.reset_index(names="Metode").round(5), use_container_width=True, hide_index=True)
                    comp_long = comparison.groupby("metode", as_index=False).agg(
                        silhouette_rata=("silhouette", "mean"),
                        dbi_rata=("dbi", "mean"),
                        waktu_rata=("waktu_clustering", "mean"),
                    )
                    st.markdown("#### Rata-rata metrik setiap algoritma")
                    st.dataframe(comp_long.round(5), use_container_width=True, hide_index=True)
                    st.caption("Silhouette dan Davies-Bouldin mengukur kualitas pemisahan cluster; waktu menunjukkan durasi proses clustering.")
                    st.download_button("Unduh hasil perbandingan 20 fitting (CSV)", data=dataframe_to_csv_bytes(comparison), file_name="perbandingan_kmeans_kmedoids.csv", mime="text/csv")
                else:
                    st.warning("Format file perbandingan belum sesuai dengan kolom yang diperlukan.")
            else:
                st.caption("Hasil pembanding K-Means dan K-Medoids belum tersedia.")
        except Exception as exc:
            st.error(f"Hasil evaluasi tidak dapat ditampilkan: {exc}")

# ---------- Cluster profiling ----------
elif page == "Cluster Profiling":
    page_header("05 · INTERPRETATION", "Cluster Profiling", "Pahami karakteristik demografis dan finansial dari hasil K-Means maupun K-Medoids.")
    clustered=st.session_state.clustered_dataset
    if clustered is None:
        show_empty_state("Belum ada hasil clustering.","Jalankan preprocessing dan salah satu model clustering terlebih dahulu.")
    else:
        distribution=get_cluster_distribution(clustered).reset_index()
        distribution.columns=["Cluster","Jumlah Nasabah","Persentase (%)"]
        profiles=get_cluster_profile(clustered)
        metric_cards([("Total nasabah",f"{len(clustered):,}",None),("Jumlah cluster",str(clustered.Cluster.nunique()),None),("Model",st.session_state.clustering_model_name or "Tidak diketahui",None)])
        if st.session_state.clustering_config:
            cfg = st.session_state.clustering_config
            st.caption(f"Hasil dari {cfg.get('model')} · {cfg.get('feature_set')} · {cfg.get('preprocessing')} · K={cfg.get('n_clusters')} · seed={cfg.get('random_state')}.")
        insights = []
        for feature, friendly_name in [("Income", "pendapatan"), ("CCAvg", "rata-rata pengeluaran kartu kredit"), ("Age", "usia")]:
            if feature in profiles["mean"].columns and not profiles["mean"].empty:
                high_cluster = profiles["mean"][feature].idxmax()
                low_cluster = profiles["mean"][feature].idxmin()
                high_value = profiles["mean"].loc[high_cluster, feature]
                low_value = profiles["mean"].loc[low_cluster, feature]
                insights.append(
                    f"Cluster {high_cluster} memiliki {friendly_name} rata-rata tertinggi ({high_value:,.2f}), "
                    f"sedangkan Cluster {low_cluster} terendah ({low_value:,.2f})."
                )
        if insights:
            st.markdown("**Karakteristik utama segmen**")
            st.write(" ".join(insights[:2]))
        left,right=st.columns([1,1])
        with left:
            section_title("Distribusi anggota")
            st.markdown("#### Tabel distribusi anggota cluster")
            st.dataframe(distribution,use_container_width=True,hide_index=True)
            largest = distribution.sort_values("Jumlah Nasabah", ascending=False).iloc[0]
            st.caption(f"Cluster {largest['Cluster']} merupakan kelompok terbesar, mencakup {largest['Persentase (%)']:.2f}% nasabah.")
        with right:
            fig=px.bar(distribution,x="Cluster",y="Jumlah Nasabah",text="Persentase (%)",color="Cluster",color_discrete_sequence=["#E87524","#253B5A","#F4A261","#7890A8"])
            fig.update_layout(title="Jumlah nasabah pada setiap cluster", xaxis_title="Cluster", yaxis_title="Jumlah nasabah")
            fig.update_layout(height=300,showlegend=False,margin=dict(l=5,r=5,t=30,b=5))
            st.plotly_chart(fig,use_container_width=True)
        t1,t2=st.tabs(["Profil rata-rata","Profil median"])
        with t1:
            st.markdown("#### Rata-rata setiap fitur pada tiap cluster")
            st.dataframe(profiles["mean"],use_container_width=True)
            st.caption("Rata-rata menggambarkan nilai tipikal, tetapi dapat berubah karena nilai ekstrem.")
            mean_values = profiles["mean"].astype(float)
            span = mean_values.max(axis=0) - mean_values.min(axis=0)
            normalized = mean_values.subtract(mean_values.min(axis=0), axis=1).divide(span.replace(0, 1), axis=1)
            normalized.loc[:, span[span == 0].index] = 0.5
            fig=px.imshow(normalized.T,aspect="auto",color_continuous_scale="Oranges",zmin=0,zmax=1,text_auto=".2f")
            fig.update_layout(height=430,margin=dict(l=10,r=10,t=15,b=10),
                coloraxis_colorbar_title="Relatif")
            st.plotly_chart(fig,use_container_width=True)
            st.caption("Warna lebih terang menunjukkan rata-rata relatif lebih tinggi untuk fitur yang sama.")
        with t2:
            st.markdown("#### Median setiap fitur pada tiap cluster")
            st.dataframe(profiles["median"],use_container_width=True)
            st.caption("Median adalah nilai tengah dan lebih tahan terhadap nilai ekstrem.")
        cluster_id=st.selectbox("Pilih cluster untuk ditinjau",sorted(clustered.Cluster.unique()))
        selected=clustered[clustered.Cluster==cluster_id]
        st.markdown(f"#### Detail Cluster {cluster_id}")
        st.caption(f"{len(selected):,} nasabah · {len(selected)/len(clustered)*100:.2f}% dari seluruh data")
        st.dataframe(pd.DataFrame({"Fitur":profiles["mean"].columns,"Rata-rata":profiles["mean"].loc[cluster_id].values,"Median":profiles["median"].loc[cluster_id].values}),use_container_width=True,hide_index=True)
        st.caption("Nilai ditampilkan dalam satuan asli dataset.")
        st.download_button("Unduh profil rata-rata (CSV)", data=dataframe_to_csv_bytes(profiles["mean"].reset_index()),
            file_name="profil_rata_rata_cluster.csv", mime="text/csv")

# ---------- Export ----------
elif page == "Export":
    page_header("06 · REPORTING", "Export Results", "Unduh dataset berlabel, metrik, dan laporan hasil segmentasi.")
    clustered=st.session_state.clustered_dataset
    config=st.session_state.clustering_config
    if clustered is None or "Cluster" not in clustered.columns:
        show_empty_state("Belum ada dataset yang memiliki label cluster.","Jalankan K-Means atau K-Medoids terlebih dahulu.")
    else:
        try:
            experiments = pd.read_csv(RESULTS_PATH) if RESULTS_PATH.exists() else pd.DataFrame()
            metric_cards([("Nasabah",f"{len(clustered):,}",None),("Cluster",str(clustered.Cluster.nunique()),None),("Eksperimen batch K-Means",f"{len(experiments):,}" if not experiments.empty else "Tidak tersedia",None)])
            with st.container(border=True):
                st.markdown("#### 01 · Dataset hasil clustering")
                st.write("Dataset asli yang dilengkapi kolom label Cluster.")
                st.download_button("Unduh CSV clustering",data=dataframe_to_csv_bytes(clustered),file_name="dataset_hasil_clustering.csv",mime="text/csv",use_container_width=True)
            with st.container(border=True):
                st.markdown("#### 02 · Hasil evaluasi eksperimen batch")
                st.write("Metrik evaluasi dari setiap percobaan K-Means.")
                if not experiments.empty:
                    st.download_button("Unduh CSV eksperimen",data=dataframe_to_csv_bytes(experiments),file_name="hasil_evaluasi_eksperimen_kmeans.csv",mime="text/csv",use_container_width=True)
                else:
                    st.caption("Hasil eksperimen batch tidak ditemukan; ekspor hasil clustering tetap dapat dilakukan.")
            comparison_path = ROOT / "results" / "perbandingan" / "perbandingan_20_fitting.csv"
            if comparison_path.exists():
                comparison_export = pd.read_csv(comparison_path)
                with st.container(border=True):
                    st.markdown("#### 03 · Perbandingan K-Means dan K-Medoids")
                    st.write("Metrik hasil pengujian K-Means dan K-Medoids.")
                    st.download_button("Unduh CSV perbandingan model", data=dataframe_to_csv_bytes(comparison_export),
                        file_name="perbandingan_kmeans_kmedoids_20_fitting.csv", mime="text/csv", use_container_width=True)
            with st.container(border=True):
                st.markdown("#### 04 · Laporan lengkap")
                st.write("Laporan mencakup dataset berlabel, distribusi cluster, profil rata-rata dan median, serta hasil evaluasi yang tersedia.")
                excel_experiments = experiments if not experiments.empty else pd.DataFrame({"Informasi": ["Hasil eksperimen batch tidak tersedia."]})
                export_config = dict(config or {})
                export_config["model"] = st.session_state.clustering_model_name or export_config.get("model", "Tidak diketahui")
                export_config["jumlah_nasabah"] = len(clustered)
                export_config["jumlah_cluster"] = int(clustered["Cluster"].nunique())
                comparison_path = ROOT / "results" / "perbandingan" / "perbandingan_20_fitting.csv"
                comparison_export = pd.read_csv(comparison_path) if comparison_path.exists() else None
                excel=create_excel_export(
                    clustered_df=clustered,
                    experiment_results_df=excel_experiments,
                    configuration=export_config,
                    comparison_results_df=comparison_export,
                )
                st.download_button("Unduh laporan lengkap (Excel)",data=excel,file_name="laporan_lengkap_clustering.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
        except Exception as exc:
            st.error(f"File ekspor gagal disiapkan: {exc}")

footer_model = st.session_state.clustering_model_name or "K-Means / K-Medoids"
st.markdown(f'<div class="footer">Kelompok 4 · Customer Segmentation Dashboard · {footer_model}</div>', unsafe_allow_html=True)
