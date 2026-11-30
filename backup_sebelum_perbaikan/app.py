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
    page_title="Sajian? | Customer Segmentation",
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
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

def clear_downstream():
    for key in ["processed_features", "preprocessing_completed", "clustering_model",
                "cluster_labels", "clustered_dataset", "clustering_metrics",
                "cluster_sizes", "clustering_config", "clustering_model_name"]:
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
                    fig.update_layout(height=285, margin=dict(l=10,r=10,t=10,b=10), xaxis_title="Usia", yaxis_title="Jumlah nasabah")
                    st.plotly_chart(fig, use_container_width=True)
        with right:
            with st.container(border=True):
                section_title("Kepemilikan produk", "Proporsi nasabah yang memiliki produk bank.")
                product_cols = [c for c in ["Securities Account","CD Account","Online","CreditCard","Personal Loan"] if c in df]
                if product_cols:
                    vals = [int(df[c].sum()) for c in product_cols]
                    fig = px.bar(x=product_cols, y=vals, color=product_cols, color_discrete_sequence=["#E87524","#F4A261","#253B5A","#7890A8","#C9D4E2"])
                    fig.update_layout(showlegend=False,height=285,margin=dict(l=5,r=5,t=10,b=5),xaxis_title="",yaxis_title="Jumlah nasabah")
                    st.plotly_chart(fig,use_container_width=True)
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
        tabs = st.tabs(["Ringkasan", "Distribusi", "Korelasi", "Data mentah"])
        with tabs[0]:
            section_title("Struktur variabel")
            structure = pd.DataFrame({
                "Nama kolom": df.columns,
                "Tipe data": df.dtypes.astype(str).values,
                "Missing": df.isna().sum().values,
                "Nilai unik": df.nunique(dropna=False).values
            })
            st.dataframe(structure,use_container_width=True,hide_index=True)
            section_title("Statistik deskriptif")
            st.dataframe(df.describe(include="all").T,use_container_width=True)
            show_validation(validation)
        with tabs[1]:
            numeric = [c for c in df.select_dtypes(include=np.number).columns if c not in ["ID","ZIP Code"]]
            selected = st.selectbox("Pilih variabel numerik",numeric)
            fig=px.histogram(df,x=selected,nbins=30,marginal="box",color_discrete_sequence=["#E87524"])
            fig.update_layout(height=390,margin=dict(l=10,r=10,t=20,b=10))
            st.plotly_chart(fig,use_container_width=True)
            if "Education" in df:
                counts=df["Education"].value_counts().sort_index().rename_axis("Education").reset_index(name="Jumlah")
                st.bar_chart(counts.set_index("Education"))
        with tabs[2]:
            corr_cols=[c for c in df.select_dtypes(include=np.number).columns if c not in ["ID","ZIP Code"]]
            corr=df[corr_cols].corr()
            fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
            fig.update_layout(height=570,margin=dict(l=10,r=10,t=20,b=10))
            st.plotly_chart(fig,use_container_width=True)
            st.caption("Korelasi digunakan sebagai eksplorasi hubungan linear, bukan sebagai bukti sebab-akibat.")
        with tabs[3]:
            st.dataframe(df,use_container_width=True,height=520,hide_index=True)
            st.download_button("Unduh dataset aktif (CSV)",data=dataframe_to_csv_bytes(df),file_name="dataset_aktif.csv",mime="text/csv")

# ---------- Preprocessing / feature selection ----------
elif page == "Preprocessing":
    page_header("02 · FEATURE ENGINEERING", "Preprocessing & Feature Selection", "Pilih kelompok fitur dan metode scaling sebelum menjalankan K-Means.")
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
            st.caption("Fitur yang digunakan dalam konfigurasi ini:")
            chips=" ".join([f'<span class="step-pill">{x}</span>' for x in features.columns])
            st.markdown(chips,unsafe_allow_html=True)
            st.markdown(f"**Transformasi:** {scenario['transformation']}  ·  **Scaler:** {scenario['scaler']}")
        with st.expander("Memahami Feature Selection dan skenario preprocessing",expanded=True):
            a,b=st.columns(2)
            with a:
                st.markdown("**Feature Selection**")
                st.write("Feature Set menentukan kombinasi variabel yang menjadi masukan model. FS1–FS4 merupakan rancangan kelompok fitur proyek; pemilihan ini tidak melatih model klasifikasi.")
                st.write("ID, ZIP Code, dan Personal Loan tidak digunakan sebagai fitur pembentuk cluster.")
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
        st.info("Data biner tetap dipertahankan sebagai 0/1 sesuai implementasi preprocessing proyek.")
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
                st.success("Preprocessing berhasil diterapkan. Hasil clustering sebelumnya direset karena konfigurasi berubah.")
            except Exception as exc:
                st.error(f"Preprocessing gagal: {exc}")
        if st.session_state.preprocessing_completed and st.session_state.processed_features is not None:
            st.divider()
            section_title("Hasil preprocessing")
            processed=st.session_state.processed_features
            metric_cards([("Baris",f"{processed.shape[0]:,}",None),("Fitur",str(processed.shape[1]),None),("Missing values",str(int(processed.isna().sum().sum())),None)])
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
            model_choice = st.selectbox(
                "Pilih algoritma clustering",
                ["K-Means", "K-Medoids"],
                key="clustering_model_choice",
                help="K-Means menggunakan centroid, sedangkan K-Medoids menggunakan medoid berupa observasi aktual.",
            )
            c1, c2 = st.columns(2)
            k = c1.selectbox("Jumlah cluster (K)", list(range(2, 11)), index=1, key="clustering_k")
            seed = c2.selectbox("Random state", list(range(10)), index=0, key="clustering_seed")
            if model_choice == "K-Means":
                st.caption("Parameter K-Means: init=k-means++, n_init=20, max_iter=300, tol=0.0001, algorithm=lloyd.")
            else:
                st.warning("K-Medoids menghitung matriks jarak Euclidean penuh. Untuk 5.000 data, matriks float64 memerlukan sekitar 200 MB RAM, di luar kebutuhan memori lainnya.")
                st.caption("Parameter K-Medoids: FasterPAM, jarak Euclidean, max_iter=300, satu thread, random state sesuai pilihan.")
            run = st.button(f"Jalankan {model_choice}", type="primary", use_container_width=True)

        current_config = st.session_state.clustering_config
        if current_config and current_config.get("model") != model_choice:
            st.info("Pilihan model berbeda dari hasil yang tersimpan. Jalankan model yang dipilih untuk memperbarui hasil; hasil lama tidak ditampilkan sebagai hasil model baru.")

        if run:
            try:
                with st.spinner(f"Menjalankan {model_choice} dan menghitung metrik evaluasi..."):
                    X = st.session_state.processed_features
                    if model_choice == "K-Means":
                        model, labels = run_kmeans(X, n_clusters=int(k), random_state=int(seed))
                        metrics = evaluate_clustering(X, labels, model=model)
                    else:
                        model, labels, distances = run_kmedoids(X, n_clusters=int(k), random_state=int(seed))
                        metrics = {
                            "inertia": None,
                            "silhouette_score": float(silhouette_score(distances, labels, metric="precomputed")),
                            "davies_bouldin_index": float(davies_bouldin_score(np.asarray(X, dtype=float), labels)),
                            "n_clusters": int(len(np.unique(labels))),
                            "n_samples": int(len(labels)),
                        }
                    sizes = get_cluster_sizes(labels)
                    clustered = create_clustered_dataset(df, labels)

                st.session_state.clustering_model = model
                st.session_state.clustering_model_name = model_choice
                st.session_state.cluster_labels = labels
                st.session_state.clustered_dataset = clustered
                st.session_state.clustering_metrics = metrics
                st.session_state.cluster_sizes = sizes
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
        result_matches_choice = bool(config and config.get("model") == model_choice)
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
            st.caption(f"Konfigurasi: {config['model']} · {config['feature_set']} · {config['preprocessing']} · K={config['n_clusters']} · seed={config['random_state']}")
            dist = get_cluster_distribution(st.session_state.clustered_dataset).reset_index()
            dist.columns = ["Cluster", "Jumlah Nasabah", "Persentase (%)"]
            a, b = st.columns([1, 1])
            with a:
                st.dataframe(dist, use_container_width=True, hide_index=True)
            with b:
                fig = px.pie(dist, names="Cluster", values="Jumlah Nasabah", hole=.55, color_discrete_sequence=["#E87524", "#253B5A", "#F4A261", "#7890A8", "#C9D4E2"])
                fig.update_layout(height=300, margin=dict(l=5, r=5, t=5, b=5))
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Pratinjau label cluster")
            st.dataframe(st.session_state.clustered_dataset.head(20), use_container_width=True, hide_index=True)

# ---------- Evaluation ----------
elif page == "Evaluation":
    page_header("04 · MODEL EVALUATION", "Evaluation", "Evaluasi batch K-Means dan hasil perbandingan K-Means–K-Medoids yang tersimpan.")
    if not RESULTS_PATH.exists():
        show_empty_state("File experiment_results.csv tidak ditemukan.","Pastikan eksperimen utama telah dijalankan dan hasil CSV tersedia di results/experiments/.")
    else:
        st.info("Hasil 1.080 eksperimen pada bagian ini merupakan hasil batch K-Means yang tersimpan di results/experiments/experiment_results.csv. Reset hasil analisis interaktif tidak menghapus eksperimen penelitian tersebut.")
        try:
            results=load_experiment_results(RESULTS_PATH)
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
                st.markdown("#### Performa berdasarkan jumlah cluster")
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
                        fig.update_layout(height=260,margin=dict(l=5,r=5,t=10,b=5),xaxis_title="K",yaxis_title=title)
                        st.plotly_chart(fig,use_container_width=True)
                st.markdown("#### Ringkasan rata-rata 10 random state")
                st.dataframe(grouped.round(5),use_container_width=True,hide_index=True)
            st.divider()
            st.markdown("#### Perbandingan Feature Set")
            kfs=st.selectbox("Jumlah K",list(range(2,11)),index=1,key="eval_kfs")
            comp_fs=results[(results.preprocessing==prep)&(results.n_clusters==kfs)].groupby("feature_set",as_index=False)[["inertia","silhouette_score","davies_bouldin_index"]].mean()
            st.dataframe(comp_fs.round(5),use_container_width=True,hide_index=True)
            st.markdown("#### Perbandingan preprocessing")
            fs_p=st.selectbox("Feature Set pembanding",["FS1","FS2","FS3","FS4"],key="eval_fs_p")
            comp_p=results[(results.feature_set==fs_p)&(results.n_clusters==kfs)].groupby("preprocessing",as_index=False)[["inertia","silhouette_score","davies_bouldin_index"]].mean()
            st.dataframe(comp_p.round(5),use_container_width=True,hide_index=True)
            with st.expander("Tampilkan seluruh hasil eksperimen"):
                st.dataframe(results,use_container_width=True,height=500,hide_index=True)
            st.download_button("Unduh seluruh hasil eksperimen (CSV)",data=dataframe_to_csv_bytes(results),file_name="hasil_evaluasi_kmeans.csv",mime="text/csv")

            comparison_path = ROOT / "results" / "perbandingan" / "perbandingan_20_fitting.csv"
            summary_path = ROOT / "results" / "perbandingan" / "ringkasan_perbandingan.csv"
            if comparison_path.exists() and summary_path.exists():
                st.divider()
                section_title("Perbandingan K-Means dan K-Medoids", "Hasil eksperimen pembanding yang tersedia; konfigurasi mengikuti berkas metadata eksperimen.")
                comparison = pd.read_csv(comparison_path)
                summary = pd.read_csv(summary_path, index_col=0)
                st.caption("Eksperimen pembanding pada branch yang diintegrasikan menggunakan FS1, P2, K=3, dan 10 random state untuk setiap metode. Hasil ini tidak mewakili seluruh kombinasi 1.080 eksperimen.")
                if not comparison.empty and {"metode", "silhouette", "dbi", "waktu_clustering"}.issubset(comparison.columns):
                    st.dataframe(summary.reset_index(names="Metode").round(5), use_container_width=True, hide_index=True)
                    comp_long = comparison.groupby("metode", as_index=False).agg(
                        silhouette_rata=("silhouette", "mean"),
                        dbi_rata=("dbi", "mean"),
                        waktu_rata=("waktu_clustering", "mean"),
                    )
                    st.markdown("#### Rata-rata metrik berdasarkan metode")
                    st.dataframe(comp_long.round(5), use_container_width=True, hide_index=True)
                    st.download_button("Unduh hasil perbandingan 20 fitting (CSV)", data=dataframe_to_csv_bytes(comparison), file_name="perbandingan_kmeans_kmedoids.csv", mime="text/csv")
                else:
                    st.warning("Format file perbandingan belum sesuai dengan kolom yang diperlukan.")
            else:
                st.info("File hasil perbandingan 20 fitting belum tersedia. Jalankan eksperimen pembanding terlebih dahulu jika bagian ini akan digunakan dalam analisis artikel.")
        except Exception as exc:
            st.error(f"Hasil evaluasi tidak dapat ditampilkan: {exc}")

# ---------- Cluster profiling ----------
elif page == "Cluster Profiling":
    page_header("05 · INTERPRETATION", "Cluster Profiling", "Pahami karakteristik demografis dan finansial dari setiap kelompok nasabah.")
    clustered=st.session_state.clustered_dataset
    if clustered is None:
        show_empty_state("Belum ada hasil clustering.","Jalankan preprocessing dan salah satu model clustering terlebih dahulu.")
    else:
        distribution=get_cluster_distribution(clustered).reset_index()
        distribution.columns=["Cluster","Jumlah Nasabah","Persentase (%)"]
        profiles=get_cluster_profile(clustered)
        metric_cards([("Total nasabah",f"{len(clustered):,}",None),("Jumlah cluster",str(clustered.Cluster.nunique()),None),("Fitur profil",str(profiles["mean"].shape[1]),None)])
        left,right=st.columns([1,1])
        with left:
            section_title("Distribusi anggota")
            st.dataframe(distribution,use_container_width=True,hide_index=True)
        with right:
            fig=px.bar(distribution,x="Cluster",y="Jumlah Nasabah",text="Persentase (%)",color="Cluster",color_discrete_sequence=["#E87524","#253B5A","#F4A261","#7890A8"])
            fig.update_layout(height=300,showlegend=False,margin=dict(l=5,r=5,t=10,b=5))
            st.plotly_chart(fig,use_container_width=True)
        t1,t2=st.tabs(["Profil rata-rata","Profil median"])
        with t1:
            st.dataframe(profiles["mean"],use_container_width=True)
            fig=px.imshow(profiles["mean"].T,aspect="auto",color_continuous_scale="Oranges",text_auto=".2f")
            fig.update_layout(height=430,margin=dict(l=10,r=10,t=15,b=10))
            st.plotly_chart(fig,use_container_width=True)
        with t2:
            st.dataframe(profiles["median"],use_container_width=True)
        cluster_id=st.selectbox("Pilih cluster untuk ditinjau",sorted(clustered.Cluster.unique()))
        selected=clustered[clustered.Cluster==cluster_id]
        st.markdown(f"#### Detail Cluster {cluster_id}")
        st.caption(f"{len(selected):,} nasabah · {len(selected)/len(clustered)*100:.2f}% dari seluruh data")
        st.dataframe(pd.DataFrame({"Fitur":profiles["mean"].columns,"Rata-rata":profiles["mean"].loc[cluster_id].values,"Median":profiles["median"].loc[cluster_id].values}),use_container_width=True,hide_index=True)
        st.caption("Profil dihitung dari data asli. ID dan ZIP Code tidak digunakan sebagai fitur pembentuk cluster.")

# ---------- Export ----------
elif page == "Export":
    page_header("06 · REPORTING", "Export Results", "Unduh dataset hasil clustering dan ringkasan eksperimen untuk dokumentasi lanjutan.")
    clustered=st.session_state.clustered_dataset
    config=st.session_state.clustering_config
    if clustered is None or "Cluster" not in clustered.columns:
        show_empty_state("Belum ada dataset yang memiliki label cluster.","Jalankan K-Means atau K-Medoids terlebih dahulu.")
    elif not RESULTS_PATH.exists():
        show_empty_state("File hasil eksperimen belum tersedia.")
    else:
        try:
            experiments=pd.read_csv(RESULTS_PATH)
            metric_cards([("Nasabah",f"{len(clustered):,}",None),("Cluster",str(clustered.Cluster.nunique()),None),("Eksperimen",f"{len(experiments):,}",None)])
            with st.container(border=True):
                st.markdown("#### 01 · Dataset hasil clustering")
                st.write("Dataset asli yang dilengkapi kolom label Cluster.")
                st.download_button("Unduh CSV clustering",data=dataframe_to_csv_bytes(clustered),file_name="dataset_hasil_clustering.csv",mime="text/csv",use_container_width=True)
            with st.container(border=True):
                st.markdown("#### 02 · Hasil evaluasi eksperimen")
                st.write("Seluruh konfigurasi eksperimen beserta nilai metrik evaluasinya.")
                st.download_button("Unduh CSV eksperimen",data=dataframe_to_csv_bytes(experiments),file_name="hasil_evaluasi_eksperimen.csv",mime="text/csv",use_container_width=True)
            with st.container(border=True):
                st.markdown("#### 03 · Laporan lengkap")
                st.write("Satu file Excel yang memuat dataset clustering, distribusi cluster, profil rata-rata, profil median, evaluasi eksperimen, dan konfigurasi.")
                excel=create_excel_export(clustered_df=clustered,experiment_results_df=experiments,configuration=config)
                st.download_button("Unduh laporan lengkap (Excel)",data=excel,file_name="laporan_lengkap_clustering.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
        except Exception as exc:
            st.error(f"File ekspor gagal disiapkan: {exc}")

st.markdown(f'<div class="footer">Kelompok 4 · Customer Segmentation Dashboard · {st.session_state.clustering_model_name or 'K-Means / K-Medoids'}</div>',unsafe_allow_html=True)
