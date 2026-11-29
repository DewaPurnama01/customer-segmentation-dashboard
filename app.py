
"""
Aplikasi Dashboard Segmentasi Nasabah Bank
Menggunakan Algoritma K-Means Clustering.

Kelompok 4 - Proyek Sains Data
"""

import streamlit as st
import pandas as pd

from pathlib import Path

from src.visualization import (
    load_experiment_results,
    plot_elbow_curve,
    plot_silhouette_score,
    plot_davies_bouldin,
    compare_feature_sets,
    compare_preprocessing,
)

from src.data_preprocessing import (
    load_dataset,
    validate_dataset,
    prepare_dataset,
)

from src.feature_selection import (
    select_features,
    get_feature_sets,
)

from src.scaling import (
    preprocess_features,
    get_preprocessing_scenarios,
)

from src.clustering import (
    run_kmeans,
    get_cluster_sizes,
)

from src.evaluation import (
    evaluate_clustering,
)

from src.cluster_profiling import (
    create_clustered_dataset,
    get_cluster_distribution,
    get_cluster_profile,
)

from src.cluster_profiling import (
    get_cluster_distribution,
)

from src.export import (
    dataframe_to_csv_bytes,
    create_excel_export,
)

# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Segmentasi Nasabah",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"<style>{(Path(__file__).resolve().parent / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


# =====================================================
# 2. INISIALISASI SESSION STATE
# =====================================================

if "dataset" not in st.session_state:
    st.session_state["dataset"] = None

if "validation" not in st.session_state:
    st.session_state["validation"] = None

if "dataset_name" not in st.session_state:
    st.session_state["dataset_name"] = None
    
# Konfigurasi preprocessing.
if "selected_feature_set" not in st.session_state:
    st.session_state["selected_feature_set"] = "FS1"

if "selected_preprocessing" not in st.session_state:
    st.session_state["selected_preprocessing"] = "P1"

if "processed_features" not in st.session_state:
    st.session_state["processed_features"] = None

if "preprocessing_completed" not in st.session_state:
    st.session_state["preprocessing_completed"] = False

# Hasil clustering.
if "clustering_model" not in st.session_state:
    st.session_state["clustering_model"] = None

if "cluster_labels" not in st.session_state:
    st.session_state["cluster_labels"] = None

if "clustered_dataset" not in st.session_state:
    st.session_state["clustered_dataset"] = None

if "clustering_metrics" not in st.session_state:
    st.session_state["clustering_metrics"] = None

if "cluster_sizes" not in st.session_state:
    st.session_state["cluster_sizes"] = None

if "clustering_config" not in st.session_state:
    st.session_state["clustering_config"] = None


# =====================================================
# 3. SIDEBAR DAN NAVIGASI
# =====================================================

st.sidebar.title("Segmentasi Nasabah")
st.sidebar.caption("ANALITIK NASABAH BANK")

st.sidebar.divider()

selected_page = st.sidebar.radio(
    "Navigasi Menu",
    [
        "Dashboard",
        "Data & EDA",
        "Preprocessing",
        "Clustering",
        "Evaluation",
        "Cluster Profiling",
        "Export",
    ],
)

st.sidebar.divider()

st.sidebar.subheader("Data Nasabah")

uploaded_file = st.sidebar.file_uploader(
    "Pilih file dataset (CSV)",
    type=["csv"],
    help="Unggah dataset Bank Personal Loan Modelling.",
)


# =====================================================
# 4. PROSES UPLOAD DAN VALIDASI DATASET
# =====================================================

if uploaded_file is not None:

    try:
        uploaded_file.seek(0)

        raw_df = load_dataset(uploaded_file)

        validation = validate_dataset(raw_df)

        if validation["is_valid"]:

            prepared_df = prepare_dataset(raw_df)

            st.session_state["dataset"] = prepared_df
            st.session_state["validation"] = validation
            st.session_state["dataset_name"] = uploaded_file.name

        else:

            st.session_state["dataset"] = None
            st.session_state["validation"] = validation
            st.session_state["dataset_name"] = uploaded_file.name

    except Exception as error:

        st.session_state["dataset"] = None
        st.session_state["validation"] = None

        st.sidebar.error(
            f"Gagal memproses dataset: {error}"
        )


# Mengambil dataset dari session state.
df = st.session_state["dataset"]
validation = st.session_state["validation"]


# =====================================================
# 5. HEADER APLIKASI
# =====================================================

st.markdown(
    """
    <section class="page-masthead" aria-label="Segmentasi nasabah">
        <div class="masthead-copy">
            <p class="masthead-kicker">Analisis data / Perbankan</p>
            <h1>Segmentasi nasabah</h1>
            <p>Kelompokkan nasabah berdasarkan karakteristik finansial dan demografis, lalu tinjau profil setiap kelompok.</p>
        </div>
        <p class="masthead-index">K-Means<br>Analisis pelanggan</p>
    </section>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# 6. HALAMAN DASHBOARD
# =====================================================

if selected_page == "Dashboard":

    st.header("Ringkasan")

    st.write(
        "Selamat datang di aplikasi segmentasi nasabah bank."
    )

    if df is None:

        st.info(
            "Silakan unggah dataset CSV melalui sidebar "
            "untuk memulai proses analisis."
        )

        st.subheader("Tahapan Analisis")

        col1, col2, col3 = st.columns(3)

        col1.metric("Tahap 1", "Data & EDA")
        col2.metric("Tahap 2", "K-Means")
        col3.metric("Tahap 3", "Evaluasi")

    else:

        st.success(
            f"Dataset berhasil dimuat: "
            f"{st.session_state['dataset_name']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah Nasabah",
            f"{len(df):,}",
        )

        col2.metric(
            "Jumlah Variabel",
            len(df.columns),
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum()),
        )

        st.subheader("Pratinjau Dataset")

        st.dataframe(
            df.head(10),
            use_container_width=True,
        )

        st.subheader("Informasi Validasi Dataset")

        if validation:

            if validation["warnings"]:

                for warning in validation["warnings"]:
                    st.warning(warning)

            if validation["information"]:

                for information in validation["information"]:
                    st.info(information)

            if not validation["warnings"]:
                st.success(
                    "Tidak ditemukan peringatan pada validasi dataset."
                )


# =====================================================
# 7. HALAMAN DATA & EDA
# =====================================================

elif selected_page == "Data & EDA":

    st.header("Data & Analisis Eksploratif")

    if df is None:

        st.warning("Unggah dataset terlebih dahulu.")

    else:

        st.subheader("Informasi Dataset")

        col1, col2 = st.columns(2)

        col1.metric("Jumlah Baris", f"{len(df):,}")
        col2.metric("Jumlah Kolom", len(df.columns))

        st.subheader("Struktur Kolom")

        structure_df = pd.DataFrame({
            "Nama Kolom": df.columns,
            "Tipe Data": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
        })

        st.dataframe(
            structure_df,
            use_container_width=True,
        )

        st.subheader("Statistik Deskriptif")

        st.dataframe(
            df.describe().T,
            use_container_width=True,
        )

        st.subheader("Pratinjau Data")

        st.dataframe(
            df,
            use_container_width=True,
        )



# =====================================================
# 8. HALAMAN PREPROCESSING
# =====================================================

elif selected_page == "Preprocessing":

    st.header("Preprocessing")

    if df is None:
        st.warning("Unggah dataset terlebih dahulu.")

    else:
        st.write(
            "Pilih kelompok fitur dan skenario preprocessing "
            "yang akan digunakan dalam proses K-Means."
        )

        st.divider()

        # Pilihan Feature Set dan preprocessing.
        col1, col2 = st.columns(2)

        with col1:
            feature_set = st.selectbox(
                "Pilih Feature Set",
                options=["FS1", "FS2", "FS3", "FS4"],
                index=["FS1", "FS2", "FS3", "FS4"].index(
                    st.session_state["selected_feature_set"]
                ),
                help="Pilih kelompok fitur sesuai rancangan penelitian.",
            )

        with col2:
            preprocessing = st.selectbox(
                "Pilih Skenario Preprocessing",
                options=["P1", "P2", "P3"],
                index=["P1", "P2", "P3"].index(
                    st.session_state["selected_preprocessing"]
                ),
                help="Pilih metode transformasi dan scaling.",
            )

        # Informasi skenario.
        scenarios = get_preprocessing_scenarios()
        scenario_info = scenarios[preprocessing]

        st.subheader("Informasi Konfigurasi")

        st.write(f"**Feature Set:** {feature_set}")
        st.write(f"**Skenario:** {scenario_info['name']}")
        st.write(
            f"**Transformasi:** {scenario_info['transformation']}"
        )
        st.write(f"**Scaler:** {scenario_info['scaler']}")

        # Menampilkan fitur yang akan digunakan.
        selected_features_preview = select_features(
            df,
            feature_set,
        )

        st.subheader("Fitur yang Digunakan")

        st.write(
            f"Jumlah fitur: **{len(selected_features_preview.columns)}**"
        )

        st.dataframe(
            pd.DataFrame({
                "Nama Fitur": selected_features_preview.columns
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "ID, ZIP Code, dan Personal Loan tidak digunakan "
            "sebagai fitur pembentuk cluster."
        )

        st.divider()

        # Tombol menjalankan preprocessing.
        if st.button(
            "Terapkan Preprocessing",
            type="primary",
            use_container_width=True,
        ):

            try:
                processed_features, scaler = preprocess_features(
                    selected_features_preview,
                    preprocessing,
                )

                st.session_state["selected_feature_set"] = feature_set
                st.session_state["selected_preprocessing"] = preprocessing
                st.session_state["processed_features"] = processed_features
                st.session_state["preprocessing_completed"] = True

                # Hasil clustering sebelumnya harus dihapus
                # karena konfigurasi preprocessing berubah.
                st.session_state["clustering_model"] = None
                st.session_state["cluster_labels"] = None
                st.session_state["clustered_dataset"] = None
                st.session_state["clustering_metrics"] = None
                st.session_state["cluster_sizes"] = None
                st.session_state["clustering_config"] = None

                st.success(
                    "Preprocessing berhasil diterapkan."
                )

            except Exception as error:
                st.error(
                    f"Terjadi kesalahan preprocessing: {error}"
                )

        # Menampilkan hasil preprocessing yang tersimpan.
        if st.session_state["preprocessing_completed"]:

            processed_df = st.session_state["processed_features"]

            st.subheader("Hasil Preprocessing")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Jumlah Baris",
                f"{processed_df.shape[0]:,}",
            )

            col2.metric(
                "Jumlah Fitur",
                processed_df.shape[1],
            )

            col3.metric(
                "Missing Values",
                int(processed_df.isnull().sum().sum()),
            )

            st.write("**Pratinjau Data Setelah Preprocessing**")

            st.dataframe(
                processed_df.head(10),
                use_container_width=True,
            )

            st.caption(
                "Data yang ditampilkan merupakan data yang telah "
                "melalui transformasi dan scaling sesuai skenario."
            )




# =====================================================
# 9. HALAMAN CLUSTERING
# =====================================================

elif selected_page == "Clustering":

    st.header("K-Means Clustering")

    if df is None:
        st.warning("Unggah dataset terlebih dahulu.")

    elif not st.session_state["preprocessing_completed"]:
        st.warning(
            "Silakan selesaikan tahap Preprocessing terlebih dahulu."
        )

        st.info(
            "Pilih Feature Set dan skenario preprocessing, "
            "kemudian klik Terapkan Preprocessing."
        )

    else:
        st.write(
            "Jalankan algoritma K-Means menggunakan hasil "
            "preprocessing yang telah dipilih."
        )

        st.divider()

        # Menampilkan konfigurasi preprocessing aktif.
        col1, col2 = st.columns(2)

        col1.metric(
            "Feature Set",
            st.session_state["selected_feature_set"],
        )

        col2.metric(
            "Preprocessing",
            st.session_state["selected_preprocessing"],
        )

        st.subheader("Pengaturan K-Means")

        col1, col2 = st.columns(2)

        with col1:
            n_clusters = st.selectbox(
                "Jumlah Cluster (K)",
                options=list(range(2, 11)),
                index=1,
                help="Jumlah cluster yang akan dibentuk.",
            )

        with col2:
            random_state = st.selectbox(
                "Random State",
                options=list(range(10)),
                index=0,
                help="Seed untuk menguji konsistensi hasil clustering.",
            )

        st.info(
            "Parameter K-Means lainnya mengikuti rancangan penelitian: "
            "init=k-means++, n_init=20, max_iter=300, tol=0.0001, "
            "dan algorithm=lloyd."
        )

        st.divider()

        # Menjalankan clustering.
        if st.button(
            "Jalankan K-Means",
            type="primary",
            use_container_width=True,
        ):

            try:
                X = st.session_state["processed_features"]

                with st.spinner(
                    "Sedang menjalankan algoritma K-Means..."
                ):

                    model, labels = run_kmeans(
                        X,
                        n_clusters=n_clusters,
                        random_state=random_state,
                    )

                    metrics = evaluate_clustering(
                        X,
                        labels,
                        model=model,
                    )

                    cluster_sizes = get_cluster_sizes(labels)

                    clustered_df = create_clustered_dataset(
                        df,
                        labels,
                    )

                # Simpan seluruh hasil ke Session State.
                st.session_state["clustering_model"] = model
                st.session_state["cluster_labels"] = labels
                st.session_state["clustered_dataset"] = clustered_df
                st.session_state["clustering_metrics"] = metrics
                st.session_state["cluster_sizes"] = cluster_sizes

                st.session_state["clustering_config"] = {
                    "feature_set": st.session_state["selected_feature_set"],
                    "preprocessing": st.session_state["selected_preprocessing"],
                    "n_clusters": n_clusters,
                    "random_state": random_state,
                }

                st.success(
                    "Proses K-Means berhasil dijalankan."
                )

            except Exception as error:
                st.error(
                    f"Terjadi kesalahan saat clustering: {error}"
                )

        # Menampilkan hasil clustering yang tersimpan.
        if st.session_state["clustering_metrics"] is not None:

            metrics = st.session_state["clustering_metrics"]
            config = st.session_state["clustering_config"]

            st.subheader("Konfigurasi Clustering")

            st.write(
                f"Feature Set: **{config['feature_set']}**"
            )
            st.write(
                f"Preprocessing: **{config['preprocessing']}**"
            )
            st.write(
                f"Jumlah Cluster: **{config['n_clusters']}**"
            )
            st.write(
                f"Random State: **{config['random_state']}**"
            )

            st.subheader("Hasil Evaluasi Clustering")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Inertia",
                f"{metrics['inertia']:,.4f}",
            )

            col2.metric(
                "Silhouette Score",
                f"{metrics['silhouette_score']:.4f}",
            )

            col3.metric(
                "Davies-Bouldin Index",
                f"{metrics['davies_bouldin_index']:.4f}",
            )

            st.caption(
                "Inertia dan Davies-Bouldin Index lebih baik jika "
                "nilainya lebih rendah. Silhouette Score lebih baik "
                "jika nilainya lebih tinggi."
            )

            st.divider()

            st.subheader("Distribusi Anggota Cluster")

            distribution_df = get_cluster_distribution(
                st.session_state["clustered_dataset"]
            )

            st.dataframe(
                distribution_df,
                use_container_width=True,
            )

            st.subheader("Pratinjau Hasil Clustering")

            st.dataframe(
                st.session_state["clustered_dataset"].head(20),
                use_container_width=True,
            )

            st.caption(
                "Kolom Cluster menunjukkan hasil pengelompokan "
                "setiap nasabah oleh algoritma K-Means."
            )



# =========================================================
# 10. HALAMAN EVALUATION
# =========================================================

elif selected_page == "Evaluation":

    st.title("Evaluation")
    st.write(
        "Halaman ini menampilkan hasil evaluasi seluruh eksperimen "
        "K-Means berdasarkan Inertia, Silhouette Score, dan "
        "Davies-Bouldin Index."
    )

    st.divider()

    # -----------------------------------------------------
    # Memuat hasil eksperimen
    # -----------------------------------------------------

    results_path = Path(
        "results/experiments/experiment_results.csv"
    )

    if not results_path.exists():

        st.error(
            "File hasil eksperimen belum ditemukan. "
            "Pastikan 1.080 eksperimen telah dijalankan."
        )

    else:

        try:

            results_df = load_experiment_results(results_path)

            # -------------------------------------------------
            # Ringkasan hasil eksperimen
            # -------------------------------------------------

            st.subheader("Ringkasan Eksperimen")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Total Eksperimen",
                    f"{len(results_df):,}"
                )

            with col2:
                st.metric(
                    "Feature Set",
                    results_df["feature_set"].nunique()
                )

            with col3:
                st.metric(
                    "Skenario Preprocessing",
                    results_df["preprocessing"].nunique()
                )

            with col4:
                st.metric(
                    "Rentang K",
                    f"{results_df['n_clusters'].min()}–"
                    f"{results_df['n_clusters'].max()}"
                )

            st.info(
                "Setiap kombinasi Feature Set, preprocessing, dan "
                "jumlah cluster diuji menggunakan 10 nilai Random State."
            )

            st.divider()

            # -------------------------------------------------
            # Penjelasan metrik evaluasi
            # -------------------------------------------------

            st.subheader("Metrik Evaluasi")

            metric_col1, metric_col2, metric_col3 = st.columns(3)

            with metric_col1:
                st.markdown("**Inertia**")
                st.write(
                    "Mengukur jumlah kuadrat jarak anggota cluster "
                    "terhadap pusat cluster. Nilai lebih rendah "
                    "menunjukkan anggota cluster lebih dekat "
                    "dengan pusatnya."
                )

            with metric_col2:
                st.markdown("**Silhouette Score**")
                st.write(
                    "Mengukur tingkat kedekatan data dengan "
                    "cluster-nya dibandingkan cluster lain. "
                    "Nilai yang lebih tinggi menunjukkan "
                    "pemisahan cluster yang lebih baik."
                )

            with metric_col3:
                st.markdown("**Davies-Bouldin Index**")
                st.write(
                    "Mengukur kemiripan antarcluster berdasarkan "
                    "jarak dan penyebaran cluster. Nilai lebih "
                    "rendah menunjukkan hasil yang lebih baik."
                )

            st.divider()

            # -------------------------------------------------
            # Filter konfigurasi evaluasi
            # -------------------------------------------------

            st.subheader("Visualisasi Evaluasi")

            filter_col1, filter_col2 = st.columns(2)

            with filter_col1:
                selected_fs = st.selectbox(
                    "Pilih Feature Set",
                    ["FS1", "FS2", "FS3", "FS4"],
                    key="evaluation_feature_set"
                )

            with filter_col2:
                selected_preprocessing = st.selectbox(
                    "Pilih Preprocessing",
                    ["P1", "P2", "P3"],
                    key="evaluation_preprocessing"
                )

            st.caption(
                "Grafik berikut menampilkan rata-rata hasil dari "
                "10 Random State untuk setiap nilai K."
            )

            # -------------------------------------------------
            # Elbow Curve
            # -------------------------------------------------

            st.subheader("1. Elbow Curve")

            try:

                plot_elbow_curve(
                    results_df,
                    selected_fs,
                    selected_preprocessing,
                    show=False
                )

                elbow_path = (
                    Path("results/figures")
                    / f"elbow_{selected_fs}_{selected_preprocessing}.png"
                )

                st.image(
                    str(elbow_path),
                    caption=(
                        f"Elbow Curve - {selected_fs} - "
                        f"{selected_preprocessing}"
                    ),
                    use_container_width=True
                )

                st.write(
                    "Grafik Elbow memperlihatkan perubahan Inertia "
                    "ketika jumlah cluster ditingkatkan dari K=2 "
                    "hingga K=10. Titik siku dapat digunakan sebagai "
                    "salah satu pertimbangan pemilihan jumlah cluster."
                )

            except Exception as e:
                st.warning(f"Grafik Elbow tidak dapat ditampilkan: {e}")

            st.divider()

            # -------------------------------------------------
            # Silhouette Score
            # -------------------------------------------------

            st.subheader("2. Silhouette Score")

            try:

                plot_silhouette_score(
                    results_df,
                    selected_fs,
                    selected_preprocessing,
                    show=False
                )

                silhouette_path = (
                    Path("results/figures")
                    / f"silhouette_{selected_fs}_{selected_preprocessing}.png"
                )

                st.image(
                    str(silhouette_path),
                    caption=(
                        f"Silhouette Score - {selected_fs} - "
                        f"{selected_preprocessing}"
                    ),
                    use_container_width=True
                )

                st.write(
                    "Grafik ini membandingkan rata-rata Silhouette "
                    "Score pada setiap nilai K. Nilai yang lebih "
                    "tinggi menunjukkan kualitas pemisahan cluster "
                    "yang lebih baik."
                )

            except Exception as e:
                st.warning(
                    f"Grafik Silhouette Score tidak dapat ditampilkan: {e}"
                )

            st.divider()

            # -------------------------------------------------
            # Davies-Bouldin Index
            # -------------------------------------------------

            st.subheader("3. Davies-Bouldin Index")

            try:

                plot_davies_bouldin(
                    results_df,
                    selected_fs,
                    selected_preprocessing,
                    show=False
                )

                dbi_path = (
                    Path("results/figures")
                    / f"davies_bouldin_{selected_fs}_{selected_preprocessing}.png"
                )

                st.image(
                    str(dbi_path),
                    caption=(
                        f"Davies-Bouldin Index - {selected_fs} - "
                        f"{selected_preprocessing}"
                    ),
                    use_container_width=True
                )

                st.write(
                    "Grafik ini memperlihatkan nilai Davies-Bouldin "
                    "Index untuk setiap K. Nilai yang lebih rendah "
                    "menunjukkan cluster yang relatif lebih kompak "
                    "dan terpisah."
                )

            except Exception as e:
                st.warning(
                    f"Grafik Davies-Bouldin tidak dapat ditampilkan: {e}"
                )

            st.divider()

            # -------------------------------------------------
            # Perbandingan Feature Set
            # -------------------------------------------------

            st.subheader("4. Perbandingan Feature Set")

            selected_k_fs = st.selectbox(
                "Pilih jumlah cluster untuk perbandingan Feature Set",
                list(range(2, 11)),
                index=1,
                key="comparison_feature_k"
            )

            try:

                feature_comparison = compare_feature_sets(
                    results_df,
                    selected_preprocessing,
                    selected_k_fs,
                    show=False
                )

                st.dataframe(
                    feature_comparison.round(4),
                    use_container_width=True,
                    hide_index=True
                )

                feature_comparison_path = (
                    Path("results/figures")
                    / f"comparison_feature_sets_"
                      f"{selected_preprocessing}_K{selected_k_fs}.png"
                )

                st.image(
                    str(feature_comparison_path),
                    caption=(
                        f"Perbandingan Feature Set - "
                        f"{selected_preprocessing} - K={selected_k_fs}"
                    ),
                    use_container_width=True
                )

            except Exception as e:
                st.warning(
                    f"Perbandingan Feature Set tidak dapat ditampilkan: {e}"
                )

            st.divider()

            # -------------------------------------------------
            # Perbandingan Preprocessing
            # -------------------------------------------------

            st.subheader("5. Perbandingan Skenario Preprocessing")

            selected_k_preprocessing = st.selectbox(
                "Pilih jumlah cluster untuk perbandingan preprocessing",
                list(range(2, 11)),
                index=1,
                key="comparison_preprocessing_k"
            )

            selected_fs_preprocessing = st.selectbox(
                "Pilih Feature Set untuk perbandingan preprocessing",
                ["FS1", "FS2", "FS3", "FS4"],
                key="comparison_preprocessing_fs"
            )

            try:

                preprocessing_comparison = compare_preprocessing(
                    results_df,
                    selected_fs_preprocessing,
                    selected_k_preprocessing,
                    show=False
                )

                st.dataframe(
                    preprocessing_comparison.round(4),
                    use_container_width=True,
                    hide_index=True
                )

                preprocessing_comparison_path = (
                    Path("results/figures")
                    / f"comparison_preprocessing_"
                      f"{selected_fs_preprocessing}_K"
                      f"{selected_k_preprocessing}.png"
                )

                st.image(
                    str(preprocessing_comparison_path),
                    caption=(
                        f"Perbandingan Preprocessing - "
                        f"{selected_fs_preprocessing} - "
                        f"K={selected_k_preprocessing}"
                    ),
                    use_container_width=True
                )

            except Exception as e:
                st.warning(
                    f"Perbandingan preprocessing tidak dapat ditampilkan: {e}"
                )

            st.divider()

            # -------------------------------------------------
            # Tabel seluruh hasil eksperimen
            # -------------------------------------------------

            st.subheader("Tabel Hasil Seluruh Eksperimen")

            st.write(
                "Tabel berikut berisi hasil evaluasi dari seluruh "
                "konfigurasi eksperimen yang telah dijalankan."
            )

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            # -------------------------------------------------
            # Unduh hasil evaluasi
            # -------------------------------------------------

            csv_data = results_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Unduh Hasil Evaluasi (CSV)",
                data=csv_data,
                file_name="hasil_evaluasi_kmeans.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan ketika memuat hasil evaluasi: {e}"
            )


# =========================================================
# 11. HALAMAN CLUSTER PROFILING
# =========================================================

elif selected_page == "Cluster Profiling":

    st.title("Profil Cluster")

    st.write(
        "Halaman ini menampilkan karakteristik dan distribusi "
        "nasabah berdasarkan cluster yang dihasilkan oleh algoritma "
        "K-Means."
    )

    st.divider()

    # -----------------------------------------------------
    # Memeriksa ketersediaan hasil clustering
    # -----------------------------------------------------

    clustered_df = st.session_state.get("clustered_dataset")

    if clustered_df is None:

        st.warning(
            "Belum ada hasil clustering. Silakan buka halaman "
            "Preprocessing, terapkan konfigurasi, kemudian jalankan "
            "K-Means pada halaman Clustering."
        )

    elif "Cluster" not in clustered_df.columns:

        st.error(
            "Kolom Cluster tidak ditemukan pada hasil clustering. "
            "Silakan jalankan ulang proses K-Means."
        )

    else:

        # -------------------------------------------------
        # Ringkasan data clustering
        # -------------------------------------------------

        st.subheader("Ringkasan Cluster")

        total_customers = len(clustered_df)
        total_clusters = clustered_df["Cluster"].nunique()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Nasabah",
                f"{total_customers:,}"
            )

        with col2:
            st.metric(
                "Jumlah Cluster",
                total_clusters
            )

        with col3:
            st.metric(
                "Jumlah Fitur Profiling",
                len([
                    col for col in clustered_df.select_dtypes(
                        include="number"
                    ).columns
                    if col not in ["ID", "ZIP Code", "Cluster"]
                ])
            )

        st.divider()

        # -------------------------------------------------
        # Distribusi anggota cluster
        # -------------------------------------------------

        st.subheader("Distribusi Anggota Cluster")

        cluster_distribution = (
            clustered_df["Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        cluster_distribution.columns = [
            "Cluster",
            "Jumlah Nasabah"
        ]

        cluster_distribution["Persentase (%)"] = (
            cluster_distribution["Jumlah Nasabah"]
            / total_customers * 100
        ).round(2)

        st.dataframe(
            cluster_distribution,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("**Visualisasi Distribusi Cluster**")

        distribution_chart = cluster_distribution.set_index(
            "Cluster"
        )[["Jumlah Nasabah"]]

        st.bar_chart(distribution_chart)

        st.caption(
            "Grafik menunjukkan jumlah nasabah yang termasuk "
            "dalam setiap cluster."
        )

        st.divider()

        # -------------------------------------------------
        # Menyiapkan fitur untuk profiling
        # -------------------------------------------------

        excluded_columns = [
            "ID",
            "ZIP Code",
            "Cluster"
        ]

        profiling_columns = [
            col
            for col in clustered_df.select_dtypes(
                include="number"
            ).columns
            if col not in excluded_columns
        ]

        if not profiling_columns:

            st.warning(
                "Tidak ditemukan kolom numerik yang dapat digunakan "
                "untuk analisis profil cluster."
            )

        else:

            # -------------------------------------------------
            # Profil rata-rata
            # -------------------------------------------------

            st.subheader("Profil Rata-rata Setiap Cluster")

            mean_profile = (
                clustered_df
                .groupby("Cluster")[profiling_columns]
                .mean()
                .round(3)
            )

            st.write(
                "Tabel berikut memperlihatkan nilai rata-rata "
                "karakteristik nasabah pada setiap cluster."
            )

            st.dataframe(
                mean_profile,
                use_container_width=True
            )

            st.markdown("**Visualisasi Profil Rata-rata**")

            st.bar_chart(mean_profile)

            st.caption(
                "Nilai rata-rata membantu melihat karakteristik "
                "umum nasabah dalam setiap cluster. Perbedaan nilai "
                "antarcluster dapat digunakan untuk memahami "
                "karakteristik kelompok."
            )

            st.divider()

            # -------------------------------------------------
            # Profil median
            # -------------------------------------------------

            st.subheader("Profil Median Setiap Cluster")

            median_profile = (
                clustered_df
                .groupby("Cluster")[profiling_columns]
                .median()
                .round(3)
            )

            st.write(
                "Median digunakan sebagai ukuran pemusatan tambahan "
                "untuk melihat karakteristik tengah setiap cluster. "
                "Ukuran ini dapat membantu ketika terdapat nilai "
                "ekstrem pada data."
            )

            st.dataframe(
                median_profile,
                use_container_width=True
            )

            st.divider()

            # -------------------------------------------------
            # Detail karakteristik cluster
            # -------------------------------------------------

            st.subheader("Detail Karakteristik Cluster")

            selected_cluster = st.selectbox(
                "Pilih Cluster",
                sorted(clustered_df["Cluster"].unique()),
                key="profiling_selected_cluster"
            )

            selected_data = clustered_df[
                clustered_df["Cluster"] == selected_cluster
            ]

            selected_mean = (
                selected_data[profiling_columns]
                .mean()
                .round(3)
            )

            selected_median = (
                selected_data[profiling_columns]
                .median()
                .round(3)
            )

            detail_profile = pd.DataFrame({
                "Fitur": profiling_columns,
                "Rata-rata": [
                    selected_mean[col]
                    for col in profiling_columns
                ],
                "Median": [
                    selected_median[col]
                    for col in profiling_columns
                ]
            })

            st.write(
                f"Karakteristik deskriptif nasabah pada Cluster "
                f"{selected_cluster}."
            )

            st.dataframe(
                detail_profile,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # -------------------------------------------------
            # Ringkasan karakteristik
            # -------------------------------------------------

            st.subheader("Ringkasan Karakteristik Cluster")

            st.write(
                "Ringkasan berikut menampilkan beberapa karakteristik "
                "berdasarkan nilai rata-rata masing-masing cluster."
            )

            for cluster_id in sorted(
                clustered_df["Cluster"].unique()
            ):

                cluster_data = clustered_df[
                    clustered_df["Cluster"] == cluster_id
                ]

                cluster_count = len(cluster_data)

                cluster_percentage = (
                    cluster_count / total_customers * 100
                )

                st.markdown(
                    f"**Cluster {cluster_id}**"
                )

                st.write(
                    f"Jumlah nasabah: {cluster_count:,} "
                    f"({cluster_percentage:.2f}%)."
                )

                summary_features = [
                    col for col in [
                        "Age",
                        "Income",
                        "CCAvg",
                        "Mortgage",
                        "Family",
                        "CD Account",
                        "Personal Loan"
                    ]
                    if col in cluster_data.columns
                ]

                if summary_features:

                    summary_values = (
                        cluster_data[summary_features]
                        .mean()
                        .round(2)
                    )

                    summary_text = " | ".join(
                        [
                            f"{feature}: {value}"
                            for feature, value
                            in summary_values.items()
                        ]
                    )

                    st.caption(summary_text)

                st.divider()

            # -------------------------------------------------
            # Catatan metodologi
            # -------------------------------------------------

            st.info(
                "Catatan: Profil cluster merupakan analisis deskriptif "
                "terhadap data nasabah setelah pengelompokan. Kolom "
                "ID dan ZIP Code tidak digunakan dalam perhitungan "
                "profil numerik. Variabel seperti Experience, "
                "Education, dan Personal Loan hanya digunakan untuk "
                "membantu interpretasi karakteristik nasabah, bukan "
                "sebagai fitur pembentuk cluster pada konfigurasi "
                "FS1–FS4."
            )


# =====================================================
# 12. HALAMAN EXPORT
# =====================================================


elif selected_page == "Export":
    st.header("Ekspor Hasil")

    st.write(
        "Unduh dataset hasil clustering dan laporan lengkap "
        "hasil analisis dalam format CSV maupun Excel."
    )

    st.divider()

    # Mengambil hasil clustering dari session state.
    clustered_df = st.session_state.get("clustered_dataset")

    # Mengambil konfigurasi clustering.
    configuration = st.session_state.get("clustering_config")

    # Lokasi file hasil eksperimen.
    experiment_path = Path(
        "results/experiments/experiment_results.csv"
    )

    # Memeriksa apakah hasil clustering tersedia.
    if clustered_df is None or clustered_df.empty:
        st.warning(
            "Belum ada hasil clustering yang dapat diekspor. "
            "Silakan lakukan proses clustering terlebih dahulu."
        )

    elif "Cluster" not in clustered_df.columns:
        st.error(
            "Dataset hasil clustering belum memiliki kolom Cluster."
        )

    elif not experiment_path.exists():
        st.warning(
            "File hasil eksperimen belum ditemukan. "
            "Pastikan proses eksperimen telah dijalankan."
        )

    else:
        try:
            # Membaca hasil eksperimen.
            experiment_results_df = pd.read_csv(experiment_path)

            if experiment_results_df.empty:
                st.warning(
                    "File hasil eksperimen ditemukan, tetapi tidak berisi data."
                )

            else:
                st.success(
                    "Hasil clustering dan eksperimen siap diekspor."
                )

                # Informasi ringkas data yang akan diekspor.
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Jumlah Nasabah",
                        f"{len(clustered_df):,}"
                    )

                with col2:
                    st.metric(
                        "Jumlah Cluster",
                        clustered_df["Cluster"].nunique()
                    )

                with col3:
                    st.metric(
                        "Jumlah Eksperimen",
                        f"{len(experiment_results_df):,}"
                    )

                st.divider()

                # -----------------------------------------
                # EKSPOR DATASET CLUSTERING
                # -----------------------------------------
                st.subheader("1. Dataset Hasil Clustering")

                st.write(
                    "Unduh dataset nasabah yang telah dilengkapi "
                    "dengan label cluster."
                )

                csv_clustered = dataframe_to_csv_bytes(
                    clustered_df
                )

                st.download_button(
                    label="Unduh Dataset Clustering (CSV)",
                    data=csv_clustered,
                    file_name="dataset_hasil_clustering.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.divider()

                # -----------------------------------------
                # EKSPOR HASIL EKSPERIMEN
                # -----------------------------------------
                st.subheader("2. Hasil Evaluasi Eksperimen")

                st.write(
                    "Unduh seluruh hasil eksperimen K-Means "
                    "yang telah dijalankan."
                )

                csv_experiments = dataframe_to_csv_bytes(
                    experiment_results_df
                )

                st.download_button(
                    label="Unduh Hasil Eksperimen (CSV)",
                    data=csv_experiments,
                    file_name="hasil_evaluasi_eksperimen.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.divider()

                # -----------------------------------------
                # EKSPOR LAPORAN LENGKAP EXCEL
                # -----------------------------------------
                st.subheader("3. Laporan Lengkap Analisis")

                st.write(
                    "Unduh laporan lengkap dalam satu file Excel "
                    "yang terdiri dari enam lembar kerja, meliputi "
                    "dataset clustering, distribusi cluster, profil "
                    "rata-rata, profil median, evaluasi eksperimen, "
                    "dan konfigurasi clustering."
                )

                excel_bytes = create_excel_export(
                    clustered_df=clustered_df,
                    experiment_results_df=experiment_results_df,
                    configuration=configuration,
                )

                st.download_button(
                    label="Unduh Laporan Lengkap (Excel)",
                    data=excel_bytes,
                    file_name="laporan_lengkap_clustering.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    use_container_width=True,
                )

        except Exception as e:
            st.error(
                f"Terjadi kesalahan saat menyiapkan file ekspor: {e}"
            )



# =====================================================
# 13. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "Kelompok 4 | Proyek Sains Data"
)

st.sidebar.caption(
    "K-Means Customer Segmentation"
)
