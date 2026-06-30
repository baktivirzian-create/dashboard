"""
Dashboard Analisis Sentimen Ulasan Gojek
Perbandingan Multinomial Naive Bayes dengan & tanpa SMOTE

Cara jalan lokal:
    streamlit run app.py

File yang harus ada di folder yang sama (hasil dari notebook):
    - mnb_no_smote.pkl
    - mnb_smote.pkl
    - vectorizer.pkl
    - hasil_perbandingan_model.csv
    - gojek_preprocessed.csv   (opsional, untuk tab eksplorasi data)
"""

import re
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ── NLP (sama seperti di notebook) ──
import nltk
from nltk.tokenize import word_tokenize
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Dashboard Sentimen Gojek",
    page_icon="🛵",
    layout="wide",
)

BASE_DIR = Path(__file__).parent


@st.cache_resource
def setup_nltk():
    try:
        word_tokenize("tes")
    except LookupError:
        nltk.download("punkt")
        nltk.download("punkt_tab")


@st.cache_resource
def load_nlp_tools():
    factory_sw = StopWordRemoverFactory()
    stopword_list = set(factory_sw.get_stop_words())
    extra_stopwords = {
        "app", "aplikasi", "gojek", "driver", "ojek", "kak", "bang",
        "bapak", "ibu", "min", "admin", "tolong", "mohon",
    }
    stopword_list.update(extra_stopwords)

    factory_stem = StemmerFactory()
    stemmer = factory_stem.create_stemmer()
    return stopword_list, stemmer


@st.cache_resource
def load_models():
    """Memuat model & vectorizer hasil training dari notebook."""
    paths = {
        "MNB Tanpa SMOTE": BASE_DIR / "mnb_no_smote.pkl",
        "MNB Dengan SMOTE": BASE_DIR / "mnb_smote.pkl",
        "Vectorizer": BASE_DIR / "vectorizer.pkl",
    }
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        return None, None, None, missing

    with open(paths["MNB Tanpa SMOTE"], "rb") as f:
        mnb_no_smote = pickle.load(f)
    with open(paths["MNB Dengan SMOTE"], "rb") as f:
        mnb_smote = pickle.load(f)
    with open(paths["Vectorizer"], "rb") as f:
        vectorizer = pickle.load(f)
    return mnb_no_smote, mnb_smote, vectorizer, []


@st.cache_data
def load_comparison_table():
    path = BASE_DIR / "hasil_perbandingan_model.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_preprocessed_data():
    path = BASE_DIR / "gojek_preprocessed.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


# =========================================================
# FUNGSI PREPROCESSING (identik dengan notebook)
# =========================================================
def cleaning(text):
    if pd.isnull(text):
        return ""
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def case_folding(text):
    return text.lower()


def normalisasi(text, kamus):
    tokens = text.split()
    return " ".join([kamus.get(word, word) for word in tokens])


def tokenizing(text):
    return word_tokenize(text)


def stopword_removal(tokens, stopword_list):
    return [t for t in tokens if t not in stopword_list]


def stemming(tokens, stemmer):
    return [stemmer.stem(t) for t in tokens]


def prediksi_sentimen(teks_input, model, vectorizer, norm_dict, stopword_list, stemmer):
    teks = cleaning(teks_input)
    teks = case_folding(teks)
    teks = normalisasi(teks, norm_dict)
    tokens = tokenizing(teks)
    tokens = stopword_removal(tokens, stopword_list)
    tokens = stemming(tokens, stemmer)
    teks_bersih = " ".join(tokens)

    vec = vectorizer.transform([teks_bersih])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]

    label_map = {0: "Negatif", 1: "Positif"}
    return {
        "teks_bersih": teks_bersih,
        "label": label_map[pred],
        "proba_negatif": proba[0],
        "proba_positif": proba[1],
    }


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("Dashboard Sentimen Gojek")
st.sidebar.markdown(
    "Perbandingan **Multinomial Naive Bayes** dengan dan tanpa **SMOTE** "
    "pada analisis sentimen ulasan aplikasi Gojek di Google Play Store."
)
menu = st.sidebar.radio(
    "Navigasi",
    ["Ringkasan", "Perbandingan Model", "Eksplorasi Data"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Virzian Vasya Bakti")

setup_nltk()
stopword_list, stemmer = load_nlp_tools()
mnb_no_smote, mnb_smote, vectorizer, missing_files = load_models()
df_comparison = load_comparison_table()
df_data = load_preprocessed_data()

# Kamus normalisasi minimal (silakan lengkapi sesuai notebook)
norm_dict_default = {
    "yg": "yang", "gak": "tidak", "ga": "tidak", "tdk": "tidak",
    "udah": "sudah", "udh": "sudah", "bgt": "banget", "knp": "kenapa",
    "dgn": "dengan", "jd": "jadi", "krn": "karena", "sm": "sama",
}

# =========================================================
# HALAMAN: RINGKASAN
# =========================================================
if menu == "Ringkasan":
    st.title("Analisis Sentimen Ulasan Aplikasi Gojek")
    st.markdown(
        "Dashboard ini menampilkan hasil penelitian perbandingan kinerja model "
        "**Multinomial Naive Bayes (MNB)** dengan dan tanpa teknik **SMOTE** "
        "untuk menangani ketidakseimbangan kelas pada klasifikasi sentimen ulasan."
    )

    col1, col2, col3 = st.columns(3)
    if df_data is not None:
        col1.metric("Total Data", f"{len(df_data):,}")
        pos = (df_data["sentimen"] == "Positif").sum()
        neg = (df_data["sentimen"] == "Negatif").sum()
        col2.metric("Ulasan Positif", f"{pos:,}")
        col3.metric("Ulasan Negatif", f"{neg:,}")
    else:
        col1.metric("Total Data", "—")
        col2.metric("Ulasan Positif", "—")
        col3.metric("Ulasan Negatif", "—")
        st.info("Letakkan file `gojek_preprocessed.csv` di folder yang sama untuk menampilkan statistik data.")

    st.markdown("### Pipeline Penelitian (CRISP-DM)")
    st.markdown(
        "Business Understanding → Data Understanding → Data Preparation → "
        "Modeling → Evaluation → **Deployment**"
    )

    if missing_files:
        st.warning(
            "Beberapa file model belum ditemukan: " + ", ".join(missing_files) +
            ". Tab **Perbandingan Model** belum bisa berfungsi penuh "
            "sampai file `.pkl` hasil training diletakkan di folder yang sama dengan `app.py`."
        )

# =========================================================
# HALAMAN: PERBANDINGAN MODEL
# =========================================================
elif menu == "Perbandingan Model":
    st.title("Perbandingan Kinerja Model")

    if df_comparison is not None:
        st.dataframe(df_comparison, use_container_width=True)

        fig, ax = plt.subplots(figsize=(5, 3))
        metrik = df_comparison["Metrik"]
        x = range(len(metrik))
        width = 0.35
        ax.bar([i - width / 2 for i in x], df_comparison["Tanpa SMOTE"], width,
               label="Tanpa SMOTE", color="#4472C4", edgecolor="black")
        ax.bar([i + width / 2 for i in x], df_comparison["Dengan SMOTE"], width,
               label="Dengan SMOTE", color="#ED7D31", edgecolor="black")
        ax.set_xticks(list(x))
        ax.set_xticklabels(metrik, fontsize=8)
        ax.set_ylabel("Nilai", fontsize=8)
        ax.set_title("Perbandingan Metrik Evaluasi", fontsize=10)
        ax.tick_params(axis='both', labelsize=8)
        ax.legend(fontsize=8)
        fig.tight_layout()

        col_chart, _ = st.columns([1, 1])
        with col_chart:
            st.pyplot(fig, use_container_width=False)
    else:
        st.info("File `hasil_perbandingan_model.csv` belum ditemukan di folder ini.")

# =========================================================
# HALAMAN: EKSPLORASI DATA
# =========================================================
elif menu == "Eksplorasi Data":
    st.title("Eksplorasi Data Ulasan")

    if df_data is not None:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### Distribusi Sentimen")
            fig, ax = plt.subplots(figsize=(3.5, 2.5))
            counts = df_data["sentimen"].value_counts()
            colors = {"Positif": "#009A44", "Negatif": "#E8003D"}
            ax.bar(counts.index, counts.values,
                   color=[colors.get(s, "#999") for s in counts.index], edgecolor="black")
            ax.set_ylabel("Jumlah", fontsize=8)
            ax.tick_params(axis='both', labelsize=8)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)

        with col_right:
            st.markdown("#### Top Kata per Sentimen")
            pilih_sentimen = st.selectbox("Pilih sentimen", df_data["sentimen"].unique())
            from collections import Counter
            all_words = " ".join(
                df_data[df_data["sentimen"] == pilih_sentimen]["teks_bersih"].dropna()
            ).split()
            top_words = Counter(all_words).most_common(15)
            if top_words:
                words, freqs = zip(*top_words)
                fig2, ax2 = plt.subplots(figsize=(3.5, 2.5))
                ax2.barh(words[::-1], freqs[::-1], color="#4472C4", edgecolor="black")
                ax2.set_xlabel("Frekuensi", fontsize=8)
                ax2.tick_params(axis='both', labelsize=7)
                fig2.tight_layout()
                st.pyplot(fig2, use_container_width=False)

        st.markdown("#### Contoh Data")
        st.dataframe(df_data.head(20), use_container_width=True)
    else:
        st.info("File `gojek_preprocessed.csv` belum ditemukan di folder ini.")