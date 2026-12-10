from io import BytesIO
from pathlib import Path
import re
from PIL import Image
import streamlit as st

from mm_core import LABELS, Predictor, clean_text


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Letterboxd Sentiment Studio",
    page_icon="🎬",
    layout="wide",
)


# ==========================================
# 2. LETTERBOXD CUSTOM STYLING
# ==========================================
st.markdown(
    """
    <style>
        .stApp {
            background-color: #14181C;
            color: #DDEEFF;
        }
        [data-testid="stSidebar"] {
            background-color: #192026;
            border-right: 1px solid #2C3440;
        }
        [data-testid="stHeader"] {
            background: rgba(20, 24, 28, 0.85);
        }
        h1, h2, h3, label {
            color: #FFFFFF !important;
        }
        .lbx-topbar {
            background: linear-gradient(90deg, #192026 0%, #1E262E 100%);
            border: 1px solid #2C3440;
            border-radius: 8px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .lbx-brand {
            font-size: 30px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            margin: 0 0 6px 0;
        }
        .lbx-dot-green { color: #00E054; }
        .lbx-dot-orange { color: #FF8000; }
        .lbx-dot-blue { color: #40BCF4; }
        .lbx-subtitle {
            color: #9AB;
            font-size: 15px;
            margin: 0;
        }
        .lbx-card {
            background-color: #1C2228;
            border: 1px solid #2C3440;
            border-radius: 8px;
            padding: 18px 20px;
            margin-top: 10px;
            margin-bottom: 14px;
        }
        .lbx-muted {
            color: #9AB;
            font-size: 13px;
        }
        .lbx-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .pill-positif {
            background: rgba(0, 224, 84, 0.14);
            color: #00E054;
            border: 1px solid rgba(0, 224, 84, 0.45);
        }
        .pill-netral {
            background: rgba(64, 188, 244, 0.14);
            color: #40BCF4;
            border: 1px solid rgba(64, 188, 244, 0.45);
        }
        .pill-negatif {
            background: rgba(255, 128, 0, 0.14);
            color: #FF8000;
            border: 1px solid rgba(255, 128, 0, 0.45);
        }
        .stButton > button {
            background-color: #00E054 !important;
            color: #14181C !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.55rem 1.2rem !important;
        }
        .stButton > button:hover {
            background-color: #00C84B !important;
        }
        hr {
            border-color: #2C3440 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 3. HELPERS & MODEL LOADER
# ==========================================
DEPLOY_DIR = Path(__file__).resolve().parent
ENSEMBLE_OPTION = "Ensemble (IndoBERTweet + XLM-R)"


def normalize_text(text: str) -> str:
    try:
        return clean_text(text)
    except Exception:
        text = text.lower()
        text = re.sub(r"https?://\S+|www\.\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()


def build_poster_stream(uploaded_file, pil_img: Image.Image | None):
    """Menghasilkan file-like object (BytesIO) yang selalu valid untuk Image.open(src)."""
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            raw_bytes = uploaded_file.read()
            if raw_bytes:
                buf = BytesIO(raw_bytes)
                buf.seek(0)
                return buf
        except Exception:
            pass

    if pil_img is not None:
        buf = BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG")
        buf.seek(0)
        return buf

    return None


def run_prediction(
    predictor: Predictor, text: str, is_multimodal: bool, uploaded_file, pil_img
):
    if not is_multimodal:
        return predictor.predict(text)

    poster_stream = build_poster_stream(uploaded_file, pil_img)
    if poster_stream is None:
        raise ValueError("Poster tidak tersedia untuk mode multimodal.")

    for call_fn in (
        lambda: predictor.predict(text, poster_stream),
        lambda: predictor.predict(text, poster=poster_stream),
        lambda: predictor.predict(text, image=poster_stream),
    ):
        try:
            poster_stream.seek(0)
            return call_fn()
        except TypeError:
            continue

    poster_stream.seek(0)
    return predictor.predict(text, poster_stream)


@st.cache_resource
def get_predictor(bundle_name: str):
    bundle_path = DEPLOY_DIR / bundle_name
    if not bundle_path.exists():
        return None
    return Predictor(bundle_path)


def available_bundles():
    candidates = [
        "indobertweet_teks",
        "xlmr_teks",
        "indobert_teks",
        "early_indobert_resnet50",
    ]
    found = [c for c in candidates if (DEPLOY_DIR / c).exists()]
    return found if found else candidates


def render_result(
    score_map: dict, model_label: str, text_val: str, pil_img: Image.Image | None
):
    top_label = max(score_map, key=score_map.get)
    top_conf = float(score_map[top_label])
    lbl_low = top_label.lower()

    if "pos" in lbl_low:
        pill_cls = "pill-positif"
    elif "neg" in lbl_low:
        pill_cls = "pill-negatif"
    else:
        pill_cls = "pill-netral"

    res_left, res_right = st.columns([1, 2.2])
    with res_left:
        if pil_img is not None:
            st.image(pil_img, width=160)
        else:
            st.markdown(
                '<div class="lbx-card" style="text-align:center; padding:36px 12px;">'
                '<div style="font-size:28px;">🎞️</div>'
                '<div class="lbx-muted">No Poster</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    with res_right:
        st.markdown(
            f"""
            <div class="lbx-card">
                <span class="lbx-pill {pill_cls}">★ {top_label} ({top_conf:.1%})</span>
                <div class="lbx-muted" style="margin-bottom:8px;">
                    Model: <b>{model_label}</b>
                </div>
                <div style="font-size:15px; line-height:1.55;">
                    “{text_val.strip()}”
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Distribusi Probabilitas Kelas**")
    for k, v in score_map.items():
        val = float(v)
        st.write(f"{k}: `{val:.1%}`")
        st.progress(min(max(val, 0.0), 1.0))


# ==========================================
# 4. SIDEBAR & HEADER
# ==========================================
with st.sidebar:
    st.markdown("### 🎞️ Pengaturan Model")
    raw_bundles = available_bundles()
    has_ens = (DEPLOY_DIR / "indobertweet_teks").exists() and (
        DEPLOY_DIR / "xlmr_teks"
    ).exists()

    options = ([ENSEMBLE_OPTION] if has_ens else []) + raw_bundles
    selected_bundle = st.selectbox("Pilih bundel model", options=options, index=0)

    if selected_bundle == ENSEMBLE_OPTION:
        predictor = None
        st.success("Aktif: `Ensemble (IndoBERTweet + XLM-R)`")
    else:
        predictor = get_predictor(selected_bundle)
        if predictor is not None:
            st.success(f"Aktif: `{selected_bundle}`")
        else:
            st.warning(f"Folder `{selected_bundle}` belum ditemukan di `deploy/`.")

    st.caption(
        "Tip: Bundel multimodal (`early_indobert_resnet50`) menggabungkan "
        "fitur ulasan teks dan poster film."
    )

st.markdown(
    """
    <div class="lbx-topbar">
        <div class="lbx-brand">
            LETTERBOXD SENTIMENT
            <span class="lbx-dot-green">●</span>
            <span class="lbx-dot-orange">●</span>
            <span class="lbx-dot-blue">●</span>
        </div>
        <p class="lbx-subtitle">
            Analisis Sentimen Ulasan Film Berbahasa Indonesia.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 5. INPUT LOG FILM & POSTER
# ==========================================
st.subheader("Tulis Ulasan & Log Poster")
left_col, right_col = st.columns([1.45, 1])

with left_col:
    review_text = st.text_area(
        "Ulasan film berbahasa Indonesia",
        placeholder=(
            "Contoh: Sinematografinya bikin merinding, skor musiknya pas banget, "
            "dan konflik karakternya terasa hidup sampai akhir..."
        ),
        height=210,
    )

with right_col:
    uploaded_poster = st.file_uploader(
        "Poster film (wajib untuk multimodal, opsional untuk mode teks)",
        type=["jpg", "jpeg", "png", "webp"],
    )
    poster_image = None
    if uploaded_poster is not None:
        try:
            uploaded_poster.seek(0)
            poster_image = Image.open(uploaded_poster).convert("RGB")
            st.image(poster_image, caption="Poster Terpasang", width=185)
        except Exception:
            st.error("File poster tidak dapat dibaca.")
            poster_image = None
    else:
        st.markdown(
            '<div class="lbx-card"><span class="lbx-muted">'
            "Belum ada poster terpasang — tetap bisa dipakai untuk mode teks."
            "</span></div>",
            unsafe_allow_html=True,
        )


# ==========================================
# 6. PREPROCESSING PREVIEW
# ==========================================
with st.expander("Lihat hasil normalisasi teks", expanded=False):
    if review_text.strip():
        st.code(normalize_text(review_text), language="text")
    else:
        st.caption(
            "Masukkan teks ulasan terlebih dahulu untuk melihat hasil pembersihan."
        )


# ==========================================
# 7. PREDIKSI & KARTU HASIL ALA LETTERBOXD
# ==========================================
st.subheader("Hasil Analisis")
predict_button = st.button(
    "Analisis Sentimen", type="primary", use_container_width=True
)

if predict_button:
    is_ensemble = selected_bundle == ENSEMBLE_OPTION
    is_multimodal = (not is_ensemble) and (
        "early" in selected_bundle.lower() or "poster" in selected_bundle.lower()
    )

    if not review_text.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    elif is_ensemble:
        p_ibt = get_predictor("indobertweet_teks")
        p_xlmr = get_predictor("xlmr_teks")
        if p_ibt is None or p_xlmr is None:
            st.error(
                "Bundel `indobertweet_teks` atau `xlmr_teks` belum lengkap di direktori deploy."
            )
        else:
            with st.spinner("Menjalankan inferensi ensemble..."):
                r1 = p_ibt.predict(review_text)
                r2 = p_xlmr.predict(review_text)
                probs = {k: 0.5 * (float(r1[k]) + float(r2[k])) for k in LABELS}
            render_result(probs, selected_bundle, review_text, poster_image)
    elif predictor is None:
        st.error(
            f"Bundel `{selected_bundle}` tidak ditemukan di `{DEPLOY_DIR}`. "
            "Pastikan folder bundel sudah tersimpan di direktori deploy."
        )
    elif is_multimodal and poster_image is None and uploaded_poster is None:
        st.warning(
            "Bundel multimodal membutuhkan poster film. Silakan unggah poster dulu."
        )
    else:
        with st.spinner("Menjalankan inferensi model..."):
            raw_probs = run_prediction(
                predictor=predictor,
                text=review_text,
                is_multimodal=is_multimodal,
                uploaded_file=uploaded_poster,
                pil_img=poster_image,
            )

        if isinstance(raw_probs, dict):
            score_map = {k: float(v) for k, v in raw_probs.items()}
        else:
            score_map = {lbl: float(val) for lbl, val in zip(LABELS, raw_probs)}

        render_result(score_map, selected_bundle, review_text, poster_image)


# ==========================================
# 8. LEGEND SENTIMEN & FOOTER
# ==========================================
st.divider()
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        '<span class="lbx-pill pill-negatif">Negatif</span>',
        unsafe_allow_html=True,
    )
    st.caption("Ulasan dengan kritik atau sentimen kurang memuaskan.")
with c2:
    st.markdown(
        '<span class="lbx-pill pill-netral">Netral</span>', unsafe_allow_html=True
    )
    st.caption("Ulasan berimbang, deskriptif, atau campuran.")
with c3:
    st.markdown(
        '<span class="lbx-pill pill-positif">Positif</span>',
        unsafe_allow_html=True,
    )
    st.caption("Ulasan apresiatif dan merekomendasikan film.")