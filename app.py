import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

st.set_page_config(
    page_title="Animal-Check AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300;0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700;0,14..32,800;1,14..32,400&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
}

/* ── Background utama: putih bersih dengan pola titik halus ── */
.stApp {
    background-color: #f4f7f4;
    background-image:
        radial-gradient(circle, #cde4cf 1px, transparent 1px);
    background-size: 28px 28px;
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a3d2b 0%, #2d6a4f 100%) !important;
    border-right: none !important;
    box-shadow: 4px 0 20px rgba(0,0,0,0.15);
}
[data-testid="stSidebar"] * { color: #e8f5e9 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #a8d5b5 !important; }
[data-testid="stSidebarContent"] hr {
    border-color: rgba(255,255,255,0.15) !important;
}

/* ── Kartu hewan di sidebar ── */
.animal-card {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: background 0.2s;
}
.animal-card:hover { background: rgba(255,255,255,0.14); }
.animal-card-top {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
}
.animal-emoji  { font-size: 1.5rem; line-height: 1; }
.animal-name   { font-size: 0.95rem; font-weight: 700; color: #c8ecd0 !important; }
.animal-latin  { font-size: 0.73rem; color: #7ec89a !important; font-style: italic; }
.animal-desc   { font-size: 0.78rem; color: #aad4b6 !important; line-height: 1.5; margin-top: 4px; padding-left: 2px; }

/* ── Hero header ── */
.hero-section {
    background: linear-gradient(135deg, #1a3d2b 0%, #2d6a4f 55%, #52b788 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(27, 67, 50, 0.2);
    position: relative;
    overflow: hidden;
}
.hero-section::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.05);
    border-radius: 50%;
}
.hero-section::after {
    content: '';
    position: absolute;
    bottom: -60px; left: -30px;
    width: 250px; height: 250px;
    background: rgba(255,255,255,0.04);
    border-radius: 50%;
}
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
    line-height: 1.1;
    margin-bottom: 0.5rem;
    position: relative; z-index: 1;
}
.hero-desc {
    font-size: 1rem;
    color: rgba(255,255,255,0.75);
    font-weight: 400;
    position: relative; z-index: 1;
}

.panel-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #2d6a4f;
    margin-bottom: 0.5rem;
}

/* ── Upload zone ── */
[data-testid="stFileUploadDropzone"] {
    background: #f8fcf8 !important;
    border: 2px dashed #74c69d !important;
    border-radius: 14px !important;
    transition: all 0.2s !important;
}
[data-testid="stFileUploadDropzone"]:hover {
    border-color: #2d6a4f !important;
    background: #f0faf2 !important;
}

/* ── Gambar preview ── */
.img-preview-wrap {
    border-radius: 14px;
    overflow: hidden;
    border: 2px solid #d8f3dc;
    box-shadow: 0 4px 20px rgba(0,0,0,0.09);
    background: #f0f0f0;
}

/* ── Tombol utama ── */
div[data-testid="stButton"] > button {
    background: #1a3d2b;
    color: #fff;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.92rem;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    width: 100%;
    letter-spacing: 0.2px;
    cursor: pointer;
    transition: background 0.2s, transform 0.15s, box-shadow 0.15s;
    box-shadow: 0 4px 12px rgba(27, 61, 43, 0.28);
}
div[data-testid="stButton"] > button:hover {
    background: #2d6a4f;
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(27, 61, 43, 0.32);
}
div[data-testid="stButton"] > button:active { transform: translateY(0); }

/* ── Hasil prediksi ── */
.result-header {
    border-radius: 14px;
    padding: 1.5rem 1.5rem 1.2rem;
    text-align: center;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}
.result-header::after {
    content: '';
    position: absolute;
    bottom: -30px; right: -30px;
    width: 120px; height: 120px;
    background: rgba(255,255,255,0.1);
    border-radius: 50%;
}
.res-emoji {
    font-size: 3rem;
    line-height: 1;
    display: block;
    margin-bottom: 6px;
    animation: popIn 0.5s cubic-bezier(0.34, 1.56, 0.64, 1) both;
}
@keyframes popIn {
    0%   { transform: scale(0.3); opacity: 0; }
    100% { transform: scale(1);   opacity: 1; }
}
.res-class {
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.5px;
}
.res-pct {
    font-size: 1rem;
    color: rgba(255,255,255,0.82);
    margin-top: 4px;
    font-weight: 500;
}

/* ── Confidence bar ── */
.conf-item {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
}
.conf-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #2d3a30;
    min-width: 50px;
}
.conf-track {
    flex: 1;
    height: 8px;
    background: #eef4ef;
    border-radius: 99px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.7s ease;
}
.conf-val {
    font-size: 0.82rem;
    font-weight: 700;
    color: #2d3a30;
    min-width: 42px;
    text-align: right;
}

/* ── Status bar model ── */
.status-ok {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #e8f5e9;
    border: 1px solid #a5d6b7;
    border-radius: 50px;
    padding: 4px 12px;
    font-size: 0.78rem;
    color: #1a3d2b;
    font-weight: 600;
}
.status-err {
    background: #fef2f2;
    border: 1px solid #fca5a5;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #7f1d1d;
    font-size: 0.88rem;
}

/* ── Interpretasi ── */
.interp {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.84rem;
    line-height: 1.5;
    font-weight: 500;
    margin-top: 12px;
}
.interp-ok     { background: #f0faf2; border: 1px solid #a7d7b8; color: #1a3d2b; }
.interp-warn   { background: #fffbeb; border: 1px solid #fcd34d; color: #78350f; }
.interp-danger { background: #fef2f2; border: 1px solid #fca5a5; color: #7f1d1d; }

/* ── Placeholder ── */
.placeholder {
    text-align: center;
    padding: 3rem 1rem;
    color: #9cba9e;
}
.placeholder-icon { font-size: 3rem; margin-bottom: 0.5rem; opacity: 0.5; }

/* ── Divider ── */
.divider {
    height: 1px;
    background: #e4ede6;
    margin: 1rem 0;
}

/* ── Footer ── */
.footer {
    text-align: center;
    font-size: 0.75rem;
    color: #9cba9e;
    padding: 1.2rem 0 0.5rem;
    border-top: 1px solid #d8e8da;
    margin-top: 1.5rem;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSpinner"] > div { border-top-color: #40916c !important; }
</style>
""", unsafe_allow_html=True)

class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return self.classifier(x)

MODEL_PATH = "animal_classifier_best.pth"

ANIMAL_META = {
    "cat": {
        "emoji":   "🐱",
        "name":    "Cat",
        "latin":   "Felis catus",
        "desc":    "Hewan peliharaan yang mandiri, anggun, dan lincah",
        "bg":      "linear-gradient(135deg, #9b5de5, #c77dff)",
        "bar_clr": "#9b5de5",
    },
    "dog": {
        "emoji":   "🐶",
        "name":    "Dog",
        "latin":   "Canis lupus familiaris",
        "desc":    "Sahabat setia manusia yang penuh kasih dan protektif",
        "bg":      "linear-gradient(135deg, #0077b6, #48cae4)",
        "bar_clr": "#0077b6",
    },
    "wild": {
        "emoji":   "🦁",
        "name":    "Wild",
        "latin":   "Satwa Liar",
        "desc":    "Hidup bebas di habitat aslinya dan bukan merupakan hewan peliharaan",
        "bg":      "linear-gradient(135deg, #d05000, #f4a261)",
        "bar_clr": "#d05000",
    },
}

DEFAULT_CLR = "#74c69d"

@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        mdl  = ImprovedCNN(num_classes=3)
        mdl.load_state_dict(ckpt["model_state_dict"])
        mdl.eval()
        return mdl, ckpt["label_encoder_classes"]
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None, None

_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def predict(img: Image.Image, mdl, classes: list) -> dict:
    t = _tfm(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(mdl(t), dim=1)[0]
    idx = int(torch.argmax(probs))
    return {
        "class":      classes[idx],
        "confidence": float(probs[idx]),
        "all_probs":  {c: round(float(probs[i]) * 100, 1)
                       for i, c in enumerate(classes)},
    }

with st.sidebar:
    st.markdown(
        "<h2 style='font-size:1.3rem; font-weight:800; color:#c8ecd0 !important;"
        " margin-bottom:4px;'>Animal-Check AI</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:0.82rem; color:#8fbb9e !important;"
        " margin-bottom:0;'>Klasifikasi wajah hewan berbasis AI</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='font-size:0.82rem; font-weight:700; letter-spacing:1px;"
        " text-transform:uppercase; color:#7ec89a !important;'>Kelas yang Dikenali</h3>",
        unsafe_allow_html=True,
    )

    for meta in ANIMAL_META.values():
        st.markdown(f"""
        <div class="animal-card">
            <div class="animal-card-top">
                <span class="animal-emoji">{meta['emoji']}</span>
                <div>
                    <div class="animal-name">{meta['name']}</div>
                    <div class="animal-latin">{meta['latin']}</div>
                </div>
            </div>
            <div class="animal-desc">{meta['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.72rem; color:#5f9e78 !important; line-height:1.6;'>"
        "© 2026 Nadya Lahfah - 241712051<br>Praktikum Kecerdasan Buatan</p>",
        unsafe_allow_html=True,
    )

model, classes = load_model()

st.markdown("""
<div class="hero-section">
    <div class="hero-title">Animal-Check AI</div>
    <div class="hero-desc">
        Unggah foto wajah hewan — sistem akan menganalisis dan menampilkan
        probabilitas setiap kelas secara instan.
    </div>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.markdown(f"""
    <div class="status-err">
        <b>⚠️ Model tidak ditemukan!</b><br>
        File <code>{MODEL_PATH}</code> belum ada di folder ini.
        Jalankan notebook training terlebih dahulu, lalu letakkan file
        <code>{MODEL_PATH}</code> di folder yang sama dengan <code>app.py</code>.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

col_left, col_right = st.columns([1.1, 0.9], gap="large")

with col_left:
    st.markdown('<div class="panel-title">Upload Gambar</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="Seret & lepas foto hewan ke sini, atau klik untuk memilih",
        type=["jpg", "jpeg", "png"],
        help="Format: JPG, JPEG, PNG",
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception:
            st.error("File yang diunggah tidak valid. Pastikan format JPG atau PNG.")
            st.stop()

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Pratinjau Gambar</div>', unsafe_allow_html=True)

        st.markdown('<div class="img-preview-wrap">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        w, h = image.size
        st.markdown(
            f"<p style='font-size:0.75rem; color:#9cba9e; margin-top:8px;'>"
            f"{uploaded.name} &nbsp;·&nbsp; {w} × {h} px</p>",
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        run_pred = st.button("Cek Jenis Hewan", type="primary")

    else:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="panel">
            <div class="placeholder">
                <div class="placeholder-icon">🖼️</div>
                <p style="font-size:0.85rem; font-weight:500;">
                    Belum ada gambar yang diunggah
                </p>
                <p style="font-size:0.78rem; margin-top:4px;">
                    Gunakan area upload di atas
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        run_pred = False


with col_right:
    st.markdown('<div class="panel-title">Hasil Prediksi</div>', unsafe_allow_html=True)

    if uploaded is not None and run_pred:
        with st.spinner("Menganalisis gambar..."):
            result = predict(image, model, classes)

        cls   = result["class"]
        conf  = result["confidence"] * 100
        probs = result["all_probs"]
        meta  = ANIMAL_META.get(cls, {
            "emoji": "❓", "name": cls.upper(), "latin": "",
            "bg": "linear-gradient(135deg, #888, #aaa)", "bar_clr": DEFAULT_CLR,
        })

        st.markdown(f"""
        <div class="result-header" style="background: {meta['bg']};">
            <span class="res-emoji">{meta['emoji']}</span>
            <div class="res-class">{meta['name']}</div>
            <div class="res-pct">Keyakinan: <b>{conf:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

        for klass, pct in probs.items():
            km    = ANIMAL_META.get(klass, {})
            clr   = km.get("bar_clr", DEFAULT_CLR)
            width = max(pct, 0.5)
            bold  = "font-weight:800;" if klass == cls else "font-weight:500;"
            extra_clr = f"color:{clr};" if klass == cls else ""
            st.markdown(f"""
            <div class="conf-item">
                <span class="conf-label" style="{bold} {extra_clr}">
                    {klass.capitalize()}
                </span>
                <div class="conf-track">
                    <div class="conf-fill"
                         style="width:{width}%; background:{clr};"></div>
                </div>
                <span class="conf-val" style="{bold} {extra_clr}">{pct:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Interpretasi ──
        if conf >= 80:
            st.markdown(f"""
            <div class="interp interp-ok">
                ✅ Model sangat yakin gambar ini adalah
                <b>{meta['name']}</b> ({conf:.1f}%).
            </div>
            """, unsafe_allow_html=True)
        elif conf >= 55:
            st.markdown(f"""
            <div class="interp interp-warn">
                ⚠️ Model cukup yakin ({conf:.1f}%), namun ada kemungkinan
                kelas lain. Coba foto yang lebih jelas.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="interp interp-danger">
                ❌ Confidence rendah ({conf:.1f}%). Gambar mungkin buram
                atau bukan wajah hewan. Silakan coba gambar lain.
            </div>
            """, unsafe_allow_html=True)

    elif uploaded is not None and not run_pred:
        st.markdown("""
        <div class="placeholder">
            <div class="placeholder-icon">🔬</div>
            <p style="font-size:0.88rem; font-weight:600; color:#2d6a4f;">
                Gambar siap dianalisis!
            </p>
            <p style="font-size:0.78rem; margin-top:4px;">
                Klik <b>Cek Jenis Hewan</b> di sebelah kiri
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="placeholder">
            <div class="placeholder-icon">🐾</div>
            <p style="font-size:0.85rem; font-weight:500;">
                Hasil analisis akan tampil di sini
            </p>
            <p style="font-size:0.78rem; margin-top:4px;">
                Upload gambar terlebih dahulu
            </p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    Animal-Check AI &nbsp;|&nbsp; Nadya Lahfah - 241712051 &nbsp;|&nbsp;
    Praktikum Kecerdasan Buatan
</div>
""", unsafe_allow_html=True)
