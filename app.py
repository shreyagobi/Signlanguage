import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from tensorflow import keras

st.set_page_config(
    page_title = "SignSense AI",
    page_icon  = "🤟",
    layout     = "wide"
)

# ── session state ─────────────────────────────────────────────
if "letters" not in st.session_state:
    st.session_state.letters = []
if "current_letter" not in st.session_state:
    st.session_state.current_letter = None

# ── load model ────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return keras.models.load_model("sign_language_cnn.h5")

model  = get_model()
LABELS = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]

# ── preprocess ────────────────────────────────────────────────
def preprocess(f):
    img = Image.open(f).convert("L")
    w, h = img.size
    s    = min(w, h)
    img  = img.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))
    img  = ImageEnhance.Contrast(img).enhance(2.0)
    img  = ImageOps.autocontrast(img)
    img  = img.resize((28, 28), Image.LANCZOS)
    arr  = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1), img

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@400;500&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#0a0a0f;color:#e8e8f0}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:2rem 3rem}
[data-testid="stSidebar"]{background:#111118!important;border-right:1px solid #2a2a3a}
[data-testid="stSidebar"] *{color:#c8c8d8!important}
div[data-testid="stMetricValue"]{color:#4f8ef7!important;font-family:'Space Mono',monospace!important}
</style>
""", unsafe_allow_html=True)

# ── sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:.5rem 0 .5rem'>
        <div style='font-family:Space Mono,monospace;font-size:20px;
                    font-weight:700;color:#fff'>🤟 SignSense AI</div>
        <div style='font-size:12px;color:#6666aa;margin-top:4px'>
            ASL Letter Recognition
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**Model Stats**")
    st.metric("Test Accuracy", "99.96%")
    st.metric("Parameters",    "~394 K")
    st.metric("Classes",       "24 Letters")
    st.metric("Input Size",    "28 × 28")

    st.divider()
    st.markdown("**CNN Architecture**")
    st.markdown("""
    Input (28×28×1)
    → Conv2D(32) + BN + Pool
    → Conv2D(64) + BN + Pool
    → Conv2D(128) + BN
    → Flatten → Dense(256)
    → Dropout(0.5)
    → Dense(24, Softmax)
    """)

    st.divider()
    st.markdown("**Tips for Best Results**")
    st.markdown("""
    - Plain white background
    - Hand centered in frame
    - Good lighting
    - No shadows on hand
    - Use dataset images for 100% accuracy
    """)

# ── hero banner ───────────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#1a1a2e,#0f3460);
            border:1px solid #2a2a4a;border-radius:16px;
            padding:2rem 2.5rem;margin-bottom:1.5rem'>
    <div style='font-family:Space Mono,monospace;font-size:2rem;
                font-weight:700;color:#fff'>
        Sign<span style='color:#4f8ef7'>Sense</span> AI
    </div>
    <div style='color:#8888aa;margin-top:6px;font-size:14px'>
        CNN-powered ASL hand sign recognition &nbsp;·&nbsp;
        99.96% accuracy &nbsp;·&nbsp;
        TensorFlow + Streamlit
    </div>
</div>
""", unsafe_allow_html=True)

# ── tabs ──────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔤  Single Letter Prediction",
                       "📝  Spell a Word"])

# ════════════════════════════════════════════════════════════
# TAB 1 — single letter
# ════════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("Upload Hand Sign")
        f1 = st.file_uploader(
            "Choose image",
            type=["jpg","jpeg","png"],
            key="tab1_upload",
            label_visibility="collapsed"
        )
        if f1:
            st.image(f1, caption="Your uploaded image", width=280)

        st.divider()
        st.markdown("##### ASL Alphabet Reference")
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9d/"
            "Sign_language_of_the_United_States_-_Fingerspelling.jpg/"
            "800px-Sign_language_of_the_United_States_-_Fingerspelling.jpg",
            width=400,
            caption="ASL Alphabet A to Z"
        )

    with c2:
        st.subheader("Prediction Result")
        if not f1:
            st.markdown("""
            <div style='background:#111118;border:2px dashed #2a2a3a;
                        border-radius:16px;padding:3rem;text-align:center;
                        color:#3a3a5a;margin-top:1rem'>
                <div style='font-size:48px'>🤟</div>
                <div style='font-family:Space Mono,monospace;
                            font-size:13px;letter-spacing:1px;
                            margin-top:12px'>
                    UPLOAD AN IMAGE TO BEGIN
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            arr, img28 = preprocess(f1)
            probs = model.predict(arr, verbose=0)[0]
            top3  = np.argsort(probs)[::-1][:3]
            ltr   = LABELS[top3[0]]
            conf  = probs[top3[0]] * 100

            # confidence badge
            if conf >= 80:
                badge_color = "#4ade80"
                badge_bg    = "#0d2e1a"
                badge_text  = "High Confidence"
            elif conf >= 50:
                badge_color = "#fbbf24"
                badge_bg    = "#2e2000"
                badge_text  = "Medium Confidence"
            else:
                badge_color = "#f87171"
                badge_bg    = "#2e0d0d"
                badge_text  = "Low Confidence"

            st.markdown(f"""
            <div style='background:#111118;border:1px solid #2a2a3a;
                        border-radius:20px;padding:2rem;text-align:center;
                        margin-bottom:1rem;position:relative;overflow:hidden'>
                <div style='position:absolute;top:0;left:0;right:0;height:3px;
                            background:linear-gradient(90deg,#4f8ef7,#7c3aed)'>
                </div>
                <div style='font-size:10px;letter-spacing:2px;color:#4f8ef7;
                            font-family:Space Mono,monospace;margin-bottom:8px'>
                    PREDICTED LETTER
                </div>
                <div style='font-family:Space Mono,monospace;font-size:96px;
                            font-weight:700;color:#fff;line-height:1'>
                    {ltr}
                </div>
                <div style='color:#8888aa;margin:8px 0 12px'>
                    Confidence:
                    <span style='color:#4f8ef7;font-weight:600;
                                 font-family:Space Mono,monospace'>
                        {conf:.2f}%
                    </span>
                </div>
                <span style='background:{badge_bg};color:{badge_color};
                             padding:4px 14px;border-radius:20px;
                             font-size:12px;font-weight:500'>
                    {badge_text}
                </span>
            </div>
            """, unsafe_allow_html=True)

            # top 3 bars
            st.markdown("##### Top 3 Predictions")
            for i in top3:
                col_a, col_b = st.columns([1, 5])
                col_a.markdown(f"### {LABELS[i]}")
                col_b.progress(
                    float(probs[i]),
                    text=f"{probs[i]*100:.2f}%"
                )

            # what model saw
            st.divider()
            st.markdown("##### What the model received")
            mc1, mc2 = st.columns([1, 2])
            mc1.image(img28, width=112, caption="28×28 grayscale")
            mc2.markdown("""
            Your image was processed as:
            - Converted to **grayscale**
            - Center **cropped** to square
            - Contrast **enhanced ×2**
            - Resized to **28 × 28 px**
            - Normalized to **[0, 1]**
            """)

# ════════════════════════════════════════════════════════════
# TAB 2 — spell a word
# ════════════════════════════════════════════════════════════
with tab2:
    st.info(
        "📌 How to use: Upload a letter sign → "
        "model detects it → click **Add to Word** → "
        "upload next letter → full word builds on the right!"
    )

    left, right = st.columns(2, gap="large")

    # ── LEFT COLUMN ───────────────────────────────────────
    with left:
        st.subheader("Upload Letter Sign")

        f2 = st.file_uploader(
            "Upload letter",
            type=["jpg","jpeg","png"],
            key="tab2_upload",
            label_visibility="collapsed"
        )

        # predict as soon as file is uploaded
        if f2 is not None:
            st.image(f2, caption="Uploaded image", width=220)

            arr2, _  = preprocess(f2)
            p2       = model.predict(arr2, verbose=0)[0]
            di       = int(np.argmax(p2))
            det_ltr  = LABELS[di]
            det_conf = float(p2[di]) * 100

            # save to session state so button can use it
            st.session_state.current_letter = det_ltr

            st.markdown(f"""
            <div style='background:#111118;border:2px solid #4f8ef7;
                        border-radius:14px;padding:1.5rem;
                        text-align:center;margin:1rem 0'>
                <div style='font-size:10px;letter-spacing:2px;
                            color:#4f8ef7;
                            font-family:Space Mono,monospace;
                            margin-bottom:6px'>
                    DETECTED LETTER
                </div>
                <div style='font-family:Space Mono,monospace;
                            font-size:72px;font-weight:700;
                            color:#ffffff;line-height:1'>
                    {det_ltr}
                </div>
                <div style='color:#8888aa;font-size:13px;margin-top:6px'>
                    {det_conf:.1f}% confidence
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # reset current letter when no file
            st.session_state.current_letter = None
            st.markdown("""
            <div style='background:#111118;border:2px dashed #2a2a3a;
                        border-radius:14px;padding:2rem;text-align:center;
                        color:#3a3a5a;margin:1rem 0'>
                <div style='font-size:36px'>📷</div>
                <div style='font-size:12px;margin-top:8px;
                            font-family:Space Mono,monospace;letter-spacing:1px'>
                    UPLOAD A HAND SIGN
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── ADD and CLEAR buttons ─────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)

        btn1, btn2 = st.columns(2)

        cur = st.session_state.current_letter

        with btn1:
            if st.button(
                f"➕  Add  '{cur}'  to Word" if cur else "➕  Add to Word",
                key              = "add_word_btn",
                use_container_width = True,
                type             = "primary"
            ):
                if cur is not None:
                    st.session_state.letters.append(cur)
                    # keep current_letter so button label stays correct
                else:
                    st.warning("Please upload a letter image first!")

        with btn2:
            if st.button(
                "🗑  Clear Word",
                key              = "clear_word_btn",
                use_container_width = True
            ):
                st.session_state.letters       = []
                st.session_state.current_letter = None

    # ── RIGHT COLUMN — word display ───────────────────────
    with right:
        st.subheader("Word Being Spelled")

        # read from session state AFTER button logic above
        buf = st.session_state.letters

        if len(buf) == 0:
            st.markdown("""
            <div style='background:#111118;border:2px dashed #2a2a3a;
                        border-radius:16px;padding:4rem 2rem;
                        text-align:center;min-height:260px;
                        display:flex;flex-direction:column;
                        align-items:center;justify-content:center;
                        color:#3a3a5a'>
                <div style='font-size:44px;margin-bottom:14px'>📝</div>
                <div style='font-family:Space Mono,monospace;
                            font-size:13px;letter-spacing:1px'>
                    WORD APPEARS HERE
                </div>
                <div style='font-size:11px;margin-top:10px;color:#2a2a3a'>
                    Upload H → Add → Upload E → Add →
                    Upload L → Add → Upload L → Add →
                    Upload O → Add
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # build letter boxes HTML
            boxes = ""
            for i, ch in enumerate(buf):
                is_last = (i == len(buf) - 1)
                border  = "#4f8ef7" if is_last else "#2a2a4a"
                bg      = "#0d1a3e" if is_last else "#1a1a2e"
                color   = "#4f8ef7" if is_last else "#ffffff"
                boxes  += f"""
                <div style='display:inline-flex;
                            align-items:center;
                            justify-content:center;
                            width:52px;height:60px;
                            margin:5px;
                            border-radius:10px;
                            border:2px solid {border};
                            background:{bg};
                            font-family:Space Mono,monospace;
                            font-size:24px;font-weight:700;
                            color:{color}'>
                    {ch}
                </div>"""

            full_word = "".join(buf)
            count     = len(buf)

            st.markdown(f"""
            <div style='background:#111118;border:1px solid #2a2a3a;
                        border-radius:20px;padding:2rem;min-height:260px'>

                <div style='font-size:11px;letter-spacing:2px;
                            color:#4f8ef7;
                            font-family:Space Mono,monospace;
                            margin-bottom:14px'>
                    {count} LETTER{'S' if count != 1 else ''} ADDED
                </div>

                <div style='line-height:1;margin-bottom:1.5rem'>
                    {boxes}
                </div>

                <hr style='border:none;border-top:1px solid #2a2a3a;
                           margin:1.2rem 0'>

                <div style='font-size:11px;letter-spacing:2px;
                            color:#4f8ef7;
                            font-family:Space Mono,monospace;
                            margin-bottom:10px'>
                    FULL WORD
                </div>

                <div style='font-family:Space Mono,monospace;
                            font-size:52px;font-weight:700;
                            letter-spacing:8px;color:#ffffff;
                            word-break:break-all;line-height:1.2'>
                    {full_word}
                </div>

                <div style='font-size:12px;color:#6666aa;margin-top:14px'>
                    {count} letter{'s' if count != 1 else ''} spelled —
                    keep uploading to complete the word
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── reference chart ───────────────────────────────────
    st.divider()
    st.markdown("##### ASL Alphabet Reference")
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9d/"
        "Sign_language_of_the_United_States_-_Fingerspelling.jpg/"
        "800px-Sign_language_of_the_United_States_-_Fingerspelling.jpg",
        width=600,
        caption="ASL Alphabet A to Z"
    )

# ── bottom sections ───────────────────────────────────────────
st.divider()
st.subheader("How it Works")
h1, h2, h3, h4 = st.columns(4)
h1.info("**Step 1**\nUpload a hand sign photo")
h2.info("**Step 2**\nImage resized to 28×28 grayscale")
h3.info("**Step 3**\nCNN extracts features across 3 Conv layers")
h4.info("**Step 4**\nSoftmax outputs letter + confidence %")

st.divider()
st.subheader("Real World Impact")
r1, r2, r3 = st.columns(3)
r1.success("**70M+** deaf people in India who can benefit")
r2.success("**$0** hardware cost vs $300+ depth cameras")
r3.success("**99.96%** accuracy on 7,172 test samples")