import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from tensorflow import keras

st.set_page_config(page_title="SignSense — Spell a Word", page_icon="📝", layout="wide")

# ── session state ─────────────────────────────────────────────
if "letters" not in st.session_state:
    st.session_state["letters"] = []

@st.cache_resource
def get_model():
    return keras.models.load_model("sign_language_cnn.h5")

model  = get_model()
LABELS = list("ABCDEFGHIKLMNOPQRSTUVWXY")

def preprocess(f):
    img = Image.open(f).convert("L")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageOps.autocontrast(img)
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1), img

# ── page ──────────────────────────────────────────────────────
st.title("📝 Spell a Word — ASL Sign Language")
st.caption("Upload one letter at a time → click Add → word builds below")
st.divider()

left, right = st.columns(2, gap="large")

# ── LEFT: upload ──────────────────────────────────────────────
with left:
    st.subheader("Step 1 — Upload Letter Sign")
    f = st.file_uploader(
        "Upload hand sign image",
        type=["jpg","jpeg","png"],
        label_visibility="collapsed"
    )

    det_letter = None

    if f is not None:
        st.image(f, width=250, caption="Uploaded image")
        arr, _ = preprocess(f)
        probs  = model.predict(arr, verbose=0)[0]
        idx    = int(np.argmax(probs))
        det_letter = LABELS[idx]
        conf   = float(probs[idx]) * 100

        st.markdown("---")
        st.subheader(f"Detected:  **{det_letter}**  ({conf:.1f}%)")
        st.markdown("---")

    st.subheader("Step 2 — Add or Clear")
    b1, b2 = st.columns(2)

    with b1:
        label = f"➕ Add  '{det_letter}'" if det_letter else "➕ Add Letter"
        if st.button(label, use_container_width=True, type="primary"):
            if det_letter:
                st.session_state["letters"].append(det_letter)
            else:
                st.warning("Upload a letter image first!")

    with b2:
        if st.button("🗑 Clear Word", use_container_width=True):
            st.session_state["letters"] = []

# ── RIGHT: word display ───────────────────────────────────────
with right:
    st.subheader("Step 3 — Word Being Spelled")

    letters = st.session_state["letters"]

    if len(letters) == 0:
        st.info("Letters will appear here as you add them.\n\nTry spelling: H → E → L → L → O")
    else:
        # show individual letters as big metrics
        full_word = "".join(letters)

        # display each letter in columns of 6
        chunk_size = 6
        for i in range(0, len(letters), chunk_size):
            chunk = letters[i:i+chunk_size]
            cols  = st.columns(len(chunk))
            for j, ch in enumerate(chunk):
                with cols[j]:
                    st.metric(
                        label = f"#{i+j+1}",
                        value = ch
                    )

        st.divider()

        # big word display — pure streamlit, no HTML
        st.subheader("Full Word:")
        st.markdown(f"# {full_word}")
        st.caption(f"{len(letters)} letter{'s' if len(letters)!=1 else ''} spelled so far")

        st.divider()
        if st.button("🗑 Clear Word", key="clear2", use_container_width=True):
            st.session_state["letters"] = []

st.divider()
st.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9d/"
    "Sign_language_of_the_United_States_-_Fingerspelling.jpg/"
    "800px-Sign_language_of_the_United_States_-_Fingerspelling.jpg",
    width=500, caption="ASL Alphabet Reference"
)