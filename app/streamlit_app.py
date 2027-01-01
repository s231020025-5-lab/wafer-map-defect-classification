"""Wafer map defect dashboard. Run from the project folder: streamlit run app/streamlit_app.py"""
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Streamlit only adds app/ to the path, and src/ is next to it

from src.data import CLASSES, WAFER_COLOURS, resize_map  # noqa: E402
from src.inputs import InvalidWaferError, read_wafer  # noqa: E402

TITLE = "Wafer Map Defect Pattern Classification"
GITHUB_URL = "https://github.com/s231020025-5-lab/wafer-map-defect-classification"
LOW_CONFIDENCE = 0.60

CLASS_NOTES = {
    "Center": "Defects are concentrated in the middle of the wafer. Often linked to uneven deposition or polishing pressure.",
    "Donut": "Defects form a ring around a cleaner centre. Often linked to uneven resist coating or development.",
    "Edge-Loc": "Defects are grouped at one part of the edge. Often linked to uneven heating or wafer-edge handling.",
    "Edge-Ring": "Defects follow the whole wafer edge. Often linked to etching or temperature differences at the edge.",
    "Loc": "Defects form a local cluster away from the edge. Often linked to particles or a local process fault.",
    "Near-full": "Almost every die has failed. This normally points to a serious process failure.",
    "Random": "Defects are spread with no clear pattern. Often linked to general contamination.",
    "Scratch": "Defects form a line. Often caused by mechanical contact during handling or polishing.",
    "none": "No systematic defect pattern was found. Single failed dies can still be present.",
}

st.set_page_config(page_title=TITLE, page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def load_predictor():
    """Load once per server. The first call is slow, so it is done here, not on the first wafer."""
    import keras
    from src.inference import make_predictor, timed_predict
    predictor = make_predictor(keras.models.load_model(ROOT / "models" / "best_model.keras", compile=False))
    timed_predict(predictor, np.zeros((64, 64), dtype=np.uint8))
    return predictor


@st.cache_data
def load_samples():
    with np.load(ROOT / "app" / "samples.npz") as data:
        return data["maps"], data["labels"]


@st.cache_data
def load_model_info():
    return json.loads((ROOT / "models" / "best_model.json").read_text(encoding="utf-8"))


def predict(wafer):
    from src.inference import timed_predict
    return timed_predict(load_predictor(), resize_map(wafer))


def wafer_image(wafer, size=384):
    colours = np.array(WAFER_COLOURS, dtype=np.uint8)[resize_map(wafer)]
    return Image.fromarray(colours).resize((size, size), Image.Resampling.NEAREST)


def as_npy(wafer):
    buffer = io.BytesIO()
    np.save(buffer, wafer)
    return buffer.getvalue()


def as_png(wafer):
    buffer = io.BytesIO()
    Image.fromarray(np.array([0, 127, 255], dtype=np.uint8)[wafer]).save(buffer, format="PNG")
    return buffer.getvalue()


def probability_chart(probabilities):
    table = pd.DataFrame({"Class": CLASSES, "Probability": probabilities})
    table["Predicted"] = table["Probability"] == table["Probability"].max()
    base = alt.Chart(table).encode(
        y=alt.Y("Class:N", sort="-x", title=None),
        x=alt.X("Probability:Q", axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1]),
                # A little over 100% leaves room for the label of a full bar.
                scale=alt.Scale(domain=[0, 1.15], nice=False)),
        tooltip=["Class", alt.Tooltip("Probability:Q", format=".2%")],
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.Predicted", alt.value("#257de0"), alt.value("#9dc8f7")))
    labels = base.mark_text(align="left", dx=5, color="#808080").encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + labels).properties(height=300)


def show_result(wafer, true_label=None):
    # Streamlit runs every click in a new thread, where the first call is slower. One
    # untimed call first gives the same warmed-up timing as in the evaluation notebook.
    predict(wafer)
    probabilities, milliseconds = predict(wafer)
    best = int(probabilities.argmax())
    predicted, confidence = CLASSES[best], float(probabilities[best])

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.image(wafer_image(wafer), width=384)
        st.caption(f"Light blue = good die, red = defective die, grey = outside the wafer. "
                   f"Original size {wafer.shape[0]}×{wafer.shape[1]}, the model sees 64×64.")
    with right:
        # The class gets its own row: three columns cut the values off in a narrow window.
        st.metric("Predicted class", predicted)
        columns = st.columns(2)
        columns[0].metric("Confidence", f"{confidence:.1%}")
        columns[1].metric("Inference time", f"{milliseconds:.1f} ms")
        if true_label is not None:
            if CLASSES[true_label] == predicted:
                st.success(f"Correct. The true label is **{CLASSES[true_label]}**.", icon="✅")
            else:
                st.error(f"Incorrect. The true label is **{CLASSES[true_label]}**.", icon="❌")
        if confidence < LOW_CONFIDENCE:
            st.warning("Low confidence. An engineer should check this wafer.", icon="⚠️")
        st.altair_chart(probability_chart(probabilities), width="stretch")
        st.info(f"**{predicted}:** {CLASS_NOTES[predicted]}")


def upload_tab():
    st.write("Upload a wafer map that the model has never seen.")
    file = st.file_uploader("Wafer map (.npy, .png or .jpg, up to 5 MB)")
    with st.expander("What should the file look like?"):
        st.markdown(
            "- **.npy:** a 2-D array with 0 = outside the wafer, 1 = good die, 2 = defective die.\n"
            "- **.png / .jpg:** black = outside, grey = good die, white = defective die. "
            "The dashboard colours also work. Crop away axes and titles.\n\n"
            "No file ready? Open the **Unseen samples** tab and download one.")
    if file is None:
        return
    try:
        wafer = read_wafer(file.name, file.getvalue())
    except InvalidWaferError as error:
        st.error(f"**Invalid input.** {error}", icon="🚫")
        return
    show_result(wafer)


def samples_tab():
    maps, labels = load_samples()
    st.write(f"{len(maps)} wafers picked at random from the **test set**. They were not used for training.")
    if "sample" not in st.session_state:
        st.session_state.sample = 0

    def pick_random():
        st.session_state.sample = int(np.random.default_rng().integers(len(maps)))

    def pick_from_lists():
        of_class = np.flatnonzero(labels == CLASSES.index(st.session_state.sample_class))
        number = min(st.session_state.sample_number, len(of_class))
        st.session_state.sample = int(of_class[number - 1])

    # Keep both lists in step with the wafer shown, also after the random button.
    current = st.session_state.sample
    of_class = np.flatnonzero(labels == labels[current])
    st.session_state.sample_class = CLASSES[labels[current]]
    st.session_state.sample_number = int(np.flatnonzero(of_class == current)[0]) + 1

    columns = st.columns([2, 1, 1], vertical_alignment="bottom")
    columns[0].selectbox("True class", CLASSES, key="sample_class", on_change=pick_from_lists)
    columns[1].selectbox("Wafer number", range(1, len(of_class) + 1), key="sample_number", on_change=pick_from_lists)
    columns[2].button("Random wafer", on_click=pick_random, width="stretch")

    show_result(maps[current], int(labels[current]))

    name = f"wafer_{CLASSES[labels[current]]}_{st.session_state.sample_number}"
    st.write("Download this wafer to try the upload tab:")
    downloads = st.columns([1, 1, 4])
    downloads[0].download_button("⬇ .npy", as_npy(maps[current]), f"{name}.npy")
    downloads[1].download_button("⬇ .png", as_png(maps[current]), f"{name}.png", "image/png")


def batch_tab():
    maps, labels = load_samples()
    st.write("Classify many wafers at once.")
    source = st.radio("Wafers to test", ["All unseen samples", "My files"], horizontal=True)
    rows = []
    if source == "All unseen samples":
        if not st.button(f"Classify {len(maps)} wafers", type="primary"):
            return
        progress = st.progress(0.0)
        for i, (wafer, label) in enumerate(zip(maps, labels)):
            probabilities, milliseconds = predict(wafer)
            rows.append({"Wafer": i + 1, "True class": CLASSES[label],
                         "Predicted class": CLASSES[probabilities.argmax()],
                         "Confidence": float(probabilities.max()), "Time (ms)": milliseconds})
            progress.progress((i + 1) / len(maps))
        progress.empty()
    else:
        for file in st.file_uploader("Wafer maps", accept_multiple_files=True):
            try:
                probabilities, milliseconds = predict(read_wafer(file.name, file.getvalue()))
                rows.append({"File": file.name, "Predicted class": CLASSES[probabilities.argmax()],
                             "Confidence": float(probabilities.max()), "Time (ms)": milliseconds})
            except InvalidWaferError as error:
                # Shown above the table, where a long message is not cut off.
                st.error(f"**{file.name}:** {error}", icon="🚫")
        if not rows:
            return

    table = pd.DataFrame(rows)
    if "True class" in table:
        correct = table["True class"] == table["Predicted class"]
        table.insert(3, "Correct", correct)
        columns = st.columns(3)
        columns[0].metric("Correct", f"{correct.sum()} of {len(table)}")
        columns[1].metric("Accuracy on these samples", f"{correct.mean():.1%}")
        columns[2].metric("Mean inference time", f"{table['Time (ms)'].mean():.1f} ms")
        st.caption("These samples have about the same number of wafers per class. The full test set is mostly "
                   "'none', so its accuracy (see Model comparison) is a different number.")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Confidence": st.column_config.NumberColumn(format="percent"),
        "Time (ms)": st.column_config.NumberColumn(format="%.1f")})


def models_tab(info):
    st.write("Three models were trained on the same data and tested on the same unseen test set. "
             f"**{info['display_name']}** was chosen for this dashboard.")
    comparison = ROOT / "results" / "comparison_table.csv"
    if not comparison.exists():
        st.info("The comparison table is not available.")
        return
    columns = ["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "CPU ms/image", "Size (MB)",
               "Parameters"]
    decimals = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(pd.read_csv(comparison)[columns], hide_index=True, width="stretch", column_config={
        **{name: decimals for name in columns[1:5]},
        "Parameters": st.column_config.NumberColumn(format="localized")})
    st.caption("Macro scores average all nine classes equally. They matter more than accuracy here, because most "
               "wafers are 'none' and a model that always answers 'none' would still get a high accuracy.")


def sidebar():
    with st.sidebar:
        st.header("About")
        st.markdown(
            "**Dataset:** [WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), "
            "real wafer maps from semiconductor fabs (CC0 licence).\n\n"
            f"**Classes ({len(CLASSES)}):** {', '.join(CLASSES)}")
        if GITHUB_URL:
            st.link_button("Source code on GitHub", GITHUB_URL)
        st.caption("Student project for IMJ41203 Artificial Intelligence, UniMAP. "
                   "The notes about causes are general and do not replace a process investigation.")


def main():
    st.title(TITLE)
    required = [ROOT / "models" / "best_model.keras", ROOT / "models" / "best_model.json", ROOT / "app" / "samples.npz"]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        st.error(f"The dashboard is not ready. Missing files: {', '.join(missing)}. Run notebook 05 first.")
        st.stop()

    info = load_model_info()
    st.write("Finds the defect pattern on a semiconductor wafer map with a deep learning model, "
             "to support faster inspection and yield improvement.")
    st.caption(f"Model: **{info['display_name']}** · test accuracy {info['test_accuracy']:.1%} · "
               f"test macro F1 {info['test_macro_f1']:.3f}")
    sidebar()
    upload, samples, batch, models = st.tabs(["Upload a wafer", "Unseen samples", "Batch test", "Model comparison"])
    with upload:
        upload_tab()
    with samples:
        samples_tab()
    with batch:
        batch_tab()
    with models:
        models_tab(info)


main()
