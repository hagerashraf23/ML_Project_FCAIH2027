import importlib.util
import warnings
import cv2
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
CLEANER_PATH = ROOT / "Text classfication" / "text_cleaning.py"

def _safe_load(path):
    try:
        return joblib.load(path), None
    except Exception as e:  # missing file or sklearn version mismatch
        return None, f"{type(e).__name__}: {e}"


lr_model, lr_error = _safe_load(MODELS_DIR / "lr_model.joblib")
knn_model, knn_error = _safe_load(MODELS_DIR / "knn_model.joblib")
text_model, text_error = _safe_load(MODELS_DIR / "c_final_pipeline (1).pkl")

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_MODEL_PATH = (
    PROJECT_DIR / "Image classfication" / "image_model.pkl"
)

image_model, image_error = (
    _safe_load(IMAGE_MODEL_PATH)
    if IMAGE_MODEL_PATH.exists()
    else (None, "Image model not found.")
)

_spec = importlib.util.spec_from_file_location("text_cleaning", CLEANER_PATH)
_cleaner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cleaner)
clean_single = _cleaner.clean_single

_matches = pd.read_csv(DATA_DIR / "matches.csv")
VENUES = sorted(_matches["venue"].dropna().unique().tolist())
DAYS = [d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        if d in set(_matches["day"].dropna())]
FORMATIONS = _matches["formation"].dropna().value_counts().index.tolist()  # most common first


def predict_xg(sh, dist, pkatt, venue, day, formation):
    if lr_model is None and knn_model is None:
        raise gr.Error(f"xG models could not be loaded. {lr_error}")
    if sh is None or dist is None or pkatt is None:
        raise gr.Error("Please fill Shots, Distance and Penalty Attempts.")
    if not (venue and day and formation):
        raise gr.Error("Please choose Venue, Day and Formation.")

    row = pd.DataFrame([{
        "sh": sh, "dist": dist, "pkatt": pkatt,
        "venue": venue, "day": day, "formation": formation,
    }])

    def _fmt(model, error):
        if model is None:
            return f"unavailable ({error})"
        return f"**{max(float(model.predict(row)[0]), 0.0):.2f}**"  # xG can't be negative

    return (
        "# Expected Goals (xG)\n\n"
        f"- **Linear Regression:** {_fmt(lr_model, lr_error)}\n"
        f"- **KNN:** {_fmt(knn_model, knn_error)}"
    )


def predict_text(text):
    if text_model is None:
        raise gr.Error(f"Text model could not be loaded. {text_error}")
    cleaned = clean_single(text or "")
    if not cleaned:
        raise gr.Error("Please enter some text (English) to classify.")
    probs = text_model.predict_proba([cleaned])[0]
    return {cls: float(p) for cls, p in zip(text_model.classes_, probs)}



IMAGE_CLASSES = ["Volleyball", "Shuttlecock", "Bowling Ball", "Baseball"]


def extract_features(img):
    import cv2
    from skimage.feature import hog

    # Convert image to grayscale for shape features
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 255.0

    shape_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # Extract color features using HSV histogram
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    color_feat = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 4, 4],
        [0, 180, 0, 256, 0, 256]
    ).flatten()

    color_feat /= color_feat.sum()

    return np.hstack([shape_feat, color_feat])


def predict_image(img):
    if image_model is None:
        raise gr.Error(f"Image model is not available. {image_error}")

    if img is None:
        raise gr.Error("Please upload an image first.")

    # Convert PIL image to OpenCV BGR format
    arr = np.array(img.convert("RGB"))
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # Resize to the same size used during training
    arr = cv2.resize(arr, (128, 128))

    # Extract HOG + HSV Color features
    features = extract_features(arr)

    # Predict using the trained SVM pipeline
    prediction = image_model.predict([features])[0]
    return IMAGE_CLASSES[int(prediction)]



theme = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Cairo"), "sans-serif"],
   radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#070b14",
    body_background_fill_dark="#070b14",
    background_fill_primary="#0f172a",
    background_fill_primary_dark="#0f172a",
    background_fill_secondary="#0b1220",
    background_fill_secondary_dark="#0b1220",

    body_text_color="#f1f5f9",
    body_text_color_dark="#f1f5f9",
    body_text_color_subdued="#7dd3fc",
    body_text_color_subdued_dark="#7dd3fc",

    block_border_color="#1e3a8a",
    block_border_color_dark="#1e3a8a",
    block_title_text_color="#7dd3fc",
    block_title_text_color_dark="#7dd3fc",

    button_primary_background_fill="#a3e635",
    button_primary_background_fill_dark="#a3e635",
    button_primary_background_fill_hover="#bef264",
    button_primary_background_fill_hover_dark="#bef264",
    button_primary_text_color="#070b14",
    button_primary_text_color_dark="#070b14",

    button_secondary_background_fill="#2563eb",
    button_secondary_background_fill_dark="#2563eb",
    button_secondary_background_fill_hover="#3b82f6",
    button_secondary_background_fill_hover_dark="#3b82f6",
    button_secondary_text_color="white",
    button_secondary_text_color_dark="white",
)
css = """
.block, .gr-block, .gradio-container .prose {
    overflow: visible !important;
}
* {
    scrollbar-width: none;
}
*::-webkit-scrollbar {
    display: none;
}
"""
with gr.Blocks(theme=theme, css=css) as demo:

    
    def show_numerical():
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(variant="primary"),
            gr.update(variant="secondary"),
            gr.update(variant="secondary")
        )


    def show_image():
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(variant="secondary"),
            gr.update(variant="primary"),
            gr.update(variant="secondary")
        )


    def show_text():
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(variant="secondary"),
            gr.update(variant="secondary"),
            gr.update(variant="primary")
        )

    gr.Markdown(
        "# <span style='color:#a3e635; text-shadow:0 0 12px #a3e635; font-size:1.5em; vertical-align:middle'>⚡︎</span> Sport INFO")
    gr.Markdown(" MACHINE LEARNING PREDICTION APP")
    gr.Markdown("_________________________________________________________________________________________________________________________________________________")
    gr.Markdown("# welcome to the Sport INFO App") 
    gr.Markdown(" This is a simple app to provide information about various sports.")
    gr.Markdown("## Choose your prediction type")
    gr.Markdown("---")

  
    with gr.Row():

        with gr.Column(scale=1):
                gr.Markdown("### MAIN MENU")

                numerical_btn = gr.Button(
                    "📊 Numerical",
                    variant="primary"
                )

                image_btn = gr.Button(
                    "🖼️ Image",
                    variant="secondary"
                )

                text_btn = gr.Button(
                    "📝 Text",
                    variant="secondary"
                )

        
        with gr.Column(scale=4):

            with gr.Column(visible=True) as numerical_page:

                gr.Markdown("""
                ## 📊 Numerical Prediction
                Predict Expected Goals (xG) based on match statistics.
                """)

                gr.Markdown("### 📈 Match Statistics")

                with gr.Row():
                    sh_input = gr.Number(
                        label="Shots (sh)",
                        precision=0,
                        minimum=0,
                        placeholder="Enter number of shots"
                    )

                    dist_input = gr.Number(
                        label="Distance (dist)",
                        minimum=0,
                        placeholder="Enter distance"
                    )

                pkatt_input = gr.Number(
                    label="Penalty Attempts (pkatt)",
                    precision=0,
                    minimum=0,
                    placeholder="Enter penalty attempts"
                )

                gr.Markdown("### ⚽ Match Details")

                with gr.Row():
                    venue_input = gr.Dropdown(
                        choices=VENUES,
                        value=VENUES[0],
                        label="Venue",
                        interactive=True
                    )

                    day_input = gr.Dropdown(
                        choices=DAYS,
                        value="Sat" if "Sat" in DAYS else DAYS[0],
                        label="Day",
                        interactive=True
                    )

                formation_input = gr.Dropdown(
                    choices=FORMATIONS,
                    value=FORMATIONS[0],
                    label="Formation",
                    interactive=True
                )

                numerical_predict_btn = gr.Button(
                    "⚡ Predict xG",
                    variant="primary"
                )

                numerical_output = gr.Markdown(
                    "# Expected Goals (xG)\n\n- **Linear Regression:** --\n- **KNN:** --"
                )

            with gr.Column(visible=False) as image_page:

                gr.Markdown("## 🖼️ Sports Ball Classification")
                gr.Markdown("Upload an image to identify the type of sports ball.")

                gr.Markdown("### Upload Your Image")

                image_input = gr.Image(
                    label="Choose an Image",
                    type="pil"
                )

                predict_btn = gr.Button(
                    "🔍 Predict",
                    variant="primary"
                )

                gr.Markdown("### Prediction Result")

                prediction_output = gr.Label(
                    label="Predicted Class",
                    num_top_classes=3
                )

            with gr.Column(visible=False) as text_page:

                gr.Markdown("## 📝 Sports Text Classification")
                gr.Markdown("Enter your text below to classify it.")

                gr.Markdown("### Enter Your Text")

                text_input = gr.Textbox(
                    label="Your Text",
                    placeholder="Type or paste your text here...",
                    lines=5
                )

                text_predict_btn = gr.Button(
                    "🔍 Predict",
                    variant="primary"
                )

                gr.Markdown("### Prediction Result")

                text_prediction_output = gr.Label(
                    label="Predicted Class"
                )


    numerical_btn.click(
        fn=show_numerical,
        outputs=[
            numerical_page, image_page, text_page,
            numerical_btn, image_btn, text_btn
        ]
    )

    image_btn.click(
        fn=show_image,
        outputs=[
            numerical_page, image_page, text_page,
            numerical_btn, image_btn, text_btn
        ]
    )

    text_btn.click(
        fn=show_text,
        outputs=[
            numerical_page, image_page, text_page,
            numerical_btn, image_btn, text_btn
        ]
    )

    numerical_predict_btn.click(
        fn=predict_xg,
        inputs=[sh_input, dist_input, pkatt_input,
                venue_input, day_input, formation_input],
        outputs=numerical_output
    )

    predict_btn.click(
        fn=predict_image,
        inputs=image_input,
        outputs=prediction_output
    )

    text_predict_btn.click(
        fn=predict_text,
        inputs=text_input,
        outputs=text_prediction_output
    )


if __name__ == "__main__":
    demo.launch()