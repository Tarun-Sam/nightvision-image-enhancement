"""
NIGHTVISION - Streamlit Web Application

Image Denoising and Quality Enhancement for Low-Light Images Using
Spatial Domain Filters.

Workflow: Upload -> Adjust (sidebar) -> Enhance -> Compare -> Download.
All image processing is done by image_processing.pipeline.enhance_image;
this file only contains the user interface.
"""

import base64
import html
import io
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

from image_processing.pipeline import enhance_image


# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NIGHTVISION - Low-Light Image Enhancement",
    page_icon=":material/contrast:",
    layout="wide",
    initial_sidebar_state="auto",
)


# -----------------------------------------------------------------------------
# Settings: available options and default values
# -----------------------------------------------------------------------------
DENOISE_OPTIONS = {
    "None": "none",
    "Mean Filter": "mean",
    "Median Filter": "median",
    "Gaussian Filter": "gaussian",
}

DENOISE_DESCRIPTIONS = {
    "none": "Off. Grain and noise are left as they are.",
    "mean": "Averages nearby pixels. Simple, but softens edges the most.",
    "median": "Takes the middle value of nearby pixels. Good for isolated bright or dark dots; keeps edges sharper.",
    "gaussian": "A gentle blur that favours the closest pixels. A good general choice for fine grain.",
}

TILE_GRID_OPTIONS = {
    "4 × 4": (4, 4),
    "8 × 8": (8, 8),
    "12 × 12": (12, 12),
}

DEFAULTS = {
    "denoise_label": "Gaussian Filter",
    "kernel_size": 3,
    "gamma": 0.6,
    "use_clahe": True,
    "clip_limit": 2.0,
    "tile_grid_label": "8 × 8",
}

LARGE_IMAGE_MEGAPIXELS = 12.0


# -----------------------------------------------------------------------------
# Styling: modern dark night-vision aesthetic inspired by split-hero photo tools
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.stApp {
    background:
        radial-gradient(ellipse 65% 45% at 15% 25%, rgba(61, 220, 151, 0.08), transparent 70%),
        radial-gradient(ellipse 55% 45% at 85% 20%, rgba(56, 189, 248, 0.07), transparent 70%),
        #0a0e14;
}
.block-container { padding: 1.6rem 2.2rem 2.5rem 2.2rem; max-width: 1280px; }
[data-testid="stSidebarHeader"] { height: 2rem; margin-bottom: 0; padding-top: 0.5rem; }
[data-testid="stSidebarUserContent"] { padding-bottom: 1.2rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.65rem; }
section[data-testid="stSidebar"] hr { margin: 0.45rem 0; border-color: #1f2a38; }

/* Keep the header clear of Streamlit's own top bar */
header[data-testid="stHeader"] { height: 2.5rem; background: transparent; }

/* Centered hero title */
.nv-landing-hero {
    text-align: center;
    padding: 0.6rem 1rem 1.5rem 1rem;
    max-width: 780px;
    margin: 0 auto;
}
.nv-landing-badge {
    display: inline-block;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: #3ddc97;
    background: rgba(61, 220, 151, 0.1);
    border: 1px solid rgba(61, 220, 151, 0.28);
    border-radius: 999px; padding: 0.22rem 0.8rem;
    margin-bottom: 0.75rem;
}
.nv-landing-hero h1 {
    margin: 0; padding: 0;
    font-size: 2.6rem; font-weight: 800; letter-spacing: 0.04em;
    color: #f1f5f9; line-height: 1.15;
}
.nv-landing-hero h1 span { color: #3ddc97; }
.nv-landing-sub {
    margin: 0.65rem auto 0 auto;
    font-size: 0.98rem; color: #94a3b8; line-height: 1.55;
    max-width: 640px;
}

/* Left preview card (Before / After split) */
.nv-preview-card {
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid #222c3a;
    background: #111822;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
}
.nv-preview-card img {
    display: block; width: 100%; height: 340px; object-fit: cover;
}
.nv-pill {
    position: absolute; top: 14px;
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.03em;
    color: #f8fafc; background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 999px; padding: 0.22rem 0.75rem;
}
.nv-pill.before { left: 14px; }
.nv-pill.after { right: 14px; color: #3ddc97; border-color: rgba(61, 220, 151, 0.4); }

/* Right upload card */
.nv-upload-card {
    background: #131922;
    border: 1px solid #222c3a;
    border-radius: 16px;
    padding: 1.4rem 1.4rem 1.1rem 1.4rem;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
}
.nv-upload-inner {
    border: 1.5px dashed #2e3b4e;
    border-radius: 12px;
    padding: 1.4rem 1.2rem 0.9rem 1.2rem;
    text-align: center;
    background: rgba(10, 14, 20, 0.45);
    margin-bottom: 0.85rem;
}
.nv-upload-icon {
    display: inline-flex; align-items: center; justify-content: center;
    width: 48px; height: 48px; border-radius: 999px;
    background: rgba(61, 220, 151, 0.14);
    border: 1px solid rgba(61, 220, 151, 0.35);
    color: #3ddc97; font-size: 1.35rem; margin-bottom: 0.75rem;
}
.nv-upload-title {
    font-size: 1.15rem; font-weight: 700; color: #f1f5f9; margin-bottom: 0.25rem;
}
.nv-upload-sub {
    font-size: 0.86rem; color: #94a3b8; margin-bottom: 0.25rem;
}
.nv-upload-foot {
    text-align: center; font-size: 0.76rem; color: #64748b; margin-top: 0.65rem;
}

/* Sidebar section headings */
.nv-side-sec {
    display: block;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #3ddc97;
    margin: 0.35rem 0 0.15rem 0;
}
.nv-gamma-note {
    font-size: 0.78rem; color: #94a3b8; margin-top: -0.25rem;
}
.nv-gamma-note strong { color: #e2e8f0; }

/* Main-page tuning guide ("Help me choose") */
.nv-guide-wrap {
    margin: 1.25rem 0 0.75rem 0;
}
.nv-guide-card {
    background: #111822;
    border: 1px solid #1f2a38;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    height: 100%;
}
.nv-guide-card .q {
    font-size: 0.85rem; font-weight: 700; color: #3ddc97; margin-bottom: 0.2rem;
}
.nv-guide-card .a {
    font-size: 0.82rem; color: #cbd5e1; line-height: 1.45;
}

/* Dark text on the accent colour keeps primary buttons readable */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p {
    color: #08120e; font-weight: 700;
}

/* File uploader polish */
[data-testid="stFileUploaderDropzone"] {
    background: #0f1620;
    border: 1.5px dashed #2a3b4f;
    border-radius: 10px;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #3ddc97;
}

/* Pipeline strip */
.nv-pipeline {
    background: #0e141d; border: 1px solid #1f2a38; border-radius: 10px;
    padding: 0.65rem 1.1rem; margin: 1.4rem 0 0.6rem 0;
    font-size: 0.82rem; color: #94a3b8;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 0.45rem;
}
.nv-pipeline strong { color: #e6edf3; font-weight: 600; margin-right: 0.25rem; }
.nv-pipe-node {
    background: #16202e; color: #cbd5e1; border: 1px solid #263447;
    border-radius: 6px; padding: 0.16rem 0.6rem; font-size: 0.78rem;
}
.nv-pipe-node.accent { color: #3ddc97; border-color: rgba(61, 220, 151, 0.35); }

/* Workspace header when image is loaded */
.nv-ws-header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #1f2a38; padding-bottom: 0.65rem; margin-bottom: 1rem;
}
.nv-ws-title {
    font-size: 1.25rem; font-weight: 800; letter-spacing: 0.12em; color: #3ddc97;
}
.nv-ws-sub { font-size: 0.85rem; color: #8b9bb0; }

/* File metadata chips */
.nv-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.35rem 0 0.75rem 0; }
.nv-chip {
    background: #111822; border: 1px solid #1f2a38; border-radius: 8px;
    padding: 0.32rem 0.75rem; font-size: 0.85rem; color: #e6edf3;
}
.nv-chip span {
    color: #7e8fa3; font-size: 0.7rem; text-transform: uppercase;
    letter-spacing: 0.08em; margin-right: 0.45rem;
}

/* Info / metric cards */
.nv-section-title {
    font-size: 1.02rem; font-weight: 600; color: #e6edf3;
    margin: 1rem 0 0.5rem 0;
}
.nv-metric-card {
    background: #111822; border: 1px solid #1f2a38; border-radius: 10px;
    padding: 0.7rem 0.95rem; height: 100%;
}
.nv-metric-card .label {
    font-size: 0.7rem; color: #7e8fa3; text-transform: uppercase;
    letter-spacing: 0.08em; margin-bottom: 0.15rem;
}
.nv-metric-card .value { font-size: 0.95rem; font-weight: 600; color: #e6edf3; }

/* Fit images on screen. Both images of a pair share a size, so they stay equal. */
.st-key-viewer [data-testid="stImage"] img {
    max-height: 60vh; object-fit: contain; border-radius: 10px;
}
[data-testid="stFullScreenFrame"] [data-testid="stImage"] img { image-rendering: auto; }

.nv-label {
    font-size: 0.82rem; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; color: #94a3b8;
    border-top: 2px solid #2b3849; padding-top: 0.35rem; margin-bottom: 0.35rem;
}
.nv-label.enhanced { color: #3ddc97; border-top-color: #3ddc97; }
.nv-placeholder {
    background: #0e141d; border: 1.5px dashed #263649; border-radius: 10px;
    color: #94a3b8; min-height: 18rem; padding: 1.5rem;
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; text-align: center; gap: 0.4rem;
}
.nv-placeholder strong { color: #e6edf3; font-size: 0.98rem; }
</style>
"""


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def load_uploaded_image(uploaded_file) -> Optional[np.ndarray]:
    """
    Loads an uploaded image file using Pillow, converts it to 3-channel RGB uint8,
    and returns it as a NumPy array.

    Parameters:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        np.ndarray: (H, W, 3) uint8 RGB array, or None if loading fails.
    """
    try:
        pil_image = Image.open(uploaded_file)
        # Show phone photos the right way up (applies the EXIF rotation tag, if any)
        pil_image = ImageOps.exif_transpose(pil_image)
        # Convert to RGB to ensure 3 channels (handles RGBA, grayscale, indexed modes)
        rgb_image = pil_image.convert("RGB")
        image_array = np.array(rgb_image, dtype=np.uint8)

        if image_array.size == 0 or image_array.ndim != 3 or image_array.shape[2] != 3:
            st.error(
                "This image looks empty or has an unusual format. "
                "Please try a different JPG, PNG or WEBP photo."
            )
            return None

        return image_array
    except UnidentifiedImageError:
        st.error(
            "We couldn't read that file as an image. "
            "Please upload a valid JPG, JPEG, PNG or WEBP file."
        )
        return None
    except Exception as exc:
        st.error(
            "Something went wrong while opening this image. "
            "The file may be damaged or too large. Please try another image."
        )
        with st.expander("Technical details"):
            st.code(str(exc))
        return None


def convert_image_to_png_bytes(image: np.ndarray) -> bytes:
    """
    Encodes an RGB uint8 NumPy image array into PNG bytes for downloading.
    """
    pil_img = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return buffer.getvalue()


def format_file_size(num_bytes: int) -> str:
    """Returns a human-readable file size such as '482 KB' or '3.2 MB'."""
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def describe_settings(settings: dict) -> dict:
    """Turns raw settings into short, readable strings for the interface."""
    if settings["denoise_method"] == "none":
        denoise_text = "None"
    else:
        name = settings["denoise_method"].capitalize()
        k = settings["kernel_size"]
        denoise_text = f"{name} · {k} × {k}"

    if settings["use_clahe"]:
        rows, cols = settings["tile_grid_size"]
        clahe_text = f"Clip {settings['clip_limit']:.1f} · {rows} × {cols} tiles"
    else:
        clahe_text = "Off"

    return {
        "Denoising": denoise_text,
        "Gamma": f"{settings['gamma']:.2f}",
        "CLAHE": clahe_text,
    }


def image_label(text: str, enhanced: bool = False) -> None:
    """Shows the caption above an image."""
    css_class = "nv-label enhanced" if enhanced else "nv-label"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)


def show_image(image) -> None:
    """Shows an image at full column width, as PNG so no JPEG artefacts are added."""
    st.image(image, width="stretch", output_format="PNG")


def show_pair(original, enhanced) -> None:
    """Shows original and enhanced images in two equal columns."""
    left, right = st.columns(2)
    with left:
        image_label("Original (before)")
        show_image(original)
    with right:
        image_label("Enhanced (after)", enhanced=True)
        show_image(enhanced)


def make_split_image(original: np.ndarray, enhanced: np.ndarray, percent: int) -> np.ndarray:
    """
    Builds a display-only before/after picture: original left of the divider,
    enhanced right of it. The stored images are not changed.
    """
    width = original.shape[1]
    split = round(width * percent / 100)
    combined = enhanced.copy()
    combined[:, :split] = original[:, :split]
    if 0 < split < width:
        line = max(1, width // 600)
        combined[:, max(0, split - line):split + line] = 255
    return combined


def crop_region(image: np.ndarray, zoom: int, x_percent: int, y_percent: int):
    """
    Returns the (x0, y0, width, height) of a zoom window inside the image.
    x_percent / y_percent (0-100) choose where the window sits.
    """
    height, width = image.shape[:2]
    win_w = max(1, width // zoom)
    win_h = max(1, height // zoom)
    x0 = int((width - win_w) * x_percent / 100)
    y0 = int((height - win_h) * y_percent / 100)
    return x0, y0, win_w, win_h


def crop_and_enlarge(image: np.ndarray, region: tuple) -> Image.Image:
    """Crops the region and enlarges it with nearest-neighbour so single pixels stay sharp."""
    x0, y0, win_w, win_h = region
    crop = Image.fromarray(image[y0:y0 + win_h, x0:x0 + win_w])
    scale = max(1, 720 // max(win_w, win_h))
    if scale > 1:
        crop = crop.resize((win_w * scale, win_h * scale), Image.NEAREST)
    return crop


def reset_settings() -> None:
    """Callback for the reset button: puts every sidebar control back to its default."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def clear_results() -> None:
    """Removes any stored enhancement result from the session."""
    for key in ("enhanced_image", "enhanced_png", "processed_signature", "elapsed_ms", "used_settings"):
        st.session_state.pop(key, None)


def clear_active_image() -> None:
    """Removes the active uploaded image and any stored enhancement results."""
    st.session_state.pop("active_image", None)
    st.session_state.pop("active_file_info", None)
    clear_results()


def request_enhancement() -> None:
    """Callback for the Enhance button: processing happens before the page is redrawn."""
    st.session_state["run_requested"] = True


# -----------------------------------------------------------------------------
# Sidebar: enhancement settings
# -----------------------------------------------------------------------------
def render_sidebar() -> dict:
    """Draws the settings sidebar and returns the chosen settings as a dict."""
    # Give every control its default value the first time the app opens
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.markdown("### ⚙️ Enhancement Settings")

        # --- Denoising ---
        st.markdown('<div class="nv-side-sec">01 · Denoising</div>', unsafe_allow_html=True)
        denoise_label = st.selectbox(
            "Filter",
            options=list(DENOISE_OPTIONS.keys()),
            key="denoise_label",
            help="None: off. Mean: plain average. Median: middle value, great for speckles. "
                 "Gaussian: weighted blur, natural grain reduction.",
        )
        denoise_method = DENOISE_OPTIONS[denoise_label]

        kernel_size = st.radio(
            "Kernel size",
            options=[3, 5, 7],
            key="kernel_size",
            horizontal=True,
            format_func=lambda k: f"{k} × {k}",
            disabled=(denoise_method == "none"),
            help="Filter window size. Larger kernels remove more noise but soften fine details.",
        )
        st.divider()

        # --- Gamma ---
        st.markdown('<div class="nv-side-sec">02 · Brightness (Gamma)</div>', unsafe_allow_html=True)
        gamma = st.slider(
            "Gamma (γ)",
            min_value=0.3,
            max_value=1.5,
            step=0.05,
            format="%.2f",
            key="gamma",
            help="Below 1.0 brightens shadows, 1.0 leaves brightness unchanged, above 1.0 darkens.",
        )
        if gamma < 1.0:
            effect = "Brightens shadows"
        elif gamma == 1.0:
            effect = "Unchanged"
        else:
            effect = "Darkens image"
        st.markdown(
            f'<div class="nv-gamma-note"><strong>{gamma:.2f} · {effect}</strong> '
            f'(&lt; 1 brightens · &gt; 1 darkens)</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        # --- CLAHE ---
        st.markdown('<div class="nv-side-sec">03 · Local Contrast (CLAHE)</div>', unsafe_allow_html=True)
        use_clahe = st.checkbox(
            "Enable CLAHE",
            key="use_clahe",
            help="Contrast Limited Adaptive Histogram Equalization boosts local detail without over-brightening.",
        )
        clip_limit = st.slider(
            "Clip limit",
            min_value=1.0,
            max_value=4.0,
            step=0.1,
            format="%.1f",
            key="clip_limit",
            disabled=not use_clahe,
            help="Higher values boost local contrast more strongly, but can re-introduce noise.",
        )
        tile_grid_label = st.radio(
            "Tile grid",
            options=list(TILE_GRID_OPTIONS.keys()),
            key="tile_grid_label",
            horizontal=True,
            disabled=not use_clahe,
            help="Divides the image into tiles for local contrast adjustment.",
        )

        st.divider()
        st.button(
            "Reset settings",
            on_click=reset_settings,
            use_container_width=True,
            icon=":material/restart_alt:",
        )

    return {
        "denoise_method": denoise_method,
        "kernel_size": kernel_size,
        "gamma": gamma,
        "use_clahe": use_clahe,
        "clip_limit": clip_limit,
        "tile_grid_size": TILE_GRID_OPTIONS[tile_grid_label],
    }


# -----------------------------------------------------------------------------
# Main page sections
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_demo_split_preview_b64() -> str:
    """
    Creates a 50/50 Before/After split preview image from a local LOL sample
    (or a synthetic dark scene fallback) and returns it as a base64 PNG string.
    """
    sample_path = Path(__file__).parent / "sample_images" / "eval15" / "low" / "1.png"
    if sample_path.exists():
        bgr = cv2.imread(str(sample_path))
        orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        # Fallback synthetic dark gradient scene
        orig_rgb = np.full((340, 520, 3), 24, dtype=np.uint8)
        cv2.circle(orig_rgb, (260, 170), 85, (48, 56, 72), -1)

    enhanced_rgb = enhance_image(
        orig_rgb,
        denoise_method="gaussian",
        kernel_size=3,
        gamma=0.55,
        use_clahe=True,
        clip_limit=2.0,
        tile_grid_size=(8, 8),
    )

    h, w = orig_rgb.shape[:2]
    split = w // 2
    combined = enhanced_rgb.copy()
    combined[:, :split] = orig_rgb[:, :split]

    # Draw crisp vertical divider + center handle circle
    line_half = max(1, w // 320)
    combined[:, split - line_half:split + line_half] = 255
    cv2.circle(combined, (split, h // 2), max(10, w // 36), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(combined, (split, h // 2), max(4, w // 90), (61, 220, 151), -1, cv2.LINE_AA)

    png_bytes = convert_image_to_png_bytes(combined)
    return base64.b64encode(png_bytes).decode("ascii")


def render_landing_hero() -> None:
    """Draws the centered hero title for the landing screen."""
    st.markdown(
        """
<div class="nv-landing-hero">
  <div class="nv-landing-badge">CIE LAB · Spatial Domain Filters</div>
  <h1><span>NIGHTVISION</span> Photo Enhancer</h1>
  <p class="nv-landing-sub">
    Make low-light photos clearer, brighter, and less noisy in seconds.
    NIGHTVISION isolates luminance in CIE LAB space and applies spatial denoising,
    gamma correction, and CLAHE — with no machine learning.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_workspace_header() -> None:
    """Draws a compact top bar once the user is working on an uploaded image."""
    st.markdown(
        """
<div class="nv-ws-header">
  <div class="nv-ws-title">🌙 NIGHTVISION</div>
  <div class="nv-ws-sub">Image Denoising &amp; Quality Enhancement · Spatial Domain Filters</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_pipeline_strip() -> None:
    """Draws a subtle pipeline summary strip."""
    st.markdown(
        """
<div class="nv-pipeline">
  <strong>Processing pipeline:</strong>
  <span class="nv-pipe-node">RGB Input</span> →
  <span class="nv-pipe-node accent">CIE LAB (L* only)</span> →
  <span class="nv-pipe-node">Spatial Filter</span> →
  <span class="nv-pipe-node">Gamma</span> →
  <span class="nv-pipe-node">CLAHE</span> →
  <span class="nv-pipe-node accent">RGB Output</span>
</div>
""",
        unsafe_allow_html=True,
    )


def render_help_guide() -> None:
    """Shows the 'Help me choose' quick-reference tuning guide on the main page."""
    st.markdown('<div class="nv-section-title">Help me choose · Quick tuning guide</div>', unsafe_allow_html=True)

    filter_tips = [
        ("Mean Filter", "Averages nearby pixels. Fast and simple, but softens edges the most."),
        ("Median Filter", "Picks the middle pixel value. Best for salt-and-pepper speckles while keeping edges sharp."),
        ("Gaussian Filter", "Weighted blur favouring nearby pixels. Best all-round choice for low-light grain."),
    ]
    f_cols = st.columns(3)
    for col, (title, desc) in zip(f_cols, filter_tips):
        col.markdown(
            f'<div class="nv-guide-card">'
            f'<div class="q">{html.escape(title)}</div>'
            f'<div class="a">{html.escape(desc)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    tuning_tips = [
        ("Still grainy?", "Increase kernel size (5×5) or lower CLAHE clip limit."),
        ("Details look soft?", "Use a smaller kernel (3×3), or switch to Median."),
        ("Still too dark?", "Lower the Gamma slider (e.g. 0.45–0.55)."),
        ("Washed out?", "Raise Gamma toward 0.80 or lower CLAHE clip limit."),
        ("Patchy or harsh?", "Lower Clip limit (1.2–1.6) or turn CLAHE off."),
    ]
    t_cols = st.columns(len(tuning_tips))
    for col, (q, a) in zip(t_cols, tuning_tips):
        col.markdown(
            f'<div class="nv-guide-card">'
            f'<div class="q">{html.escape(q)}</div>'
            f'<div class="a">{html.escape(a)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_about() -> None:
    """Shows the technical explanation and limitations at the bottom of the page."""
    with st.expander("How NIGHTVISION works"):
        st.markdown(
            """
NIGHTVISION uses traditional image processing, with no machine learning. The image is converted from
RGB to the **CIE LAB** colour space, and only the lightness channel ($L^*$) is filtered,
gamma-corrected and contrast-enhanced. The colour channels are left unchanged.

**Pipeline:** RGB → LAB → denoising filter → gamma correction → CLAHE → RGB

**Limitation:** enhancement makes captured information easier to see. It cannot recreate detail
that the camera never recorded.
"""
        )


def run_enhancement(input_image: np.ndarray, settings: dict, signature: dict) -> None:
    """Calls the processing pipeline and stores the result in the session."""
    with st.spinner("Enhancing image…"):
        try:
            t_start = time.perf_counter()
            result = enhance_image(image=input_image, **settings)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            st.session_state["enhanced_png"] = convert_image_to_png_bytes(result)
            st.session_state["enhanced_image"] = result
            st.session_state["processed_signature"] = signature
            st.session_state["elapsed_ms"] = elapsed_ms
            st.session_state["used_settings"] = dict(settings)
        except Exception as err:
            st.error(
                "The image could not be enhanced. "
                "Try different settings or a smaller image."
            )
            with st.expander("Technical details"):
                st.code(str(err))


def render_action_bar(filename: str, has_result: bool, is_outdated: bool) -> None:
    """Enhance button, a sentence saying what to do next, and the download button."""
    enhance_col, status_col, download_col = st.columns([1.2, 3, 1.4], vertical_alignment="center")
    needs_run = not has_result or is_outdated
    with enhance_col:
        st.button(
            "Enhance",
            key="enhance_button",
            type="primary" if needs_run else "secondary",
            on_click=request_enhancement,
            width="stretch",
        )
    with status_col:
        if not has_result:
            st.markdown("**Next:** press **Enhance** to process this image.")
        elif is_outdated:
            st.markdown(
                ":material/warning: **Settings changed.** The result shown uses the previous "
                "settings. Press **Enhance** to update it."
            )
        else:
            st.markdown(":material/check: **Result is up to date.** Compare below, then download.")
    with download_col:
        if has_result:
            st.download_button(
                label="Download previous PNG" if is_outdated else "Download PNG",
                data=st.session_state["enhanced_png"],
                file_name=f"{Path(filename).stem}_nightvision.png",
                mime="image/png",
                type="secondary" if is_outdated else "primary",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )


def render_comparison(input_image: np.ndarray, enhanced_image: np.ndarray) -> None:
    """Draws the view selector and the chosen comparison view."""
    view = st.radio(
        "View",
        options=["Side by side", "Split slider", "Original only", "Enhanced only", "Zoom into details"],
        horizontal=True,
        key="view",
        label_visibility="collapsed",
    )

    if view == "Side by side":
        show_pair(input_image, enhanced_image)
    elif view == "Split slider":
        percent = st.slider(
            "Divider position (left of the line: original · right: enhanced)",
            0, 100, 50, format="%d%%", key="split_position",
        )
        show_image(make_split_image(input_image, enhanced_image, percent))
    elif view == "Original only":
        image_label("Original (before)")
        show_image(input_image)
    elif view == "Enhanced only":
        image_label("Enhanced (after)", enhanced=True)
        show_image(enhanced_image)
    else:
        render_zoom_view(input_image, enhanced_image)
    st.caption("For full screen, point at an image and use the icon at its top right.")


def render_zoom_view(input_image: np.ndarray, enhanced_image: np.ndarray) -> None:
    """Shows the same zoomed region of both images, side by side."""
    zoom_col, x_col, y_col = st.columns([1, 1.5, 1.5])
    with zoom_col:
        zoom_label = st.radio("Zoom level", ["2×", "4×", "8×"], index=1, horizontal=True, key="zoom_level")
    with x_col:
        x_percent = st.slider("Move left / right", 0, 100, 50, format="%d%%", key="zoom_x")
    with y_col:
        y_percent = st.slider("Move up / down", 0, 100, 50, format="%d%%", key="zoom_y")

    region = crop_region(input_image, int(zoom_label[0]), x_percent, y_percent)
    x0, y0, win_w, win_h = region
    show_pair(crop_and_enlarge(input_image, region), crop_and_enlarge(enhanced_image, region))
    st.caption(f"Showing a {win_w} × {win_h} px area starting at x = {x0}, y = {y0}.")


def render_result_details(enhanced_image: np.ndarray, elapsed_ms: float, used: dict) -> None:
    """Shows metric cards of the size, time and settings that produced the shown result."""
    height, width = enhanced_image.shape[:2]
    if used["denoise_method"] == "none":
        denoising = "None"
    else:
        k = used["kernel_size"]
        denoising = f"{used['denoise_method'].capitalize()} ({k} × {k})"
    if used["use_clahe"]:
        rows, cols = used["tile_grid_size"]
        clahe = f"Clip {used['clip_limit']:.1f} ({rows} × {cols})"
    else:
        clahe = "Off"

    st.markdown('<div class="nv-section-title">Result details</div>', unsafe_allow_html=True)
    cards = {
        "Dimensions": f"{width} × {height} px",
        "Processing time": f"{elapsed_ms:.1f} ms",
        "Denoising": denoising,
        "Gamma": f"{used['gamma']:.2f}",
        "CLAHE": clahe,
    }
    cols = st.columns(len(cards))
    for col, (label, val) in zip(cols, cards.items()):
        col.markdown(
            f'<div class="nv-metric-card">'
            f'<div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(val)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    settings = render_sidebar()

    if "active_image" not in st.session_state:
        render_landing_hero()
        left_col, right_col = st.columns([1.15, 1.0], gap="large")

        with left_col:
            preview_b64 = get_demo_split_preview_b64()
            st.markdown(
                f"""
<div class="nv-preview-card">
  <img src="data:image/png;base64,{preview_b64}" alt="Before and after low-light enhancement preview" />
  <span class="nv-pill before">Before</span>
  <span class="nv-pill after">After</span>
</div>
""",
                unsafe_allow_html=True,
            )

        with right_col:
            st.markdown(
                """
<div class="nv-upload-card">
  <div class="nv-upload-inner">
    <div class="nv-upload-icon">🖼️</div>
    <div class="nv-upload-title">Enhance your image</div>
    <div class="nv-upload-sub">Get a cleaner, brighter version of your low-light photo.</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            landing_file = st.file_uploader(
                "Upload a low-light photo (JPG, JPEG, PNG or WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="landing_uploader",
                label_visibility="collapsed",
                help="Drag a file here or click Browse files. Your image stays in this session only.",
            )
            st.markdown(
                '<div class="nv-upload-foot">Supports JPG, JPEG, PNG &amp; WEBP · Processed locally in your session</div>',
                unsafe_allow_html=True,
            )

        if landing_file is not None:
            loaded = load_uploaded_image(landing_file)
            if loaded is not None:
                clear_results()
                st.session_state["active_image"] = loaded
                st.session_state["active_file_info"] = {
                    "name": landing_file.name,
                    "size": landing_file.size,
                    "file_id": landing_file.file_id,
                }
                st.rerun()
            return

        render_pipeline_strip()
        render_help_guide()
        render_about()
        return

    # --- Workspace mode (an image is loaded) ---
    hdr_col, new_col = st.columns([4.5, 1.2], vertical_alignment="center")
    with hdr_col:
        render_workspace_header()
    with new_col:
        st.button(
            "New image",
            icon=":material/add_photo_alternate:",
            on_click=clear_active_image,
            use_container_width=True,
        )

    input_image = st.session_state["active_image"]
    file_meta = st.session_state["active_file_info"]

    height, width, _ = input_image.shape
    megapixels = width * height / 1_000_000
    file_chips = [
        ("File", file_meta["name"]),
        ("Dimensions", f"{width} × {height} px ({megapixels:.1f} MP)"),
        ("Size", format_file_size(file_meta["size"])),
    ]
    chips_html = "".join(
        f'<div class="nv-chip"><span>{label}</span>{html.escape(val)}</div>'
        for label, val in file_chips
    )
    st.markdown(f'<div class="nv-chips">{chips_html}</div>', unsafe_allow_html=True)
    if megapixels > LARGE_IMAGE_MEGAPIXELS:
        st.warning("This is a large image, so enhancement may take a little longer than usual.")

    # Unique signature of the current file + settings (used to detect outdated results).
    # Settings that have no effect are ignored, so changing them does not flag the result.
    signature = {
        "file_id": file_meta["file_id"],
        "denoise_method": settings["denoise_method"],
        "kernel_size": settings["kernel_size"] if settings["denoise_method"] != "none" else None,
        "gamma": settings["gamma"],
        "use_clahe": settings["use_clahe"],
        "clip_limit": settings["clip_limit"] if settings["use_clahe"] else None,
        "tile_grid_size": settings["tile_grid_size"] if settings["use_clahe"] else None,
    }

    # If a different file was uploaded, drop the result of the old one
    previous = st.session_state.get("processed_signature")
    if previous is not None and previous["file_id"] != signature["file_id"]:
        clear_results()

    if st.session_state.pop("run_requested", False):
        run_enhancement(input_image, settings, signature)

    has_result = "enhanced_image" in st.session_state
    is_outdated = has_result and st.session_state["processed_signature"] != signature
    render_action_bar(file_meta["name"], has_result, is_outdated)

    with st.container(key="viewer"):
        if has_result:
            render_comparison(input_image, st.session_state["enhanced_image"])
        else:
            left, right = st.columns(2)
            with left:
                image_label("Original (before)")
                show_image(input_image)
            with right:
                image_label("Enhanced (after)", enhanced=True)
                st.markdown(
                    '<div class="nv-placeholder">'
                    "<strong>Ready to enhance</strong>"
                    "<span>Click <b>Enhance</b> above to run the pipeline and view the result here.</span>"
                    "</div>",
                    unsafe_allow_html=True,
                )

    if has_result:
        render_result_details(
            st.session_state["enhanced_image"],
            st.session_state["elapsed_ms"],
            st.session_state["used_settings"],
        )
    render_help_guide()
    render_about()


if __name__ == "__main__":
    main()