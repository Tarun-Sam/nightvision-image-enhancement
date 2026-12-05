"""
NIGHTVISION - Streamlit Web Application

Image Denoising and Quality Enhancement for Low-Light Images Using
Spatial Domain Filters.

Workflow: Upload -> Adjust (sidebar) -> Enhance -> Compare -> Download.
All image processing is done by image_processing.pipeline.enhance_image;
this file only contains the user interface.
"""

import io
import time
from pathlib import Path
from typing import Optional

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
# Styling: only what the theme in .streamlit/config.toml cannot express
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.block-container { padding: 1.5rem 1.5rem 2rem 1.5rem; max-width: 1800px; }
[data-testid="stSidebarHeader"] { height: 2rem; margin-bottom: 0; padding-top: 0.5rem; }
[data-testid="stSidebarUserContent"] { padding-bottom: 1rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.4rem; }
section[data-testid="stSidebar"] hr { margin: 0.25rem 0; }

/* Keep the header clear of Streamlit's own top bar */
header[data-testid="stHeader"] { height: 2.5rem; background: transparent; }
.nv-header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 1rem;
    border-bottom: 1px solid #3a3c40; padding-bottom: 0.4rem; margin-top: 0.75rem; }
.nv-header [role="heading"] { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.12em; }
.nv-header span { color: #a9abb0; font-size: 0.9rem; }

/* Dark text on the accent colour keeps primary buttons readable */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p { color: #101512; font-weight: 600; }

/* Fit images on screen. Both images of a pair share a size, so they stay equal. */
.st-key-viewer [data-testid="stImage"] img { max-height: 60vh; object-fit: contain; }
[data-testid="stFullScreenFrame"] [data-testid="stImage"] img { image-rendering: auto; }

.nv-label { font-size: 0.9rem; font-weight: 600; border-top: 2px solid #6b6e74; padding-top: 0.25rem; }
.nv-label.enhanced { border-top-color: #7aae93; }
.nv-placeholder {
    border: 1px dashed #55585e; color: #a9abb0; min-height: 16rem; padding: 1rem;
    display: flex; align-items: center; justify-content: center; text-align: center;
}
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
        st.markdown("#### Enhancement settings")

        # --- Denoising ---
        st.markdown("**Denoising** · reduces grain")
        denoise_label = st.selectbox(
            "Filter",
            options=list(DENOISE_OPTIONS.keys()),
            key="denoise_label",
            help="Mean: plain average. Median: middle value, good for speckles. "
                 "Gaussian: weighted average, natural-looking.",
        )
        denoise_method = DENOISE_OPTIONS[denoise_label]
        st.caption(DENOISE_DESCRIPTIONS[denoise_method])

        kernel_size = st.radio(
            "Kernel size (area blended)",
            options=[3, 5, 7],
            key="kernel_size",
            horizontal=True,
            format_func=lambda k: f"{k} × {k}",
            disabled=(denoise_method == "none"),
            help="How many neighbouring pixels the filter looks at.",
        )
        st.caption("Larger removes more noise but may blur details.")
        st.divider()

        # --- Gamma ---
        st.markdown("**Brightness (Gamma)**")
        gamma = st.slider(
            "Gamma value",
            min_value=0.3,
            max_value=1.5,
            step=0.05,
            format="%.2f",
            key="gamma",
            help="Mainly changes dark and middle tones. Pure black and pure white stay put.",
        )
        if gamma < 1.0:
            effect = "brightens the image"
        elif gamma == 1.0:
            effect = "no change"
        else:
            effect = "darkens the image"
        st.caption(f"**{gamma:.2f}: {effect}.** Below 1 brightens, above 1 darkens.")
        st.divider()

        # --- CLAHE ---
        st.markdown("**Local contrast (CLAHE)**")
        use_clahe = st.checkbox(
            "Enable CLAHE",
            key="use_clahe",
            help="Contrast Limited Adaptive Histogram Equalization.",
        )
        st.caption("Makes details easier to see in each part of the image.")
        clip_limit = st.slider(
            "Clip limit (higher = stronger)",
            min_value=1.0,
            max_value=4.0,
            step=0.1,
            format="%.1f",
            key="clip_limit",
            disabled=not use_clahe,
            help="Higher gives stronger detail but can make noise visible again.",
        )
        tile_grid_label = st.radio(
            "Tile grid (image sections)",
            options=list(TILE_GRID_OPTIONS.keys()),
            key="tile_grid_label",
            horizontal=True,
            disabled=not use_clahe,
            help="The image is divided into this many sections.",
        )
        st.caption("More tiles adjust contrast over smaller areas.")

        st.button("Reset settings", on_click=reset_settings, width="stretch",
                  icon=":material/restart_alt:")

        with st.expander("Help me choose"):
            st.markdown(
                """
**Filters:** *Mean* takes a plain average, *Median* takes the middle value (good for speckles),
*Gaussian* gives closer pixels more weight (smooth, natural).

- **Still grainy?** Try a larger kernel size.
- **Details look soft?** Use a smaller kernel size, or Median.
- **Still too dark?** Lower the gamma value.
- **Washed out?** Raise the gamma value or lower the clip limit.
- **Patchy or harsh?** Lower the clip limit or turn CLAHE off.
"""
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
def render_header() -> None:
    """Draws the compact application header."""
    st.markdown(
        '<div class="nv-header"><div role="heading" aria-level="1">NIGHTVISION</div>'
        "<span>Low-light image denoising and enhancement</span></div>",
        unsafe_allow_html=True,
    )


def render_getting_started() -> None:
    """Shows short instructions for first-time users (empty state)."""
    st.markdown("**Start by choosing an image above.**")
    st.markdown(
        """
1. **Upload** a dark or grainy photo (JPG, PNG or WEBP).
2. **Adjust** the settings on the left if you wish. This is optional.
3. Press **Enhance**.
4. **Compare** the original with the result, and zoom in to check details.
5. **Download** the enhanced image as a PNG.
"""
    )
    st.caption(
        "On a narrow screen, open the settings with the arrow button at the top left."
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
    """Compact table of the size, time and settings that produced the shown result."""
    height, width = enhanced_image.shape[:2]
    if used["denoise_method"] == "none":
        denoising = "None"
    else:
        k = used["kernel_size"]
        denoising = f"{used['denoise_method'].capitalize()}, {k} × {k} kernel"
    if used["use_clahe"]:
        rows, cols = used["tile_grid_size"]
        clahe = f"Clip {used['clip_limit']:.1f}, {rows} × {cols} tiles"
    else:
        clahe = "Off"

    st.markdown("**Result details**")
    st.markdown(
        f"""
| Dimensions | Processing time | Denoising | Gamma | CLAHE |
|---|---|---|---|---|
| {width} × {height} px | {elapsed_ms:.1f} ms | {denoising} | {used['gamma']:.2f} | {clahe} |
"""
    )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    settings = render_sidebar()
    render_header()

    uploaded_file = st.file_uploader(
        "Image to enhance (JPG, JPEG, PNG or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Drag a file here or use the Upload button. Choosing a new file replaces the current one.",
    )

    if uploaded_file is None:
        clear_results()
        render_getting_started()
        render_about()
        return

    input_image = load_uploaded_image(uploaded_file)
    if input_image is None:
        clear_results()
        return

    height, width, _ = input_image.shape
    megapixels = width * height / 1_000_000
    # st.text shows the file name literally, so unusual names cannot change the layout
    st.text(
        f"{uploaded_file.name}  ·  {width} × {height} px ({megapixels:.1f} MP)  ·  "
        f"{format_file_size(uploaded_file.size)}"
    )
    if megapixels > LARGE_IMAGE_MEGAPIXELS:
        st.warning("This is a large image, so enhancement may take a little longer than usual.")

    # Unique signature of the current file + settings (used to detect outdated results).
    # Settings that have no effect are ignored, so changing them does not flag the result.
    signature = {
        "file_id": uploaded_file.file_id,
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
    render_action_bar(uploaded_file.name, has_result, is_outdated)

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
                    '<div class="nv-placeholder">The enhanced image will appear here<br>'
                    "after you press Enhance.</div>",
                    unsafe_allow_html=True,
                )

    if has_result:
        render_result_details(
            st.session_state["enhanced_image"],
            st.session_state["elapsed_ms"],
            st.session_state["used_settings"],
        )
    render_about()


if __name__ == "__main__":
    main()