"""
NIGHTVISION - Streamlit Web Application

Image Denoising and Quality Enhancement for Low-Light Images Using
Spatial Domain Filters.

Workflow: Upload -> Configure (sidebar) -> Enhance -> Compare -> Download.
All image processing is done by image_processing.pipeline.enhance_image;
this file only contains the user interface.
"""

import html
import io
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

from image_processing.pipeline import enhance_image


# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NIGHTVISION - Low-Light Image Enhancement",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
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
    "none": "No smoothing. Sensor noise is left as it is.",
    "mean": "Averages neighbouring pixels. Fast and simple, but softens edges.",
    "median": "Replaces each pixel with its neighbourhood median. Good against speckle noise and keeps edges sharper.",
    "gaussian": "Weighted blur that favours nearby pixels. Smooth, natural-looking noise reduction.",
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
# Styling (kept small: a dark palette, card look and a green "night vision" accent)
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1400px; }

/* Header */
.nv-hero {
    background: linear-gradient(135deg, #0f1a24 0%, #0b0f14 100%);
    border: 1px solid #1f2a37; border-radius: 14px;
    padding: 1.4rem 1.8rem; margin-bottom: 1rem;
}
.nv-hero h1 {
    margin: 0; padding: 0; font-size: 2rem; font-weight: 700;
    letter-spacing: 0.2em; color: #3ddc97;
}
.nv-tagline { margin: 0.35rem 0 0 0; font-size: 1.05rem; color: #e6edf3; }
.nv-project { margin: 0.25rem 0 0 0; font-size: 0.8rem; color: #8b9bb0; }

/* Workflow steps */
.nv-steps { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.2rem; }
.nv-step {
    padding: 0.3rem 0.85rem; border-radius: 999px; font-size: 0.82rem;
    border: 1px solid #1f2a37; color: #8b9bb0; background: #0f141b;
}
.nv-step.done { color: #9fd9bf; border-color: #1f4a3a; }
.nv-step.current { color: #0b0f14; background: #3ddc97; border-color: #3ddc97; font-weight: 600; }

/* Section titles */
.nv-section { font-size: 1.25rem; font-weight: 600; color: #e6edf3; margin: 1.4rem 0 0.15rem 0; }
.nv-hint { font-size: 0.9rem; color: #8b9bb0; margin-bottom: 0.6rem; }

/* Info cards */
.nv-card {
    background: #121821; border: 1px solid #1f2a37; border-radius: 10px;
    padding: 0.7rem 1rem; height: 100%;
}
.nv-card .label { font-size: 0.7rem; color: #8b9bb0; text-transform: uppercase; letter-spacing: 0.08em; }
.nv-card .value { font-size: 1.05rem; font-weight: 600; color: #e6edf3; word-break: break-word; }

/* Image labels above the comparison */
.nv-image-label {
    display: inline-block; font-size: 0.8rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: #9fb0c3; margin-bottom: 0.4rem;
}
.nv-image-label.enhanced { color: #3ddc97; }

/* Compact file info row */
.nv-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.5rem 0 0.2rem 0; }
.nv-chip {
    background: #121821; border: 1px solid #1f2a37; border-radius: 8px;
    padding: 0.35rem 0.8rem; font-size: 0.88rem; color: #e6edf3;
}
.nv-chip span {
    color: #8b9bb0; margin-right: 0.5rem; font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 0.08em;
}

/* How-to cards on the empty state */
.nv-howto { min-height: 9.5rem; }
.nv-howto .num { color: #3ddc97; font-weight: 700; font-size: 1.3rem; }
.nv-howto .title { font-weight: 600; color: #e6edf3; margin: 0.1rem 0 0.2rem 0; }
.nv-howto .text { font-size: 0.88rem; color: #9fb0c3; }

/* Sidebar */
section[data-testid="stSidebar"] .nv-side-title {
    font-size: 0.8rem; font-weight: 700; color: #3ddc97;
    text-transform: uppercase; letter-spacing: 0.1em; margin: 0.6rem 0 0.2rem 0;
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


def info_card(label: str, value: str) -> str:
    """Returns the HTML of one small label/value card."""
    return (
        f'<div class="nv-card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div></div>'
    )


def show_cards(cards: dict) -> None:
    """Shows a row of label/value cards."""
    columns = st.columns(len(cards))
    for column, (label, value) in zip(columns, cards.items()):
        column.markdown(info_card(label, value), unsafe_allow_html=True)


def section_title(title: str, hint: str = "") -> None:
    """Shows a consistent section heading with an optional one-line hint."""
    st.markdown(f'<div class="nv-section">{title}</div>', unsafe_allow_html=True)
    if hint:
        st.markdown(f'<div class="nv-hint">{hint}</div>', unsafe_allow_html=True)


def image_label(text: str, enhanced: bool = False) -> None:
    """Shows the small caption above an image in the comparison."""
    css_class = "nv-image-label enhanced" if enhanced else "nv-image-label"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)


def render_steps(current_step: int) -> str:
    """Returns the HTML for the Upload → Configure → Enhance → Compare → Download strip."""
    steps = ["Upload", "Configure", "Enhance", "Compare", "Download"]
    pills = []
    for number, name in enumerate(steps, start=1):
        if number < current_step:
            css_class = "nv-step done"
        elif number == current_step:
            css_class = "nv-step current"
        else:
            css_class = "nv-step"
        pills.append(f'<span class="{css_class}">{number} · {name}</span>')
    return f'<div class="nv-steps">{"".join(pills)}</div>'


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


# -----------------------------------------------------------------------------
# Sidebar: enhancement settings
# -----------------------------------------------------------------------------
def render_sidebar() -> dict:
    """Draws the settings sidebar and returns the chosen settings as a dict."""
    # Give every control its default value the first time the app opens
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        st.caption("The defaults work well for most dark photos. Adjust only if you want to fine-tune the look.")

        # --- Denoising ---
        st.markdown('<div class="nv-side-title">1 · Denoising</div>', unsafe_allow_html=True)
        denoise_label = st.selectbox(
            "Filter",
            options=list(DENOISE_OPTIONS.keys()),
            key="denoise_label",
            help="A spatial filter that smooths out grainy sensor noise before brightening.",
        )
        denoise_method = DENOISE_OPTIONS[denoise_label]
        st.caption(DENOISE_DESCRIPTIONS[denoise_method])

        kernel_size = st.radio(
            "Kernel size",
            options=[3, 5, 7],
            key="kernel_size",
            horizontal=True,
            format_func=lambda k: f"{k} × {k}",
            disabled=(denoise_method == "none"),
            help="Size of the filter window. Larger windows remove more noise but also blur fine detail.",
        )

        # --- Gamma ---
        st.markdown('<div class="nv-side-title">2 · Brightness (Gamma)</div>', unsafe_allow_html=True)
        gamma = st.slider(
            "Gamma (γ)",
            min_value=0.3,
            max_value=1.5,
            step=0.05,
            key="gamma",
            help="Reshapes brightness. Below 1.0 lifts dark areas, 1.0 changes nothing, above 1.0 darkens the image.",
        )
        if gamma < 1.0:
            st.caption(f"γ = {gamma:.2f}: **brightens** shadows. Lower values brighten more.")
        elif gamma == 1.0:
            st.caption("γ = 1.00: **no change** to brightness.")
        else:
            st.caption(f"γ = {gamma:.2f}: **darkens** the image. Use values below 1 for low-light photos.")

        # --- CLAHE ---
        st.markdown('<div class="nv-side-title">3 · Local Contrast (CLAHE)</div>', unsafe_allow_html=True)
        use_clahe = st.checkbox(
            "Enable CLAHE",
            key="use_clahe",
            help="Boosts contrast region by region, so details in dark areas stand out without over-brightening the rest.",
        )
        clip_limit = st.slider(
            "Clip limit",
            min_value=1.0,
            max_value=4.0,
            step=0.1,
            key="clip_limit",
            disabled=not use_clahe,
            help="How strongly contrast may be boosted. Higher values give punchier detail but can bring back noise.",
        )
        tile_grid_label = st.radio(
            "Tile grid",
            options=list(TILE_GRID_OPTIONS.keys()),
            key="tile_grid_label",
            horizontal=True,
            disabled=not use_clahe,
            help="The image is split into a grid of tiles. More tiles adapt to smaller local areas.",
        )
        if not use_clahe:
            st.caption("CLAHE is off. Only gamma will change contrast.")

        st.divider()
        st.button("↺ Reset to defaults", on_click=reset_settings, use_container_width=True)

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
    """Draws the title banner."""
    st.markdown(
        """
<div class="nv-hero">
<h1>🌙 NIGHTVISION</h1>
<p class="nv-tagline">Brighten dark photos and reduce noise with classic spatial-domain filters. No machine learning involved.</p>
<p class="nv-project">Image Denoising and Quality Enhancement for Low-Light Images Using Spatial Domain Filters</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_getting_started() -> None:
    """Shows short instructions for first-time users (empty state)."""
    section_title("How it works", "Four quick steps. Nothing is stored; your image stays in this session.")
    steps = [
        ("1", "Upload", "Drop a dark or noisy photo (JPG, PNG or WEBP) in the box above."),
        ("2", "Configure", "Optional: tune denoising, gamma and CLAHE in the sidebar. Defaults are a good start."),
        ("3", "Enhance", "Press <b>Enhance image</b> and wait a moment while the image is processed."),
        ("4", "Compare & download", "Check original vs enhanced, zoom into details, then save a PNG."),
    ]
    for column, (number, title, text) in zip(st.columns(len(steps)), steps):
        column.markdown(
            f'<div class="nv-card nv-howto"><div class="num">{number}</div>'
            f'<div class="title">{title}</div><div class="text">{text}</div></div>',
            unsafe_allow_html=True,
        )


def render_about() -> None:
    """Shows the technical explanation and limitations at the bottom of the page."""
    st.divider()
    with st.expander("ℹ️ How NIGHTVISION works"):
        st.markdown(
            """
NIGHTVISION enhances low-light photographs by reducing sensor noise and recovering contrast
without machine learning. Processing works in the **CIE LAB** colour space: only the lightness
channel ($L^*$) is filtered, gamma-corrected and contrast-enhanced, so the original colours are preserved.

**Pipeline:** RGB → LAB → denoising filter → gamma correction → CLAHE → RGB
"""
        )
        st.info(
            "**Sensor limitations:** spatial filters and contrast enhancement restore visibility from the pixels "
            "that were captured. They cannot recreate detail that the camera never recorded."
        )


def render_comparison(input_image: np.ndarray, enhanced_image: np.ndarray, filename: str) -> None:
    """Draws the main comparison area: view switch, download button and images."""
    heading_col, download_col = st.columns([3, 1])
    with heading_col:
        section_title("Compare results", "Hover over an image and use the expand icon to view it full screen.")
    with download_col:
        st.write("")  # small spacer so the button lines up with the heading
        st.write("")
        st.download_button(
            label="⬇ Download enhanced (PNG)",
            data=st.session_state["enhanced_png"],
            file_name=f"{Path(filename).stem}_nightvision.png",
            mime="image/png",
            type="primary",
            use_container_width=True,
        )

    view = st.radio(
        "View",
        options=["Side by side", "Original only", "Enhanced only", "Zoom into details"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Side by side":
        col_orig, col_enh = st.columns(2)
        with col_orig:
            image_label("Original")
            st.image(input_image, use_container_width=True)
        with col_enh:
            image_label("Enhanced", enhanced=True)
            st.image(enhanced_image, use_container_width=True)

    elif view == "Original only":
        image_label("Original")
        st.image(input_image, use_container_width=True)

    elif view == "Enhanced only":
        image_label("Enhanced", enhanced=True)
        st.image(enhanced_image, use_container_width=True)

    else:
        render_zoom_view(input_image, enhanced_image)


def render_zoom_view(input_image: np.ndarray, enhanced_image: np.ndarray) -> None:
    """Shows the same zoomed region of both images, side by side."""
    zoom_col, x_col, y_col = st.columns([1, 1.5, 1.5])
    with zoom_col:
        zoom_label = st.radio("Zoom level", ["2×", "4×", "8×"], index=1, horizontal=True, key="zoom_level")
    with x_col:
        x_percent = st.slider("Horizontal position", 0, 100, 50, key="zoom_x", help="Move the zoom window left or right.")
    with y_col:
        y_percent = st.slider("Vertical position", 0, 100, 50, key="zoom_y", help="Move the zoom window up or down.")

    zoom = int(zoom_label[0])
    region = crop_region(input_image, zoom, x_percent, y_percent)
    x0, y0, win_w, win_h = region

    col_orig, col_enh = st.columns(2)
    with col_orig:
        image_label("Original")
        st.image(crop_and_enlarge(input_image, region), use_container_width=True)
    with col_enh:
        image_label("Enhanced", enhanced=True)
        st.image(crop_and_enlarge(enhanced_image, region), use_container_width=True)
    st.caption(f"Showing a {win_w} × {win_h} px area starting at x = {x0}, y = {y0}.")


def render_results_summary(enhanced_image: np.ndarray, elapsed_ms: float, used_settings: dict) -> None:
    """Shows dimensions, processing time and the parameters that produced the result."""
    section_title("Result details", "The settings below are the ones used for the enhanced image shown above.")
    height, width = enhanced_image.shape[:2]
    cards = {
        "Dimensions": f"{width} × {height} px",
        "Processing time": f"{elapsed_ms:.1f} ms",
    }
    cards.update(describe_settings(used_settings))
    show_cards(cards)


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    settings = render_sidebar()
    render_header()
    steps_slot = st.empty()  # filled in later, once we know which step the user is on

    # --- Upload ---
    section_title("Upload your image", "Best results with dark or grainy photos. Accepted formats: JPG, JPEG, PNG, WEBP.")
    uploaded_file = st.file_uploader(
        "Drag and drop an image, or click Browse files",
        type=["jpg", "jpeg", "png", "webp"],
        help="Pick a colour photo from your computer. It is processed in this session only.",
    )

    if uploaded_file is None:
        # Clear previous state if the file is removed
        clear_results()
        steps_slot.markdown(render_steps(1), unsafe_allow_html=True)
        render_getting_started()
        render_about()
        return

    input_image = load_uploaded_image(uploaded_file)
    if input_image is None:
        steps_slot.markdown(render_steps(1), unsafe_allow_html=True)
        return

    height, width, _ = input_image.shape
    megapixels = width * height / 1_000_000

    file_info = {
        "File": uploaded_file.name,
        "Dimensions": f"{width} × {height} px ({megapixels:.1f} MP)",
        "Size": format_file_size(uploaded_file.size),
    }
    chips = "".join(
        f'<div class="nv-chip"><span>{label}</span>{html.escape(value)}</div>'
        for label, value in file_info.items()
    )
    st.markdown(f'<div class="nv-chips">{chips}</div>', unsafe_allow_html=True)
    if megapixels > LARGE_IMAGE_MEGAPIXELS:
        st.warning("This is a large image, so enhancement may take a little longer than usual.")

    # Unique signature of the current file + settings (used to detect outdated results)
    current_signature = {
        "filename": uploaded_file.name,
        "filesize": uploaded_file.size,
        "shape": input_image.shape,
        "denoise_method": settings["denoise_method"],
        "kernel_size": settings["kernel_size"] if settings["denoise_method"] != "none" else None,
        "gamma": settings["gamma"],
        "use_clahe": settings["use_clahe"],
        "clip_limit": settings["clip_limit"] if settings["use_clahe"] else None,
        "tile_grid_size": settings["tile_grid_size"] if settings["use_clahe"] else None,
    }

    # If a different file was uploaded, drop the result of the old one
    previous_signature = st.session_state.get("processed_signature")
    if previous_signature is not None:
        if (
            previous_signature.get("filename") != current_signature["filename"]
            or previous_signature.get("filesize") != current_signature["filesize"]
        ):
            clear_results()

    has_result = st.session_state.get("enhanced_image") is not None
    is_outdated = has_result and st.session_state.get("processed_signature") != current_signature

    # --- Enhance ---
    section_title("Enhance", "Adjust the settings in the sidebar, then press the button.")
    button_col, summary_col = st.columns([1, 3])
    with button_col:
        button_label = "✨ Enhance image" if not has_result else "🔄 Enhance again"
        enhance_clicked = st.button(button_label, type="primary", use_container_width=True)
    with summary_col:
        current = describe_settings(settings)
        st.caption(
            "**Current settings:** "
            + "  ·  ".join(f"{name}: {value}" for name, value in current.items())
        )

    if enhance_clicked:
        with st.spinner("Enhancing your image: converting to LAB, filtering, adjusting gamma and contrast..."):
            try:
                t_start = time.perf_counter()
                enhanced_result = enhance_image(
                    image=input_image,
                    denoise_method=settings["denoise_method"],
                    kernel_size=settings["kernel_size"],
                    gamma=settings["gamma"],
                    use_clahe=settings["use_clahe"],
                    clip_limit=settings["clip_limit"],
                    tile_grid_size=settings["tile_grid_size"],
                )
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                # Keep the result, the PNG for download and the settings used
                st.session_state["enhanced_image"] = enhanced_result
                st.session_state["enhanced_png"] = convert_image_to_png_bytes(enhanced_result)
                st.session_state["processed_signature"] = current_signature
                st.session_state["elapsed_ms"] = elapsed_ms
                st.session_state["used_settings"] = dict(settings)
                has_result = True
                is_outdated = False
                st.toast(f"Enhancement finished in {elapsed_ms:.0f} ms", icon="✅")
            except Exception as err:
                st.error(
                    "Sorry, the image could not be enhanced. "
                    "Please try different settings or another image."
                )
                with st.expander("Technical details"):
                    st.code(str(err))
                steps_slot.markdown(render_steps(3), unsafe_allow_html=True)
                return

    # --- Compare & Download ---
    if not has_result:
        steps_slot.markdown(render_steps(3), unsafe_allow_html=True)
        section_title("Preview", "This is your original image. Press **Enhance image** to see the result next to it.")
        st.image(input_image, use_container_width=True)
        render_about()
        return

    steps_slot.markdown(render_steps(4), unsafe_allow_html=True)

    if is_outdated:
        st.warning(
            "**Your settings have changed since the last enhancement.** "
            "The result below still uses the previous settings. Press **Enhance again** to apply the new ones."
        )

    enhanced_image = st.session_state["enhanced_image"]
    render_comparison(input_image, enhanced_image, uploaded_file.name)
    render_results_summary(
        enhanced_image,
        st.session_state.get("elapsed_ms", 0.0),
        st.session_state["used_settings"],
    )
    render_about()


if __name__ == "__main__":
    main()