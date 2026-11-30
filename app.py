"""
NIGHTVISION - Streamlit Web Application

Image Denoising and Quality Enhancement for Low-Light Surveillance
Applications Using Spatial Domain Filters.
"""

import io
import time
from typing import Optional, Tuple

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
# Helper Functions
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
            st.error("Uploaded image has invalid dimensions. Please upload a valid 2D colour image.")
            return None

        return image_array
    except UnidentifiedImageError:
        st.error("Unable to identify image file. Please upload a valid JPG, JPEG, PNG, or WEBP file.")
        return None
    except Exception as exc:
        st.error(f"Error loading image: {str(exc)}")
        return None


def convert_image_to_png_bytes(image: np.ndarray) -> bytes:
    """
    Encodes an RGB uint8 NumPy image array into PNG bytes for downloading.
    """
    pil_img = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return buffer.getvalue()


# -----------------------------------------------------------------------------
# Main Application Layout
# -----------------------------------------------------------------------------
def main():
    # --- Header Section ---
    st.title("🌙 NIGHTVISION")
    st.subheader("Image Denoising and Quality Enhancement for Low-Light Images Using Spatial Domain Filters")
    st.markdown(
        """
        NIGHTVISION enhances low-light photographs and surveillance imagery by reducing sensor noise
        and recovering dynamic contrast without machine learning. Processing operates directly in the
        **CIE LAB** colour space: isolating the luminance ($L^*$) channel for spatial filtering,
        non-linear gamma correction, and adaptive histogram equalization while preserving chromatic fidelity.
        """
    )

    st.info(
        "💡 **Note on Sensor Limitations**: Spatial domain filters and contrast enhancement restore visibility "
        "and tonal distribution from captured pixel data. They cannot reconstruct optical information that was never "
        "recorded by the camera sensor."
    )

    # --- Sidebar: Enhancement Controls ---
    st.sidebar.header("⚙️ Enhancement Settings")

    # 1. Denoising Method Selection
    denoise_options = {
        "None": "none",
        "Mean Filter": "mean",
        "Median Filter": "median",
        "Gaussian Filter": "gaussian",
    }
    denoise_label = st.sidebar.selectbox(
        "Denoising Filter",
        options=list(denoise_options.keys()),
        index=3,  # Default: Gaussian Filter
        help="Spatial filter applied to the lightness channel to suppress sensor noise.",
    )
    denoise_method = denoise_options[denoise_label]

    # 2. Kernel Size Selection
    is_filter_disabled = denoise_method == "none"
    kernel_size = st.sidebar.selectbox(
        "Kernel Size",
        options=[3, 5, 7],
        index=0,  # Default: 3
        disabled=is_filter_disabled,
        help="Filter window dimension (k x k). Larger kernels provide stronger smoothing but may blur fine edges. Disabled when filter is 'None'.",
    )

    st.sidebar.markdown("---")

    # 3. Gamma Correction Slider
    st.sidebar.subheader("🔆 Luminance Scaling")
    gamma = st.sidebar.slider(
        "Gamma (γ)",
        min_value=0.3,
        max_value=1.5,
        value=0.6,
        step=0.05,
        help="Non-linear power-law scaling on luminance. γ < 1.0 brightens dark regions, γ = 1.0 leaves luminance unchanged, and γ > 1.0 darkens the image.",
    )
    if gamma < 1.0:
        st.sidebar.caption(f"🔍 Current γ = {gamma:.2f}: **Brightens** dark shadows and underexposed areas.")
    elif gamma == 1.0:
        st.sidebar.caption("🔍 Current γ = 1.00: **Identity** (no brightness alteration).")
    else:
        st.sidebar.caption(f"🔍 Current γ = {gamma:.2f}: **Darkens** highlights and midtones.")

    st.sidebar.markdown("---")

    # 4, 5, 6. CLAHE Controls
    st.sidebar.subheader("📊 Local Contrast (CLAHE)")
    use_clahe = st.sidebar.checkbox(
        "Enable CLAHE",
        value=True,
        help="Contrast Limited Adaptive Histogram Equalization boosts local contrast while suppressing noise over-amplification.",
    )

    if use_clahe:
        clip_limit = st.sidebar.slider(
            "CLAHE Clip Limit",
            min_value=1.0,
            max_value=4.0,
            value=2.0,
            step=0.1,
            help="Threshold for contrast limiting. Higher values increase local contrast but may amplify remaining noise.",
        )

        tile_grid_options = {
            "4 × 4": (4, 4),
            "8 × 8": (8, 8),
            "12 × 12": (12, 12),
        }
        tile_grid_label = st.sidebar.selectbox(
            "CLAHE Tile Grid",
            options=list(tile_grid_options.keys()),
            index=1,  # Default: 8x8
            help="Grid dimensions for local contextual tiles. Smaller grids adapt to smaller local areas.",
        )
        tile_grid_size = tile_grid_options[tile_grid_label]
    else:
        clip_limit = 2.0
        tile_grid_size = (8, 8)
        st.sidebar.caption("CLAHE is disabled. Global contrast will rely on Gamma scaling only.")

    # --- Image Upload Section ---
    st.markdown("### 📤 1. Image Upload")
    uploaded_file = st.file_uploader(
        "Upload a low-light photograph (JPG, JPEG, PNG, or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Select a colour image from your local system.",
    )

    if uploaded_file is None:
        st.info("Please upload an image above to begin enhancement.")
        # Clear previous state if file is removed
        if "enhanced_image" in st.session_state:
            del st.session_state["enhanced_image"]
        if "processed_signature" in st.session_state:
            del st.session_state["processed_signature"]
        return

    # Load and validate image
    input_image = load_uploaded_image(uploaded_file)
    if input_image is None:
        return

    height, width, channels = input_image.shape

    # Define unique signature for current input and configuration
    current_signature = {
        "filename": uploaded_file.name,
        "filesize": uploaded_file.size,
        "shape": input_image.shape,
        "denoise_method": denoise_method,
        "kernel_size": kernel_size if denoise_method != "none" else None,
        "gamma": gamma,
        "use_clahe": use_clahe,
        "clip_limit": clip_limit if use_clahe else None,
        "tile_grid_size": tile_grid_size if use_clahe else None,
    }

    # If the user uploaded a completely different file, clear stale results from the old file
    if "processed_signature" in st.session_state:
        prev_sig = st.session_state["processed_signature"]
        if (
            prev_sig.get("filename") != current_signature["filename"]
            or prev_sig.get("filesize") != current_signature["filesize"]
        ):
            if "enhanced_image" in st.session_state:
                del st.session_state["enhanced_image"]
            if "processed_signature" in st.session_state:
                del st.session_state["processed_signature"]

    # --- Processing Button Section ---
    st.markdown("### ⚡ 2. Execute Enhancement")
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        enhance_clicked = st.button("✨ Enhance Image", type="primary", use_container_width=True)

    with col_info:
        st.write(
            f"**Target Image**: `{uploaded_file.name}` ({width} × {height} px) | "
            f"**Pipeline**: `RGB` → `LAB` → `{denoise_method.capitalize()}` Filter → `Gamma({gamma:.2f})` → "
            f"`CLAHE({use_clahe})` → `RGB`"
        )

    if enhance_clicked:
        with st.spinner("Processing image through NIGHTVISION pipeline..."):
            try:
                t_start = time.perf_counter()
                enhanced_result = enhance_image(
                    image=input_image,
                    denoise_method=denoise_method,
                    kernel_size=kernel_size,
                    gamma=gamma,
                    use_clahe=use_clahe,
                    clip_limit=clip_limit,
                    tile_grid_size=tile_grid_size,
                )
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                # Cache results and configuration signature in session state
                st.session_state["enhanced_image"] = enhanced_result
                st.session_state["processed_signature"] = current_signature
                st.session_state["elapsed_ms"] = elapsed_ms
                st.success(f"Enhancement completed successfully in {elapsed_ms:.1f} ms!")
            except Exception as err:
                st.error(f"Processing failed: {str(err)}")
                return

    # Check for stale results (when settings changed after clicking Enhance)
    has_result = "enhanced_image" in st.session_state and st.session_state["enhanced_image"] is not None
    if has_result:
        cached_sig = st.session_state.get("processed_signature", {})
        if cached_sig != current_signature:
            st.warning(
                "⚠️ **Settings have changed since the last enhancement run.** "
                "The image displayed below was generated with your previous configuration. "
                "Click **Enhance Image** to apply current settings."
            )

    # --- Results Display Section ---
    st.markdown("---")
    st.markdown("### 🖼️ 3. Visual Comparison")

    col_orig, col_enh = st.columns(2)

    with col_orig:
        st.markdown("#### 📷 Original Low-Light Image")
        st.image(
            input_image,
            caption=f"Original: {width} × {height} | 3 Channels (RGB) | uint8",
            use_container_width=True,
        )

    with col_enh:
        st.markdown("#### ✨ Enhanced Image")
        if has_result:
            enhanced_image = st.session_state["enhanced_image"]
            enh_h, enh_w, _ = enhanced_image.shape
            exec_time = st.session_state.get("elapsed_ms", 0.0)

            st.image(
                enhanced_image,
                caption=f"Enhanced: {enh_w} × {enh_h} | Processed in {exec_time:.1f} ms",
                use_container_width=True,
            )

            # Download Button
            png_bytes = convert_image_to_png_bytes(enhanced_image)
            st.download_button(
                label="📥 Download Enhanced Image (PNG)",
                data=png_bytes,
                file_name="nightvision_enhanced.png",
                mime="image/png",
                use_container_width=True,
            )
        else:
            st.info("Click the **Enhance Image** button above to execute the pipeline and view results.")


if __name__ == "__main__":
    main()
