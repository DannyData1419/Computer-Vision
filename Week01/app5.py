import io
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# get file name for assigning to download function
scriptname = Path(__file__).name

# Optional interactive pointer component for clicking corners directly on the image
try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_IMAGE_COORDS = True
except ImportError:
    HAS_IMAGE_COORDS = False


# -------------------------------------------------------------------
# CM4126 Week 1 - Introduction to Digital Image Processing
# -------------------------------------------------------------------
# This teaching application introduces students to several core image
# processing ideas in a single practical session.
#
# Topics included:
#   1. Basic image loading and viewing pixel values.
#   2. Resizing and Cropping (spatial dimensions & array slicing).
#   3. Perspective Transform (4-point homography / planar flattening).
#   4. Average and median spatial filtering.
#   5. Morphological operations: erosion and dilation.
#   6. Sharpening.
#   7. Edge detection.
#   8. Intensity and colour transformations: negative, log, and nth-root.
#
# The goal is to help students understand that a digital image is not
# just a picture; it is a matrix of numeric intensity values.
# -------------------------------------------------------------------


st.set_page_config(
    page_title="CM4126 Week 1 - Introduction (app5)",
    page_icon="📷",
    layout="wide",
)


# -------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------

def load_rgb_image(uploaded_file):
    """Open a user-uploaded image and convert it to a standard RGB array."""
    image = Image.open(uploaded_file)
    image = image.convert("RGB")
    return np.array(image)


def to_grayscale(image):
    """Convert a colour image to grayscale for operations that work on one channel."""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def sharpen_image(image):
    """
    Apply a simple sharpening filter.

    Conceptually, sharpening increases local contrast near edges by
    subtracting a blurred version from the original image:
        sharpened = original + alpha * (original - blurred)
    """
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
    sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
    return sharpened


def get_image_shape_info(image):
    """Return formatted Height, Width, and Channels string."""
    if len(image.shape) == 3:
        height, width, channels = image.shape
    else:
        height, width = image.shape
        channels = 1
    return f"**Height:** {height} px | **Width:** {width} px | **Channels:** {channels}"


def image_to_png_bytes(image):
    """Convert an RGB NumPy array into PNG bytes for downloading."""
    pil_img = Image.fromarray(image)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def draw_perspective_overlay(image, points):
    """
    Draw selected corner points and connecting lines on a copy of the RGB image.
    Order: 1: Top-Left [0,0], 2: Top-Right [W,0], 3: Bottom-Left [0,H], 4: Bottom-Right [W,H].
    """
    overlay = image.copy()
    labels = ["1: TL (0,0)", "2: TR (W,0)", "3: BL (0,H)", "4: BR (W,H)"]
    colors = [
        (255, 50, 50),   # Red
        (50, 220, 50),   # Green
        (50, 120, 255),  # Blue
        (255, 200, 0),   # Yellow
    ]

    # Draw lines connecting the quadrilateral if all 4 points are selected
    # Perimeter connects TL(0) -> TR(1) -> BR(3) -> BL(2) -> TL(0)
    if len(points) == 4:
        perimeter_order = [points[0], points[1], points[3], points[2]]
        pts_poly = np.array(perimeter_order, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts_poly], isClosed=True, color=(0, 255, 255), thickness=2)

    for idx, pt in enumerate(points):
        x, y = int(pt[0]), int(pt[1])
        color = colors[idx % 4]
        cv2.circle(overlay, (x, y), radius=7, color=color, thickness=-1)
        cv2.circle(overlay, (x, y), radius=9, color=(255, 255, 255), thickness=2)
        cv2.putText(
            overlay,
            labels[idx],
            (x + 12, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            labels[idx],
            (x + 12, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

    return overlay


def warp_perspective_image(image, pts1, out_width, out_height):
    """
    Perform a 4-point perspective transform using OpenCV:
        pts1: 4 source points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        pts2: [[0, 0], [width, 0], [0, height], [width, height]]
    """
    src_pts = np.float32(pts1)
    dst_pts = np.float32([
        [0, 0],
        [out_width, 0],
        [0, out_height],
        [out_width, out_height],
    ])
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, matrix, (int(out_width), int(out_height)))
    return warped, matrix


def filter_description(operation_name):
    """Return a short explanation for the selected processing method."""
    descriptions = {
        "Basic image loading": "The image is simply loaded as a matrix of pixel values. This allows students to see that every pixel is a numeric quantity.",
        "Resize & Crop": "Resizing changes the spatial resolution via interpolation (W × H), while cropping extracts a rectangular sub-matrix via NumPy slicing (H × W).",
        "Perspective Transform": "Maps 4 selected source corners to a flat rectangular output canvas using a 3×3 homography matrix.",
        "Average filter": "The average filter replaces each pixel with the mean of its neighbours, which reduces noise but also softens edges.",
        "Median filter": "The median filter replaces each pixel with the median of its neighbourhood, which is robust to impulse noise.",
        "Morphological operations": "Morphological operations work on shape and structure in binary or grayscale images. Dilation expands regions while erosion shrinks them.",
        "Sharpening": "Sharpening enhances local contrast around edges, making details appear crisper.",
        "Edge detection": "Edge detection highlights strong intensity transitions, which correspond to boundaries between objects.",
        "Intensity / Colour operations": "These operations change the pixel intensity mapping to highlight features or adjust image contrast.",
    }
    return descriptions.get(operation_name, "No description available.")


def get_active_operation_equation(
    operation_name,
    sub_option=None,
    kernel_size=3,
    nth_root_value=2.0,
    resize_dims=None,
    crop_bounds=None,
    orig_dims=None,
    perspective_params=None,
):
    """
    Return a concise Markdown/LaTeX block showing the exact active equation
    with the current user-selected parameters plugged in.
    """
    if operation_name == "Basic image loading":
        h, w = orig_dims if orig_dims else ("H", "W")
        return rf"""
        **Active Mechanics — Matrix Representation & Luminance Conversion:**
        $$I \in \mathbb{{Z}}^{{{h} \times {w} \times 3}}, \quad I(y, x) = \begin{{bmatrix}} R(y,x) & G(y,x) & B(y,x) \end{{bmatrix}}^T, \quad I_{{\text{{gray}}}}(y,x) = 0.299R + 0.587G + 0.114B$$
        """

    if operation_name == "Resize & Crop":
        if sub_option == "Resize" and resize_dims and orig_dims:
            orig_h, orig_w = orig_dims
            target_w, target_h = resize_dims
            sx = orig_w / target_w
            sy = orig_h / target_h
            return rf"""
            **Active Mechanics — Inverse Spatial Scaling (`cv2.resize`):**
            $$I_{{\text{{resize}}}}(x', y') = I\!\left(\frac{{{orig_w}}}{{{target_w}}}x', \, \frac{{{orig_h}}}{{{target_h}}}y'\right) = I({sx:.2f}x', \, {sy:.2f}y') \quad \text{{for }} (x', y') \in [0, {target_w})\times[0, {target_h})$$
            """
        elif sub_option == "Crop" and crop_bounds:
            y1, y2, x1, x2 = crop_bounds
            return rf"""
            **Active Mechanics — Sub-Matrix Slicing (`image[y1:y2, x1:x2]`):**
            $$I_{{\text{{crop}}}}(r, c) = I(y_1 + r, \, x_1 + c) = I({y1} + r, \, {x1} + c) \quad \text{{for }} r \in [0, {y2 - y1}), \; c \in [0, {x2 - x1})$$
            """

    if operation_name == "Perspective Transform":
        out_w, out_h = (perspective_params[1], perspective_params[2]) if perspective_params else ("W", "H")
        return rf"""
        **Active Mechanics — Planar Homography Projection ($W={out_w}, H={out_h}$):**
        $$\begin{{bmatrix}} x' \\ y' \\ w' \end{{bmatrix}} = H \begin{{bmatrix}} x \\ y \\ 1 \end{{bmatrix}}, \quad x_{{\text{{dst}}}} = \frac{{h_{{11}}x + h_{{12}}y + h_{{13}}}}{{h_{{31}}x + h_{{32}}y + h_{{33}}}}, \quad y_{{\text{{dst}}}} = \frac{{h_{{21}}x + h_{{22}}y + h_{{23}}}}{{h_{{31}}x + h_{{32}}y + h_{{33}}}}$$
        """

    if operation_name == "Average filter":
        a = (kernel_size - 1) // 2
        total_px = kernel_size * kernel_size
        return rf"""
        **Active Mechanics — {kernel_size}×{kernel_size} Box Convolution ($k={kernel_size}, \, a={a}$):**
        $$g(x,y) = \frac{{1}}{{{kernel_size} \times {kernel_size}}} \sum_{{s=-{a}}}^{{{a}}} \sum_{{t=-{a}}}^{{{a}}} f(x+s, \, y+t) = \frac{{1}}{{{total_px}}} \sum_{{s=-{a}}}^{{{a}}} \sum_{{t=-{a}}}^{{{a}}} f(x+s, \, y+t)$$
        """

    if operation_name == "Median filter":
        a = (kernel_size - 1) // 2
        total_px = kernel_size * kernel_size
        mid_idx = (total_px + 1) // 2
        return rf"""
        **Active Mechanics — {kernel_size}×{kernel_size} Order-Statistic Median ($k={kernel_size}, \, m={total_px}$):**
        $$g(x,y) = \operatorname{{median}}\Big\{{ f(x+s, \, y+t) \;\Big|\; s, t \in [-{a}, {a}] \Big\}} = W_{{({mid_idx})}} \quad \text{{(the {mid_idx}-th sorted value out of {total_px})}}$$
        """

    if operation_name == "Morphological operations":
        a = (kernel_size - 1) // 2
        if sub_option == "Erode":
            return rf"""
            **Active Mechanics — Grayscale Erosion ($k={kernel_size}\times{kernel_size}$ Structuring Element $B$):**
            $$(f \ominus B)(x,y) = \min_{{(s,t) \in [-{a}, {a}]^2}} \Big\{{ f(x+s, \, y+t) \Big\}}$$
            """
        else:
            return rf"""
            **Active Mechanics — Grayscale Dilation ($k={kernel_size}\times{kernel_size}$ Structuring Element $B$):**
            $$(f \oplus B)(x,y) = \max_{{(s,t) \in [-{a}, {a}]^2}} \Big\{{ f(x-s, \, y-t) \Big\}}$$
            """

    if operation_name == "Sharpening":
        return r"""
        **Active Mechanics — Unsharp Masking ($\sigma = 1.5, \, \lambda = 0.5$):**
        $$g(x,y) = f(x,y) + 0.5\Big(f(x,y) - (G_{\sigma} * f)(x,y)\Big) = 1.5\,f(x,y) - 0.5\,(G_{1.5} * f)(x,y)$$
        """

    if operation_name == "Edge detection":
        if sub_option == "Sobel":
            return r"""
            **Active Mechanics — Sobel Gradient Magnitude:**
            $$G_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix} * I, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix} * I, \quad \|\nabla I\| = \sqrt{G_x^2 + G_y^2}$$
            """
        else:
            return r"""
            **Active Mechanics — Canny Multi-Stage Detector ($T_{\text{low}}=50, \, T_{\text{high}}=150$):**
            $$\|\nabla f\| = \sqrt{G_x^2 + G_y^2}, \quad \theta = \operatorname{atan2}(G_y, G_x), \quad E(x,y) = \begin{cases} 255 & \|\nabla f\| \ge 150 \\ 255 & 50 \le \|\nabla f\| < 150 \text{ (if connected to strong edge)} \\ 0 & \|\nabla f\| < 50 \end{cases}$$
            """

    if operation_name == "Intensity / Colour operations":
        if sub_option == "Negative":
            return r"""
            **Active Mechanics — Linear Intensity Inversion ($L = 256$):**
            $$I_{\text{neg}}(x,y) = (L - 1) - I(x,y) = 255 - I(x,y)$$
            """
        elif sub_option == "Log transform":
            return r"""
            **Active Mechanics — Logarithmic Dynamic Range Compression:**
            $$I_{\text{log}}(x,y) = c \cdot \ln\big(1 + I(x,y)\big) \quad \text{where } c = \frac{255}{\ln(1 + I_{\max})}$$
            """
        elif sub_option == "Nth-root":
            gamma = 1.0 / nth_root_value
            return rf"""
            **Active Mechanics — Nth-Root Power-Law Mapping ($n = {nth_root_value:.1f}, \, \gamma = \frac{{1}}{{{nth_root_value:.1f}}} \approx {gamma:.3f}$):**
            $$I_{{\text{{root}}}}(x,y) = 255 \cdot \left(\frac{{I(x,y)}}{{255}}\right)^{{\frac{{1}}{{{nth_root_value:.1f}}}}} = 255 \cdot \left(\frac{{I(x,y)}}{{255}}\right)^{{{gamma:.3f}}}$$
            """

    return ""


def numeric_preview(image, rows=8, cols=8):
    """
    Show a small window of the image as numeric values.

    This helps students understand that an image is really a matrix of
    intensity values, not just a visible picture.
    """
    gray = to_grayscale(image)
    return gray[:rows, :cols]


def apply_operation(
    image,
    operation_name,
    kernel_size=3,
    sub_option=None,
    nth_root_value=2.0,
    resize_dims=None,
    crop_bounds=None,
    perspective_params=None,
):
    """Apply the chosen operation to the uploaded image."""
    if operation_name == "Basic image loading":
        return image

    if operation_name == "Resize & Crop":
        if sub_option == "Resize" and resize_dims is not None:
            target_w, target_h = resize_dims
            return cv2.resize(image, (target_w, target_h))
        elif sub_option == "Crop" and crop_bounds is not None:
            y_start, y_end, x_start, x_end = crop_bounds
            return image[y_start:y_end, x_start:x_end]
        return image

    if operation_name == "Perspective Transform":
        if perspective_params is not None:
            pts1, out_w, out_h = perspective_params
            if len(pts1) == 4:
                warped, _ = warp_perspective_image(image, pts1, out_w, out_h)
                return warped
        return None

    if operation_name == "Average filter":
        return cv2.blur(image, (kernel_size, kernel_size))

    if operation_name == "Median filter":
        return cv2.medianBlur(image, kernel_size)

    if operation_name == "Morphological operations":
        gray = to_grayscale(image)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        if sub_option == "Erode":
            processed = cv2.erode(gray, kernel, iterations=1)
        elif sub_option == "Dilate":
            processed = cv2.dilate(gray, kernel, iterations=1)
        else:
            processed = gray
        return cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)

    if operation_name == "Sharpening":
        return sharpen_image(image)

    if operation_name == "Edge detection":
        gray = to_grayscale(image)
        if sub_option == "Canny":
            edges = cv2.Canny(gray, 50, 150)
        elif sub_option == "Sobel":
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = cv2.magnitude(sobel_x, sobel_y)
            edges = cv2.convertScaleAbs(magnitude)
        else:
            edges = gray
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    if operation_name == "Intensity / Colour operations":
        if sub_option == "Negative":
            return 255 - image

        if sub_option == "Log transform":
            float_image = image.astype(np.float32)
            c = 255.0 / np.log(1.0 + np.max(float_image))
            transformed = c * np.log(1.0 + float_image)
            return np.clip(transformed, 0, 255).astype(np.uint8)

        if sub_option == "Nth-root":
            normalized = image.astype(np.float32) / 255.0
            transformed = np.power(normalized, 1.0 / nth_root_value)
            return np.clip(255.0 * transformed, 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported operation: {operation_name}")

# updated function for getting file name
def render_source_code_section():
    """Display and allow downloading of this script directly inside the app."""
    st.markdown("---")
    st.subheader(f"Application Source Code ({scriptname})")
    try:
        source_code = Path(__file__).read_text(encoding="utf-8")
        st.download_button(
            label=f"📥 Download {scriptname} script",
            data=source_code,
            file_name=scriptname,
            mime="text/x-python",
        )
        with st.expander(f"View full {scriptname} script"):
            st.code(source_code, language="python")
    except Exception as e:
        st.warning(f"Could not load source file directly: {e}")


# -------------------------------------------------------------------
# Main interface
# -------------------------------------------------------------------

def main():
    st.title("CM4126 Week 1 - Introduction with Percy Updates")
    st.caption(
        "A teaching-oriented introduction to computer vision. "
        "Students can upload an image and explore how pixels, neighbourhoods, and geometric transforms behave."
    )

    st.sidebar.header("Controls")

    uploaded_file = st.sidebar.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded_file is None:
        st.info("Please upload an image in the sidebar to begin the demonstration.")
        st.markdown(
            r"""
            ### Week 1 teaching theme
            In digital image processing, a visual image is represented numerically as a matrix of pixels:
            $$I(y, x) \in \mathbb{Z}^{H \times W \times C}$$

            This app introduces students to:
            - **Basic loading and visualisation** of digital images ($I: \Omega \subset \mathbb{Z}^2 \rightarrow [0, 255]^C$),
            - **Resizing and array slicing** (spatial scaling vs. sub-matrix indexing $I[y_1:y_2, x_1:x_2]$),
            - **4-point perspective transformation** (planar homography $\tilde{\mathbf{p}}' \sim H\tilde{\mathbf{p}}$),
            - **Spatial filtering** (2D discrete convolution $(f * K)(x,y)$ and order-statistic filtering),
            - **Morphological operations** (erosion $f \ominus B$ and dilation $f \oplus B$),
            - **Sharpening** (unsharp masking $f + \lambda(f - G_\sigma * f)$),
            - **Edge detection** (first-order gradient operators $\nabla f$ and Canny hysteresis),
            - **Intensity transformations** (point mappings $s = T(r)$).
            """
        )
        render_source_code_section()
        return

    original_image = load_rgb_image(uploaded_file)
    orig_h, orig_w = original_image.shape[:2]

    # Reset points if a brand new image file is uploaded
    if "current_file_name" not in st.session_state or st.session_state.current_file_name != uploaded_file.name:
        st.session_state.current_file_name = uploaded_file.name
        st.session_state.perspective_pts = []
        st.session_state.last_click = None
        st.session_state.coords_key_id = st.session_state.get("coords_key_id", 0) + 1

    # Initialise completely blank state from the start
    if "perspective_pts" not in st.session_state:
        st.session_state.perspective_pts = []
    if "last_click" not in st.session_state:
        st.session_state.last_click = None
    if "coords_key_id" not in st.session_state:
        st.session_state.coords_key_id = 0

    # Preset points for cards.png (only loaded if user explicitly clicks the preset button)
    default_cards_pts = [
        [min(468, orig_w - 1), min(613, orig_h - 1)],
        [min(285, orig_w - 1), min(479, orig_h - 1)],
        [min(661, orig_w - 1), min(332, orig_h - 1)],
        [min(477, orig_w - 1), min(204, orig_h - 1)],
    ]

    operation_name = st.sidebar.selectbox(
        "Select an image-processing operation",
        [
            "Basic image loading",
            "Resize & Crop",
            "Perspective Transform",
            "Average filter",
            "Median filter",
            "Morphological operations",
            "Sharpening",
            "Edge detection",
            "Intensity / Colour operations",
        ],
    )

    sub_option = None
    nth_root_value = 2.0
    kernel_size = 3
    resize_dims = None
    crop_bounds = None
    perspective_params = None

    if operation_name == "Resize & Crop":
        sub_option = st.sidebar.selectbox("Method", ["Resize", "Crop"])
        if sub_option == "Resize":
            default_w = min(300, orig_w) if orig_w >= 10 else orig_w
            default_h = min(200, orig_h) if orig_h >= 10 else orig_h
            target_w = st.sidebar.slider("New Width (W)", min_value=10, max_value=orig_w * 2, value=default_w)
            target_h = st.sidebar.slider("New Height (H)", min_value=10, max_value=orig_h * 2, value=default_h)
            resize_dims = (target_w, target_h)
        elif sub_option == "Crop":
            default_y1 = 100 if orig_h > 458 else int(orig_h * 0.15)
            default_y2 = 458 if orig_h > 458 else int(orig_h * 0.85)
            default_x1 = 200 if orig_w > 854 else int(orig_w * 0.15)
            default_x2 = 854 if orig_w > 854 else int(orig_w * 0.85)

            y_range = st.sidebar.slider(
                "Crop Height Range (Rows: Y1 to Y2)",
                min_value=0,
                max_value=orig_h,
                value=(default_y1, max(default_y1 + 1, default_y2)),
            )
            x_range = st.sidebar.slider(
                "Crop Width Range (Cols: X1 to X2)",
                min_value=0,
                max_value=orig_w,
                value=(default_x1, max(default_x1 + 1, default_x2)),
            )
            y_start, y_end = y_range[0], max(y_range[0] + 1, y_range[1])
            x_start, x_end = x_range[0], max(x_range[0] + 1, x_range[1])
            crop_bounds = (y_start, y_end, x_start, x_end)

    elif operation_name == "Perspective Transform":
        st.sidebar.subheader("Output Canvas Dimensions")
        out_w = st.sidebar.number_input("Output Width (px)", min_value=50, max_value=2000, value=250, step=10)
        out_h = st.sidebar.number_input("Output Height (px)", min_value=50, max_value=2000, value=350, step=10)

        st.sidebar.subheader("Corner Selection Mode")
        input_modes = ["Interactive Pointer Click (4 corners)", "Manual Coordinates"] if HAS_IMAGE_COORDS else ["Manual Coordinates"]
        selection_mode = st.sidebar.radio("Select input method", input_modes)

        if not HAS_IMAGE_COORDS:
            st.sidebar.info(
                "💡 Tip: Run `pip install streamlit-image-coordinates` to enable direct mouse-click corner selection on the image."
            )

        col_btn1, col_btn2 = st.sidebar.columns(2)
        with col_btn1:
            if st.button("Clear Points", use_container_width=True):
                st.session_state.perspective_pts = []
                st.session_state.last_click = None
                # Increment key ID so streamlit_image_coordinates resets its internal click cache
                st.session_state.coords_key_id += 1
                st.rerun()
        with col_btn2:
            if st.button("Load cards.png Preset", use_container_width=True):
                st.session_state.perspective_pts = [pt.copy() for pt in default_cards_pts]
                st.session_state.last_click = None
                st.session_state.coords_key_id += 1
                st.rerun()

        corner_names = [
            "Pt 1 → Top-Left [0, 0]",
            "Pt 2 → Top-Right [W, 0]",
            "Pt 3 → Bottom-Left [0, H]",
            "Pt 4 → Bottom-Right [W, H]",
        ]

        # Only show coordinate boxes for points that actually exist (or allow adding in Manual mode)
        if selection_mode == "Manual Coordinates":
            with st.sidebar.expander("Set 4 Corner Coordinates (x, y)", expanded=True):
                if len(st.session_state.perspective_pts) < 4:
                    st.caption("Click below to initialise 4 manual coordinate boxes:")
                    if st.button("Initialise 4 Manual Points"):
                        st.session_state.perspective_pts = [
                            [int(orig_w * 0.2), int(orig_h * 0.2)],
                            [int(orig_w * 0.8), int(orig_h * 0.2)],
                            [int(orig_w * 0.2), int(orig_h * 0.8)],
                            [int(orig_w * 0.8), int(orig_h * 0.8)],
                        ]
                        st.rerun()
                else:
                    updated_pts = []
                    for idx, label in enumerate(corner_names):
                        st.markdown(f"**{label}**")
                        c1, c2 = st.columns(2)
                        cur_x, cur_y = st.session_state.perspective_pts[idx]
                        new_x = c1.number_input(f"X{idx+1}", min_value=0, max_value=orig_w - 1, value=int(cur_x), key=f"pt_x_{idx}_{st.session_state.coords_key_id}")
                        new_y = c2.number_input(f"Y{idx+1}", min_value=0, max_value=orig_h - 1, value=int(cur_y), key=f"pt_y_{idx}_{st.session_state.coords_key_id}")
                        updated_pts.append([new_x, new_y])
                    st.session_state.perspective_pts = updated_pts

        elif len(st.session_state.perspective_pts) > 0:
            with st.sidebar.expander(f"Fine-tune Selected Points ({len(st.session_state.perspective_pts)}/4)", expanded=False):
                updated_pts = []
                for idx, pt in enumerate(st.session_state.perspective_pts):
                    st.markdown(f"**{corner_names[idx]}**")
                    c1, c2 = st.columns(2)
                    new_x = c1.number_input(f"X{idx+1}", min_value=0, max_value=orig_w - 1, value=int(pt[0]), key=f"pt_x_{idx}_{st.session_state.coords_key_id}")
                    new_y = c2.number_input(f"Y{idx+1}", min_value=0, max_value=orig_h - 1, value=int(pt[1]), key=f"pt_y_{idx}_{st.session_state.coords_key_id}")
                    updated_pts.append([new_x, new_y])
                st.session_state.perspective_pts = updated_pts

        perspective_params = (st.session_state.perspective_pts, out_w, out_h)

    elif operation_name == "Morphological operations":
        sub_option = st.sidebar.selectbox("Morphological method", ["Erode", "Dilate"])
        kernel_size = st.sidebar.slider("Kernel size", min_value=3, max_value=35, value=3, step=2)

    elif operation_name in ["Average filter", "Median filter"]:
        kernel_size = st.sidebar.slider("Kernel size", min_value=3, max_value=35, value=5, step=2)

    elif operation_name == "Edge detection":
        sub_option = st.sidebar.selectbox("Edge method", ["Canny", "Sobel"])

    elif operation_name == "Intensity / Colour operations":
        sub_option = st.sidebar.selectbox(
            "Intensity transformation",
            ["Negative", "Log transform", "Nth-root"],
        )
        if sub_option == "Nth-root":
            nth_root_value = st.sidebar.slider("Nth-root value", min_value=1.5, max_value=10.0, value=2.0, step=0.5)

    st.sidebar.write(filter_description(operation_name))

    fit_to_column = st.sidebar.checkbox("Stretch images to column width", value=(operation_name != "Perspective Transform"))

    # Display live parameterized mathematical formula directly above the image comparison
    active_eq_md = get_active_operation_equation(
        operation_name=operation_name,
        sub_option=sub_option,
        kernel_size=kernel_size,
        nth_root_value=nth_root_value,
        resize_dims=resize_dims,
        crop_bounds=crop_bounds,
        orig_dims=(orig_h, orig_w),
        perspective_params=perspective_params,
    )
    if active_eq_md:
        st.info(active_eq_md)

    processed_image = apply_operation(
        original_image,
        operation_name,
        kernel_size=kernel_size,
        sub_option=sub_option,
        nth_root_value=nth_root_value,
        resize_dims=resize_dims,
        crop_bounds=crop_bounds,
        perspective_params=perspective_params,
    )

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Original image")
        st.caption(get_image_shape_info(original_image))

        if operation_name == "Perspective Transform":
            overlay_img = draw_perspective_overlay(original_image, st.session_state.perspective_pts)
            if HAS_IMAGE_COORDS and selection_mode == "Interactive Pointer Click (4 corners)":
                st.caption(
                    f"🖱️️ **Click directly on the image** to set the 4 corners in order: "
                    f"**1: Top-Left**, **2: Top-Right**, **3: Bottom-Left**, **4: Bottom-Right** "
                    f"({len(st.session_state.perspective_pts)}/4 selected)."
                )
                # Dynamic key ensures component state is completely wiped when Clear Points is pressed
                coords = streamlit_image_coordinates(
                    Image.fromarray(overlay_img),
                    key=f"pil_coords_{st.session_state.coords_key_id}",
                )
                if coords is not None:
                    clicked_pt = [coords["x"], coords["y"]]
                    if clicked_pt != st.session_state.last_click:
                        st.session_state.last_click = clicked_pt
                        if len(st.session_state.perspective_pts) >= 4:
                            # Start fresh on 5th click
                            st.session_state.perspective_pts = [clicked_pt]
                        else:
                            st.session_state.perspective_pts.append(clicked_pt)
                        st.rerun()
            else:
                st.image(overlay_img, channels="RGB", use_container_width=fit_to_column)

            # Display current pts1 array
            st.code(
                f"pts1 = np.float32({st.session_state.perspective_pts})",
                language="python",
            )
        else:
            st.image(original_image, channels="RGB", use_container_width=fit_to_column)

        st.subheader("Download computer representation")
        csv_data = to_grayscale(original_image).astype(np.uint8)
        csv_buffer = io.StringIO()
        np.savetxt(csv_buffer, csv_data, delimiter=",", fmt="%d")
        st.download_button(
            label="Download full image as CSV",
            data=csv_buffer.getvalue(),
            file_name="image_representation.csv",
            mime="text/csv",
        )

    with right_column:
        st.subheader(f"Processed image: {operation_name}")

        if operation_name == "Perspective Transform" and processed_image is None:
            st.info(
                f"Waiting for corner selection... ({len(st.session_state.perspective_pts)}/4 points selected).\n\n"
                "Click 4 corners on the original image on the left (or click **Load cards.png Preset** in the sidebar) "
                "to generate the flattened perspective view."
            )
        else:
            st.caption(get_image_shape_info(processed_image))
            st.image(processed_image, channels="RGB", use_container_width=fit_to_column)

            if operation_name == "Perspective Transform" and len(st.session_state.perspective_pts) == 4:
                _, homography_matrix = warp_perspective_image(
                    original_image,
                    st.session_state.perspective_pts,
                    perspective_params[1],
                    perspective_params[2],
                )
                with st.expander("View 3×3 Homography Matrix (cv2.getPerspectiveTransform)"):
                    st.write(np.round(homography_matrix, 4))

            st.subheader("Download processed result")
            st.download_button(
                label="Download processed image (PNG)",
                data=image_to_png_bytes(processed_image),
                file_name="processed_image.png",
                mime="image/png",
            )

    st.markdown("---")
    st.subheader("Academic explanation & Mathematical Mechanics")

    if operation_name == "Basic image loading":
        st.markdown(
            r"""
            A digital image is stored as a discrete 2D (grayscale) or 3D (colour) numeric tensor mapping spatial coordinates to intensity values:
            $$I: \{0, 1, \dots, H-1\} \times \{0, 1, \dots, W-1\} \rightarrow \{0, 1, \dots, 255\}^C$$

            For an 8-bit RGB colour image ($C = 3$), each pixel at row $y$ and column $x$ is a 3-element vector:
            $$I(y, x) = \begin{bmatrix} R(y, x) \\ G(y, x) \\ B(y, x) \end{bmatrix} \in [0, 255]^3$$

            When converting an RGB image to single-channel grayscale (`cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)`), OpenCV computes a weighted luminance sum that accounts for human trichromatic perceptual sensitivity:
            $$I_{\text{gray}}(y, x) = 0.299\,R(y, x) + 0.587\,G(y, x) + 0.114\,B(y, x)$$

            This is why image processing algorithms operate on matrices and linear algebra rather than on visual pictures alone.
            """
        )

    elif operation_name == "Resize & Crop":
        st.markdown(
            r"""
            **1. Resizing (Spatial Scaling & Interpolation)**
            Resizing maps an image of original dimensions $(W, H)$ to new target dimensions $(W', H')$. Let the scaling factors along the horizontal and vertical axes be:
            $$s_x = \frac{W'}{W}, \quad s_y = \frac{H'}{H}$$
            To avoid holes in the output image, `cv2.resize(image, (W', H'))` uses **inverse mapping**, projecting each target pixel coordinate $(x', y')$ back into the source coordinate space:
            $$x = \frac{x'}{s_x} = \frac{W}{W'}x', \quad y = \frac{y'}{s_y} = \frac{H}{H'}y'$$
            Because $(x, y)$ are generally non-integers, OpenCV interpolates the surrounding $2 \times 2$ source pixels (bilinear interpolation by default):
            $$I_{\text{resize}}(x', y') = (1 - \alpha)(1 - \beta)\,I(\lfloor x \rfloor, \lfloor y \rfloor) + \alpha(1 - \beta)\,I(\lfloor x \rfloor + 1, \lfloor y \rfloor) + (1 - \alpha)\beta\,I(\lfloor x \rfloor, \lfloor y \rfloor + 1) + \alpha\beta\,I(\lfloor x \rfloor + 1, \lfloor y \rfloor + 1)$$
            where $\alpha = x - \lfloor x \rfloor$ and $\beta = y - \lfloor y \rfloor$. Note that OpenCV uses Cartesian $(x, y) \equiv (\text{Width}, \text{Height})$ ordering.

            ---

            **2. Cropping (Sub-Matrix Extraction via Slicing)**
            Cropping extracts a rectangular Region of Interest (ROI) bounded by rows $[y_1, y_2)$ and columns $[x_1, x_2)$ directly from the existing array:
            $$I_{\text{crop}}(r, c) = I(y_1 + r, \, x_1 + c) \quad \text{for } 0 \le r < (y_2 - y_1), \;\; 0 \le c < (x_2 - x_1)$$
            Because NumPy arrays are indexed by `(row, column)`, array slicing uses **Height first, then Width**:
            $$I_{\text{crop}} = I[y_1:y_2, \, x_1:x_2] \in \mathbb{Z}^{(y_2 - y_1) \times (x_2 - x_1) \times C}$$
            """
        )

    elif operation_name == "Perspective Transform":
        st.markdown(
            r"""
            **Perspective Transformation (Planar Homography)** projects a 2D plane in 3D space onto a new viewing plane using a $3 \times 3$ non-singular homogeneous matrix $H$:
            $$\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

            The inhomogeneous Cartesian destination coordinates $(x_{\text{dst}}, y_{\text{dst}})$ are recovered via perspective division by the scale factor $w'$:
            $$x_{\text{dst}} = \frac{x'}{w'} = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \qquad y_{\text{dst}} = \frac{y'}{w'} = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}$$

            **Solving for $H$ (8 Degrees of Freedom):**
            Since $H$ is scale-invariant (typically normalised so $h_{33} = 1$), there are 8 unknown parameters. Each point correspondence $(x_i, y_i) \leftrightarrow (x'_i, y'_i)$ yields 2 linear equations:
            $$x'_i(h_{31}x_i + h_{32}y_i + 1) = h_{11}x_i + h_{12}y_i + h_{13}$$
            $$y'_i(h_{31}x_i + h_{32}y_i + 1) = h_{21}x_i + h_{22}y_i + h_{23}$$
            Specifying **4 non-collinear source points** (`pts1`) and their **4 target rectangle corners** (`pts2`) provides $4 \times 2 = 8$ equations, allowing `cv2.getPerspectiveTransform(pts1, pts2)` to solve the $8 \times 8$ system exactly and `cv2.warpPerspective()` to render the fronto-parallel view.
            """
        )

    elif operation_name == "Average filter":
        st.markdown(
            r"""
            **Average (Box) Spatial Filtering** is a linear shift-invariant operation implemented via 2D discrete convolution with a uniform $k \times k$ kernel $K$:
            $$K = \frac{1}{k^2} \begin{bmatrix} 1 & 1 & \cdots & 1 \\ 1 & 1 & \cdots & 1 \\ \vdots & \vdots & \ddots & \vdots \\ 1 & 1 & \cdots & 1 \end{bmatrix}_{k \times k}$$

            For a neighbourhood of radius $a = \frac{k - 1}{2}$ around pixel $(x, y)$, the filtered output $g(x, y)$ is the local arithmetic mean:
            $$g(x, y) = (f * K)(x, y) = \frac{1}{k^2} \sum_{s=-a}^{a} \sum_{t=-a}^{a} f(x + s, \, y + t)$$

            In the frequency domain, a spatial box filter acts as a **low-pass filter** (a 2D $\operatorname{sinc}$ function), attenuating high-frequency noise and sharp intensity transitions (which blurs edges).
            """
        )

    elif operation_name == "Median filter":
        st.markdown(
            r"""
            **Median Filtering** is a **non-linear order-statistic filter** that replaces each pixel with the median intensity of its $k \times k$ local neighbourhood (where $a = \frac{k - 1}{2}$):
            $$g(x, y) = \operatorname{median}\Big\{ f(x + s, \, y + t) \;\Big\vert{}\; (s, t) \in [-a, a] \times [-a, a] \Big\}$$

            **Step-by-Step Mechanics:**
            1. Extract all $m = k^2$ pixel intensities from the local window into a 1D set $W$.
            2. Sort the intensities in ascending order:
               $$W_{(1)} \le W_{(2)} \le \dots \le W_{\left(\frac{m+1}{2}\right)} \le \dots \le W_{(m)}$$
            3. Select the central order statistic (since $k$ is odd, $m = k^2$ is also odd):
               $$g(x, y) = W_{\left(\frac{k^2 + 1}{2}\right)}$$

            Because extreme outliers (such as $0$ or $255$ from salt-and-pepper impulse noise) are pushed to the ends of the sorted list $W_{(1)}$ and $W_{(m)}$, the median completely eliminates isolated noise spikes while preserving sharp step edges.
            """
        )

    elif operation_name == "Morphological operations":
        st.markdown(
            r"""
            **Mathematical Morphology** analyses geometric structures by probing an image $f(x, y)$ with a flat structuring element $B$ of size $k \times k$ (radius $a = \frac{k-1}{2}$):
            $$B = \mathbf{1}_{k \times k}, \quad \text{domain } D_B = [-a, a] \times [-a, a]$$

            - **Grayscale Erosion ($\ominus$)** computes the local **minimum (infimum)** over the neighbourhood defined by $B$:
              $$(f \ominus B)(x, y) = \min_{(s, t) \in D_B} \Big\{ f(x + s, \, y + t) \Big\}$$
              *Effect:* Bright regions shrink, dark regions expand, and bright features smaller than $k \times k$ are eliminated.

            - **Grayscale Dilation ($\oplus$)** computes the local **maximum (supremum)** over the reflected structuring element:
              $$(f \oplus B)(x, y) = \max_{(s, t) \in D_B} \Big\{ f(x - s, \, y - t) \Big\}$$
              *Effect:* Bright foreground objects expand, dark holes/gaps smaller than $k \times k$ are bridged and filled.
            """
        )

    elif operation_name == "Sharpening":
        st.markdown(
            r"""
            **Unsharp Masking** enhances high-frequency spatial details (edges and textures) by subtracting a low-pass Gaussian-blurred version of the image from the original to isolate the high-frequency mask $g_{\text{mask}}$:

            1. **Gaussian Smoothing ($\sigma = 1.5$):**
               $$\bar{f}(x, y) = (G_{\sigma} * f)(x, y) \quad \text{where } G_{\sigma}(u, v) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{u^2 + v^2}{2\sigma^2}\right)$$

            2. **High-Frequency Detail Mask Extraction:**
               $$g_{\text{mask}}(x, y) = f(x, y) - \bar{f}(x, y)$$

            3. **Weighted High-Boost Addition (`cv2.addWeighted(image, 1.5, blurred, -0.5, 0)`):**
               $$g(x, y) = f(x, y) + \lambda\,g_{\text{mask}}(x, y) = (1 + \lambda)\,f(x, y) - \lambda\,\bar{f}(x, y)$$
               With $\lambda = 0.5$, this yields the exact linear combination executed in the code:
               $$g(x, y) = 1.5\,f(x, y) - 0.5\,(G_{1.5} * f)(x, y)$$
            """
        )

    elif operation_name == "Edge detection":
        st.markdown(
            r"""
            **Edge Detection** locates sharp intensity discontinuities by approximating the first-order spatial gradient vector:
            $$\nabla f(x, y) = \begin{bmatrix} G_x \\ G_y \end{bmatrix} = \begin{bmatrix} \frac{\partial f}{\partial x} \\ \frac{\partial f}{\partial y} \end{bmatrix}$$

            ---

            **1. Sobel Operator (`sub_option == "Sobel"`)**
            Approximates horizontal and vertical derivatives using $3 \times 3$ separable convolution kernels that combine central differencing with $[1, 2, 1]$ triangular smoothing:
            $$G_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix} * f, \qquad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix} * f$$
            The edge strength at each pixel is the Euclidean gradient magnitude:
            $$\Vert{}\nabla f(x, y)\Vert{} = \sqrt{G_x(x, y)^2 + G_y(x, y)^2}$$

            ---

            **2. Canny Edge Detector (`sub_option == "Canny"`)**
            Applies a 4-stage optimal pipeline:
            1. **Gaussian Noise Suppression:** $f_s = G_\sigma * f$.
            2. **Gradient Magnitude & Orientation:**
               $$M(x, y) = \sqrt{G_x^2 + G_y^2}, \qquad \theta(x, y) = \operatorname{atan2}(G_y, G_x)$$
            3. **Non-Maximum Suppression (NMS):** Thins wide gradient ridges to 1-pixel width by retaining $M(x, y)$ only if it is greater than its two neighbours along the quantised normal direction $\theta(x, y)$.
            4. **Hysteresis Double Thresholding ($T_{\text{low}} = 50, \, T_{\text{high}} = 150$):**
               $$E(x, y) = \begin{cases} 255 \text{ (Strong Edge)} & \text{if } M(x, y) \ge 150 \\ 255 \text{ (Weak Connected Edge)} & \text{if } 50 \le M(x, y) < 150 \text{ and 8-connected to a Strong Edge} \\ 0 \text{ (Suppressed)} & \text{if } M(x, y) < 50 \end{cases}$$
            """
        )

    elif operation_name == "Intensity / Colour operations":
        st.markdown(
            r"""
            **Point Intensity Transformations** operate directly on individual pixels without considering spatial neighbourhoods: $s = T(r)$, where $r = I(x, y) \in [0, 255]$ is the input intensity and $s = I'(x, y) \in [0, 255]$ is the mapped output.

            - **Image Negative (Linear Inversion):**
              $$s = (L - 1) - r = 255 - I(x, y)$$
              Reverses the intensity polarity (black $\leftrightarrow$ white), useful for enhancing white or grey detail embedded in dark regions.

            - **Logarithmic Transformation (Dynamic Range Compression):**
              $$s = c \cdot \ln\big(1 + I(x, y)\big) \quad \text{where } c = \frac{255}{\ln\big(1 + \max(I)\big)}$$
              Maps a narrow range of dark (low-intensity) input values into a wider range of output values while compressing bright highlights. Adding $1$ ensures $\ln(1 + 0) = 0$.

            - **Nth-Root / Power-Law (Gamma) Transformation:**
              $$s = 255 \cdot \left(\frac{I(x, y)}{255}\right)^{\gamma} \quad \text{where } \gamma = \frac{1}{n}$$
              Normalises intensities to $[0, 1]$, applies fractional exponentiation $\gamma = 1/n < 1$ (for $n \in [1.5, 10]$), and rescales back to $[0, 255]$. Because the curve is concave ($\gamma < 1$), dark shadows are boosted significantly without saturating bright highlights.
            """
        )

    with st.expander("Student notes"):
        st.markdown(
            """
            1. Images are numeric arrays, not just pictures.
            2. Pay close attention to coordinate conventions: OpenCV functions like `cv2.resize` and `cv2.getPerspectiveTransform` expect `(x, y)` / `(Width, Height)`, whereas NumPy matrix slicing expects `[row, col]` / `[Height, Width]`.
            3. Neighbourhood operations depend on the surrounding pixels.
            4. Different filters produce different trade-offs between smoothing and detail preservation.
            5. Morphology is useful for shape-based processing.
            6. Intensity transforms can reveal hidden information in low-contrast images.
            """
        )

    # Lab activity to go after academic explanation
    st.markdown("---")
    st.subheader("Week 1 lab activity")
    with st.expander("Student instructions and tasks"):
        st.markdown(
            """
            ### Practical exercise
            1. Upload an image with clear edges, texture, and brightness variation (or `cards.png` for perspective warping).
            2. Try the same image under different operations and compare the output visually.
            3. For each operation, record your observations in a short lab note.
            4. Discuss which operation preserves detail best and which one removes noise most effectively.

            ### Suggested observations
            - Resize & Crop: note the coordinate convention difference between OpenCV `resize(W, H)` and NumPy array slicing `[H, W]`. Uncheck "Stretch images to column width" to see true pixel scaling.
            - Perspective Transform: observe how 4 non-collinear points define a 3×3 homography matrix that flattens a tilted plane into a fronto-parallel view.
            - Average filter: identify smoothing and blurring effects.
            - Median filter: look for noise reduction without excessive edge damage.
            - Morphological operations: examine how erosion and dilation change object shapes.
            - Sharpening: note where edges become more visible and where noise gets emphasised.
            - Edge detection: compare Canny and Sobel outputs for boundary detection.
            - Intensity transforms: inspect how negative, log, and nth-root modify brightness and contrast.

            ### Reflection questions
            - Why does `cv2.resize` take `(width, height)` while array cropping uses `[height, width]`?
            - Why do we need exactly 4 point correspondences to compute a projective (perspective) transformation?
            - Which method is best for removing impulse noise?
            - Which operation most strongly enhances fine detail?
            - Which transform improves visibility in dark regions most effectively?
            - Why does a neighbourhood-based operator behave differently from a pixel-wise transform?
            """
        )

    render_source_code_section()


if __name__ == "__main__":
    main()