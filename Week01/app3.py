import io

import streamlit as st
import cv2
import numpy as np
from PIL import Image


# -------------------------------------------------------------------
# CM4126 Week 1 - Introduction to Digital Image Processing
# -------------------------------------------------------------------
# This teaching application introduces students to several core image
# processing ideas in a single practical session.
#
# Topics included:
#   1. Basic image loading and viewing pixel values.
#   2. Resizing and Cropping (spatial dimensions & array slicing).
#   3. Average and median spatial filtering.
#   4. Morphological operations: erosion and dilation.
#   5. Sharpening.
#   6. Edge detection.
#   7. Intensity and colour transformations: negative, log, and nth-root.
#
# The goal is to help students understand that a digital image is not
# just a picture; it is a matrix of numeric intensity values.
# -------------------------------------------------------------------


st.set_page_config(
    page_title="CM4126 Week 1 - Introduction",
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


def filter_description(operation_name):
    """Return a short explanation for the selected processing method."""
    descriptions = {
        "Basic image loading": "The image is simply loaded as a matrix of pixel values. This allows students to see that every pixel is a numeric quantity.",
        "Resize & Crop": "Resizing changes the spatial resolution via interpolation (W × H), while cropping extracts a rectangular sub-matrix via NumPy slicing (H × W).",
        "Average filter": "The average filter replaces each pixel with the mean of its neighbours, which reduces noise but also softens edges.",
        "Median filter": "The median filter replaces each pixel with the median of its neighbourhood, which is robust to impulse noise.",
        "Morphological operations": "Morphological operations work on shape and structure in binary or grayscale images. Dilation expands regions while erosion shrinks them.",
        "Sharpening": "Sharpening enhances local contrast around edges, making details appear crisper.",
        "Edge detection": "Edge detection highlights strong intensity transitions, which correspond to boundaries between objects.",
        "Intensity / Colour operations": "These operations change the pixel intensity mapping to highlight features or adjust image contrast.",
    }
    return descriptions.get(operation_name, "No description available.")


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
):
    """Apply the chosen operation to the uploaded image."""
    if operation_name == "Basic image loading":
        return image

    if operation_name == "Resize & Crop":
        if sub_option == "Resize" and resize_dims is not None:
            target_w, target_h = resize_dims
            # cv2.resize expects (width, height)
            return cv2.resize(image, (target_w, target_h))
        elif sub_option == "Crop" and crop_bounds is not None:
            y_start, y_end, x_start, x_end = crop_bounds
            # NumPy array slicing expects [height_range, width_range]
            return image[y_start:y_end, x_start:x_end]
        return image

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


# -------------------------------------------------------------------
# Main interface
# -------------------------------------------------------------------

def main():
    st.title("CM4126 Week 1 - Introduction")
    st.caption(
        "A teaching-oriented introduction to computer vision. "
        "Students can upload an image and explore how pixels and neighbourhoods behave."
    )

    st.sidebar.header("Controls")

    uploaded_file = st.sidebar.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded_file is None:
        st.info("Please upload an image in the sidebar to begin the demonstration.")
        st.markdown(
            """
            ### Week 1 teaching theme
            In digital image processing, a visual image is represented numerically as a matrix of pixels.

            This app introduces students to:
            - basic loading and visualisation of digital images,
            - resizing and array slicing (cropping),
            - spatial filtering,
            - morphological operations,
            - edge detection,
            - intensity transformations.
            """
        )
        return

    original_image = load_rgb_image(uploaded_file)
    orig_h, orig_w = original_image.shape[:2]

    operation_name = st.sidebar.selectbox(
        "Select an image-processing operation",
        [
            "Basic image loading",
            "Resize & Crop",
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

    if operation_name == "Resize & Crop":
        sub_option = st.sidebar.selectbox("Method", ["Resize", "Crop"])
        if sub_option == "Resize":
            default_w = min(300, orig_w) if orig_w >= 10 else orig_w
            default_h = min(200, orig_h) if orig_h >= 10 else orig_h
            target_w = st.sidebar.slider("New Width (W)", min_value=10, max_value=orig_w * 2, value=default_w)
            target_h = st.sidebar.slider("New Height (H)", min_value=10, max_value=orig_h * 2, value=default_h)
            resize_dims = (target_w, target_h)
        elif sub_option == "Crop":
            # Default to a sensible crop window (matching your Colab bounds if the image is large enough)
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
            # Ensure valid slice of at least 1 pixel
            y_start, y_end = y_range[0], max(y_range[0] + 1, y_range[1])
            x_start, x_end = x_range[0], max(x_range[0] + 1, x_range[1])
            crop_bounds = (y_start, y_end, x_start, x_end)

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

    # Option to disable container stretching so students can see actual pixel dimensions
    fit_to_column = st.sidebar.checkbox("Stretch images to column width", value=True)

    processed_image = apply_operation(
        original_image,
        operation_name,
        kernel_size=kernel_size,
        sub_option=sub_option,
        nth_root_value=nth_root_value,
        resize_dims=resize_dims,
        crop_bounds=crop_bounds,
    )

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Original image")
        st.caption(get_image_shape_info(original_image))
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
        st.caption(get_image_shape_info(processed_image))
        st.image(processed_image, channels="RGB", use_container_width=fit_to_column)

    st.markdown("---")
    st.subheader("Week 1 lab activity")
    with st.expander("Student instructions and tasks"):
        st.markdown(
            """
            ### Practical exercise
            1. Upload an image with clear edges, texture, and brightness variation.
            2. Try the same image under different operations and compare the output visually.
            3. For each operation, record your observations in a short lab note.
            4. Discuss which operation preserves detail best and which one removes noise most effectively.

            ### Suggested observations
            - Resize & Crop: note the coordinate convention difference between OpenCV `resize(W, H)` and NumPy array slicing `[H, W]`. Uncheck "Stretch images to column width" to see true pixel scaling.
            - Average filter: identify smoothing and blurring effects.
            - Median filter: look for noise reduction without excessive edge damage.
            - Morphological operations: examine how erosion and dilation change object shapes.
            - Sharpening: note where edges become more visible and where noise gets emphasised.
            - Edge detection: compare Canny and Sobel outputs for boundary detection.
            - Intensity transforms: inspect how negative, log, and nth-root modify brightness and contrast.

            ### Reflection questions
            - Why does `cv2.resize` take `(width, height)` while array cropping uses `[height, width]`?
            - Which method is best for removing impulse noise?
            - Which operation most strongly enhances fine detail?
            - Which transform improves visibility in dark regions most effectively?
            - Why does a neighbourhood-based operator behave differently from a pixel-wise transform?
            """
        )

    st.markdown("---")
    st.subheader("Academic explanation")

    if operation_name == "Basic image loading":
        st.markdown(
            """
            A digital image is stored as a 2D or 3D numeric array.

            For a grayscale image, a pixel at position $(x, y)$ is represented by a single value,
            typically in the range $[0,255]$. For a colour image, each pixel has three values:
            red, green, and blue.

            Example:
            $$I(x,y) = [R, G, B]$$

            This is why image processing algorithms operate on arrays and matrices rather than on pictures alone.
            """
        )

    elif operation_name == "Resize & Crop":
        st.markdown(
            r"""
            **Resizing** changes the spatial resolution of the image matrix by interpolating pixel values to fit new dimensions.
            In OpenCV, `cv2.resize(image, (width, height))` uses Cartesian $(x, y)$ ordering—meaning **Width comes first, then Height**.

            **Cropping** extracts a sub-matrix (Region of Interest) directly from the existing array using NumPy slicing:
            $$I_{\text{crop}} = I[y_1:y_2, \, x_1:x_2]$$
            Because matrices are indexed by `(row, column)`, NumPy slicing uses **Height first, then Width** (`image[100:458, 200:854]`).
            """
        )

    elif operation_name == "Average filter":
        st.markdown(
            r"""
            The average filter computes the local mean in a neighbourhood.
            For a region $N$ around pixel $(x,y)$,
            $$g(x,y)=\frac{1}{MN}\sum_{(i,j)\in N} f(i,j)$$
            This is a low-pass filter: it reduces high-frequency variations, which usually means smoother images.
            However, it can also blur edges because it mixes neighbouring intensities.
            """
        )

    elif operation_name == "Median filter":
        st.markdown(
            """
            The median filter sorts the values in a local neighbourhood and selects the middle value.
            This makes it highly effective for removing impulse noise, such as black or white speckles.

            It is often preferred over the average filter when preserving edges is important.
            """
        )

    elif operation_name == "Morphological operations":
        st.markdown(
            """
            Morphological operations process the shape of image regions.

            - Dilation expands bright regions or foreground objects.
            - Erosion shrinks them.

            These operations use a structuring element, often a small square or disc, to examine local neighbourhoods.
            Morphology is widely used in segmentation, noise cleanup, and shape analysis.
            """
        )

    elif operation_name == "Sharpening":
        st.markdown(
            r"""
            Sharpening enhances the differences between neighbouring pixels.
            A basic approach is to subtract a blurred version from the original image:
            $$g(x,y) = f(x,y) + \lambda\big(f(x,y)-\bar{f}(x,y)\big)$$
            where $\bar{f}(x,y)$ is a smoothed value of the neighbourhood.

            This highlights edges and fine detail, but excessive sharpening can increase noise.
            """
        )

    elif operation_name == "Edge detection":
        st.markdown(
            """
            Edge detection identifies pixels where the intensity changes sharply.
            This is often used to locate object boundaries or transitions in an image.

            Canny is a multi-stage edge detector, while Sobel approximates gradients in horizontal and vertical directions.
            """
        )

    elif operation_name == "Intensity / Colour operations":
        st.markdown(
            """
            Intensity transformations map pixel values to new values.

            - Negative: $I'(x,y) = 255 - I(x,y)$
            - Log transform: compresses the dynamic range of bright values
            - Nth-root: applies a nonlinear mapping to enhance detail in dark regions

            These are common preprocessing techniques for improving visibility and contrast.
            """
        )

    with st.expander("Student notes"):
        st.markdown(
            """
            1. Images are numeric arrays, not just pictures.
            2. Pay close attention to coordinate conventions: OpenCV functions like `cv2.resize` expect `(Width, Height)`, whereas NumPy matrix slicing expects `[Height, Width]`.
            3. Neighbourhood operations depend on the surrounding pixels.
            4. Different filters produce different trade-offs between smoothing and detail preservation.
            5. Morphology is useful for shape-based processing.
            6. Intensity transforms can reveal hidden information in low-contrast images.
            """
        )


if __name__ == "__main__":
    main()