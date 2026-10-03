import io

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# -------------------------------------------------------------------
# 2026-10-03
# Copy from Eyad Week 1 Task To Include New Operations:
# Geometric Operations
# -------------------------------------------------------------------


# -------------------------------------------------------------------
# CM4126 Week 1 - Introduction to Digital Image Processing
# -------------------------------------------------------------------
# This teaching application introduces students to several core image
# processing ideas in a single practical session.
#
# Topics included:
#   1. Basic image loading and viewing pixel values.
#   2. Average and median spatial filtering.
#   3. Morphological operations: erosion and dilation.
#   4. Sharpening.
#   5. Edge detection.
#   6. Intensity and colour transformations: negative, log, and nth-root.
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


def get_original_shape(image):
    """Return the dimensions needed to restore an image's original spatial shape."""
    return image.shape


def reshape_to_original_shape(image, original_shape):
    """Resize an image to the original height and width while preserving its channels."""
    if len(original_shape) < 2 or original_shape[0] <= 0 or original_shape[1] <= 0:
        raise ValueError("Original shape must include positive height and width.")

    height, width = original_shape[:2]
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if image.ndim == 3 and image.shape[2] == 1 and resized.ndim == 2:
        resized = resized[:, :, np.newaxis]
    return resized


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


def filter_description(operation_name):
    """Return a short explanation for the selected processing method."""
    descriptions = {
        "Basic image loading": "The image is simply loaded as a matrix of pixel values. This allows students to see that every pixel is a numeric quantity.",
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


def apply_operation(image, operation_name, kernel_size, sub_option, nth_root_value):
    """Apply the chosen operation to the uploaded image."""
    if operation_name == "Basic image loading":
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
            - spatial filtering,
            - morphological operations,
            - edge detection,
            - intensity transformations.
            """
        )
        return

    original_image = load_rgb_image(uploaded_file)

    operation_name = st.sidebar.selectbox(
        "Select an image-processing operation",
        [
            "Basic image loading",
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

    if operation_name == "Morphological operations":
        sub_option = st.sidebar.selectbox("Morphological method", ["Erode", "Dilate"])
        kernel_size = st.sidebar.slider("Kernel size", min_value=3, max_value=35, value=3, step=2)

    elif operation_name in ["Average filter", "Median filter"]:
        kernel_size = st.sidebar.slider("Kernel size", min_value=3, max_value=35, value=5, step=2)

    elif operation_name == "Edge detection":
        sub_option = st.sidebar.selectbox("Edge method", ["Canny", "Sobel"])
        kernel_size = 3

    elif operation_name == "Intensity / Colour operations":
        sub_option = st.sidebar.selectbox(
            "Intensity transformation",
            ["Negative", "Log transform", "Nth-root"],
        )
        if sub_option == "Nth-root":
            nth_root_value = st.sidebar.slider("Nth-root value", min_value=1.5, max_value=10.0, value=2.0, step=0.5)
        kernel_size = 3

    else:
        kernel_size = 3

    st.sidebar.write(filter_description(operation_name))

    processed_image = apply_operation(
        original_image,
        operation_name,
        kernel_size,
        sub_option,
        nth_root_value,
    )

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Original image")
        st.image(original_image, channels="RGB", use_container_width=True)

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
        st.image(processed_image, channels="RGB", use_container_width=True)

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
            - Average filter: identify smoothing and blurring effects.
            - Median filter: look for noise reduction without excessive edge damage.
            - Morphological operations: examine how erosion and dilation change object shapes.
            - Sharpening: note where edges become more visible and where noise gets emphasised.
            - Edge detection: compare Canny and Sobel outputs for boundary detection.
            - Intensity transforms: inspect how negative, log, and nth-root modify brightness and contrast.

            ### Reflection questions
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
            $$
            I(x,y) = [R, G, B]
            $$

            This is why image processing algorithms operate on arrays and matrices rather than on pictures alone.
            """
        )

    elif operation_name == "Average filter":
        st.markdown(
            r"""
            The average filter computes the local mean in a neighbourhood.
            For a region $N$ around pixel $(x,y)$,
            $$
            g(x,y)=\frac{1}{MN}\sum_{(i,j)\in N} f(i,j)
            $$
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
            $$
            g(x,y) = f(x,y) + \lambda\big(f(x,y)-\bar{f}(x,y)\big)
            $$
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
            2. Neighbourhood operations depend on the surrounding pixels.
            3. Different filters produce different trade-offs between smoothing and detail preservation.
            4. Morphology is useful for shape-based processing.
            5. Intensity transforms can reveal hidden information in low-contrast images.
            """
        )


if __name__ == "__main__":
    main()
