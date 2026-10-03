import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import cv2

# -------------------------------------------------------------------
# New Computer Vision Application
# -------------------------------------------------------------------
# 1. Select webcam for video stream
# 2. 
# -------------------------------------------------------------------

st.set_page_config(page_title="Computer Vision Stream", layout="centered")
st.title("Webcam Live Feed")
st.write("Click **START** below, or use the **Select Device** dropdown to choose between your cameras.")

# Define a processor class where your MSc Computer Vision logic will live
class VideoProcessor(VideoProcessorBase):
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # 1. Convert WebRTC frame to an OpenCV BGR numpy array
        img = frame.to_ndarray(format="bgr24")

        # ---------------------------------------------------------
        # INSERT YOUR COMPUTER VISION PROCESSING HERE
        # Example: Putting resolution text on the frame
        # ---------------------------------------------------------
        cv2.putText(
            img, 
            "OpenCV Active", 
            (20, 40), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0), 
            2
        )

        # 2. Return the processed frame back to the Streamlit UI
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Initialize the streamer widget
webrtc_streamer(
    key="msc-cv-stream",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={
        "video": {"width": 640, "height": 480},
        "audio": False,
    },
    async_processing=True,
)
