# Spatial Filtering Image Processing Demo

![Week 1 demo screenshot](../Illustrations/Week01.png)

This project is a small teaching application designed for digital image processing students. It demonstrates common spatial filtering techniques for images:

- Average filter
- Median filter
- Sharpening filter

## Features

- Upload any local image
- Select a spatial filtering method from the interface
- Adjust the kernel size interactively
- Compare the original image and the processed result side by side
- Includes educational explanations and comments in the source code

## Setup

Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Then open the local address shown in the terminal, usually:

```text
http://localhost:8501
```

## Academic notes

This app is intentionally commented to help students understand how spatial filtering works in practice. The code demonstrates:

- neighbourhood-based processing
- kernel size selection
- low-pass smoothing via averaging
- median filtering for impulse-noise reduction
- sharpening using local contrast enhancement

## File overview

- `app.py` — main Streamlit application with detailed teaching comments
- `requirements.txt` — Python dependencies
