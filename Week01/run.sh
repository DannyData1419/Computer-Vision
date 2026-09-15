#!/bin/bash

# run.sh
# Simple launcher for the spatial filtering demo app.
# This script activates the project virtual environment and starts Streamlit.

cd "$(dirname "$0")"
source .venv/bin/activate
streamlit run app.py
