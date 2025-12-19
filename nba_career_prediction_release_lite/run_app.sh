#!/bin/bash
set -e
pip install -r requirements.txt
python -m streamlit run app/interactive_app.py
