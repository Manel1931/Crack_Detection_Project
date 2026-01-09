# 🏗️ Crack Detection & Categorization on Snowflake

![Snowflake](https://img.shields.io/badge/Platform-Snowflake-29B5E8?style=for-the-badge&logo=snowflake)
![Python](https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)

> **Academic Project - Master 2 Artificial Intelligence** > *Université Paris 8 - Vincennes-Saint-Denis*

## 📝 Overview

This project implements an automated system for **detecting and categorizing cracks** in building structures using Cloud Computing and Computer Vision. 

The entire pipeline is deployed on the **Snowflake Data Cloud** using **Snowpark Python**, ensuring secure and scalable data processing without data extraction.

We compare two distinct approaches:
1.  **Classical Computer Vision:** Canny Edge Detection & Geometric Analysis.
2.  **Deep Learning (XAI):** ResNet50 with Grad-CAM (Explainable AI).

## 🚀 Key Features

* **Cloud-Native Processing:** All image processing runs inside Snowflake Warehouses.
* **Hybrid Analysis:** Comparison between deterministic algorithms and AI models.
* **Explainability (XAI):** Implementation of **Grad-CAM** to visualize model attention (Heatmaps).
* **Interactive Dashboard:** A Streamlit app allows users to visualize detections and adjust sensitivity thresholds in real-time.
* **Offline Model Loading:** Custom implementation to load pre-trained PyTorch models within Snowflake's secure environment (no internet access).

## 📂 Repository Structure

```bash
├── script_detection_canny.py         # Snowflake Worksheet: Classical Method (Canny + Ellipse fit)
├── script_detection_resnet_gradcam.py # Snowflake Worksheet: Deep Learning Method (ResNet50 + Grad-CAM)
├── dashboard_comparaison.py          # Streamlit Application code
├── resultats_analyse.csv             # Sample of exported results
└── README.md                         # Project documentation