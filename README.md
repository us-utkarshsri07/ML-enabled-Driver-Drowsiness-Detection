<!-- Project README -->

# 🚗 ML-Enabled Driver Drowsiness Detection System using MobileNetV2

A real-time **Driver Drowsiness Detection System** built using **Deep Learning (CNN + Transfer Learning)** that detects drowsiness from live webcam input and alerts the user.

This project uses **MobileNetV2** for efficient feature extraction and **OpenCV** for real-time face detection.

---

## 📌 Features

- Real-time webcam based detection  
- Transfer Learning using MobileNetV2  
- Binary classification: **Drowsy / Alert**  
- Face detection using Haar Cascades  
- Lightweight and CPU-friendly  
- Modular, clean project structure  
- Ready for future extensions (alarm, eye detection, MediaPipe)

---

## 🧠 Model Overview

- **Base Model:** MobileNetV2 (pretrained on ImageNet)  
- **Input Size:** 227 × 227 × 3  
- **Head Layers:**
  - Global Average Pooling
  - Dense (128, ReLU)
  - Dropout (0.5)
  - Dense (1, Sigmoid)
- **Loss:** Binary Cross-Entropy  
- **Optimizer:** Adam  
- **Metric:** Accuracy  

---

## 📂 Project Structure


---

## 📌 Structure Explanation

| Folder / File | Purpose |
|--------------|--------|
| `dataset/` | Training images (not pushed to GitHub) |
| `models/` | Saved trained models (`.h5`) |
| `notebooks/` | EDA and experiments |
| `exploratory_data_analysis` | EDA |
| `reports/` | Evaluation outputs, plots |
| `src/` | Core application code |
| `config.py` | Paths, constants, hyperparameters |
| `utils.py` | Image preprocessing helpers |
| `train.py` | Model training |
| `evaluate.py` | Metrics and confusion matrix |
| `realtime_detect.py` | Webcam-based detection |
| `requirements.txt` | Dependencies |
| `README.md` | Project documentation |
| `.gitignore` | Ignore datasets, models, cache |

---

## 📁 Dataset

Two classes:
- **Drowsy**
- **Non_Drowsy**

Image augmentation applied:
- Rotation
- Brightness variation
- Horizontal flipping

DATASET LINK:**https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd**

---

## ⚠️ Known Limitations

- Haar Cascade struggles in low-light conditions  
- Single-frame predictions can be noisy  
- Alarm logic not yet implemented  
- Eye-specific detection not added  

---

## 🔮 Future Improvements

- Temporal smoothing (multi-frame decision)
- Audio alarm for sustained drowsiness
- Eye-only detection
- Mobile deployment
- MediaPipe FaceMesh integration

---

## 🧑‍💻 Tech Stack

- Python 3.11  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- Scikit-learn  

---

## 🚀 How to Run (from project root)

```bash
python -m src.train
python -m src.evaluate
python -m src.realtime_detect
```


## 📄 License

This project is for **educational purposes**.

---

## ⭐ If You Like This Project

Give it a ⭐ on GitHub and feel free to fork or contribute.
