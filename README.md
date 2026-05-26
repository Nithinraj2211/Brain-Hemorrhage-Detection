## 🧠 Hybrid ML & Deep Learning Approach for Brain Hemorrhage Detection

A clinical decision-support system that combines **Support Vector Machine (SVM)** and a 
**VGG-based Convolutional Neural Network (CNN)** to automatically detect intracerebral 
hemorrhage (ICH) from brain CT scan images. Built as a final-year B.Tech project at 
SRM Institute of Science and Technology, Ramapuram.

### 🔍 Overview

Intracerebral hemorrhage is a life-threatening condition requiring rapid, accurate diagnosis. 
Radiologists face increasing workloads and miss hemorrhages at rates of 3–9% under time 
pressure. This system addresses that gap by providing a hybrid AI-powered second opinion 
in under one second.

The two models operate in parallel:
- **SVM pathway** — grayscale CT images are normalized to 90×90 pixels, reduced via PCA, 
  and classified using a trained SVM for fast, interpretable inference.
- **CNN pathway** — images are resized to 150×150 pixels and passed through a VGG-style 
  deep network that learns high-level hemorrhagic features automatically.

When both models agree, diagnostic confidence is high. When they disagree, the case is 
flagged for radiologist review — mimicking a real clinical triage workflow.

### 📊 Performance

| Model       | Accuracy  |
|-------------|-----------|
| SVM alone   | ~91%      |
| VGG-CNN alone | ~94%    |
| **Hybrid (SVM + VGG)** | **96–97%** |

### 🛠️ Tech Stack

- **ML/DL:** Python, Scikit-learn, TensorFlow/Keras, PCA
- **Architecture:** VGG-style CNN + SVM ensemble
- **Web Interface:** Flask (REST API + frontend)
- **Dataset:** Brain CT hemorrhage image dataset (binary labeled)

### 🚀 Features

- Upload CT scan images via a web interface and receive predictions in < 1 second
- Dual-model fusion with confidence scoring
- Automatic escalation flag when models disagree
- Designed for use by clinical staff without any coding knowledge

### 🎯 Use Case

Designed as a **radiologist-assist tool** for emergency settings, rural hospitals, 
and high-volume diagnostic centers where immediate triage support is critical.
