# Violence Detection using Convolutional Neural Networks (CNN)

This project implements a **Convolutional Neural Network (CNN)** for detecting **real-life violence** in video clips.  
The model classifies scenes into two categories: **Violence** and **Non-Violence** by analyzing image frames extracted from videos.

---

## 1. Introduction

### Problem Statement
The goal of this project is to develop a CNN-based model capable of automatically identifying violent and non-violent scenes from videos.  
Such systems have real-world applications in:
- **Public safety and surveillance**
- **Automated content moderation**
- **Video analytics for social media and law enforcement**

---

## 2. Dataset Description

The dataset used is the **[Real-Life Violence and Non-Violence Dataset](https://www.kaggle.com/datasets/karandeep98/real-life-violence-and-nonviolence-data/data)** from Kaggle.

It contains short **video clips**, each labeled as either:
- `Violence`
- `Non-Violence`

Each video is converted into multiple **image frames** for CNN-based analysis.  
The dataset includes diverse real-world conditions such as different lighting, motion intensity, and background clutter.

---

## 3. Data Preprocessing

1. **Frame Extraction**  
   - Videos are decomposed into image frames using OpenCV.  
   - Only key representative frames are selected to reduce redundancy.

2. **Resizing**  
   - All frames are resized to **128×128 pixels** for model uniformity.

3. **Normalization**  
   - Pixel values scaled from `[0, 255]` to `[0, 1]`.

4. **Label Encoding**  
   - Violence → 1  
   - Non-Violence → 0  
   - Encoded using one-hot encoding.

5. **Train–Validation Split**  
   - 80% of the data for training  
   - 20% for validation

---

## 4. Model Design and Implementation

A **custom CNN model** was built using the **Keras Sequential API**, containing:
- **3 Convolutional Layers** (with ReLU activation)  
- **Batch Normalization** (for stable gradient flow)  
- **Max Pooling Layers** (for spatial downsampling)  
- **Dropout Layer** (for regularization)  
- **Fully Connected Layers** (for final classification)

### Model Summary
| Layer Type | Output Shape | Parameters |
|-------------|---------------|-------------|
| Conv2D + BN + MaxPool | 126×126×32 | 896 |
| Conv2D + BN + MaxPool | 61×61×64 | 18,496 |
| Conv2D + BN + MaxPool | 28×28×128 | 73,856 |
| Flatten | 25,088 | — |
| Dense + Dropout | 128 | 3,211,392 |
| Output (Softmax) | 2 | 258 |

**Total Parameters:** 3,305,794  
**Trainable Parameters:** 3,305,346

---

## 5. Why This CNN Model?

- Designed for **simplicity and computational efficiency**  
- Effectively captures **spatial features** such as motion blur, edge intensity, and posture patterns  
- Combines **batch normalization** and **dropout** for better generalization  
- Achieves **~89% validation accuracy**

---

## 6. Training and Validation

- **Optimizer:** Adam  
- **Loss Function:** Categorical Crossentropy  
- **Batch Size:** 32  
- **Epochs:** 20  
- **Validation Accuracy:** ~89.2%  
- **Validation Loss:** 0.2575  

The training process was monitored using accuracy and loss plots to prevent overfitting.

---

## 7. Results

| Metric | Training | Validation |
|--------|-----------|------------|
| Accuracy | ~0.90 | ~0.89 |
| Loss | 0.25 | 0.26 |

**Final Model Saved As:**  
- `ViolenceDetection_CNN.keras` – final trained model  
- `best_model.keras` – best validation accuracy model *(not uploaded due to size)*

---

## 8. Future Enhancements

- Incorporate **RNN/LSTM layers** for temporal sequence learning  
- Use **transfer learning** (e.g., MobileNet, ResNet50) for better feature extraction  
- Extend to **real-time violence detection** in live video streams  

---

## 10. References

- [Kaggle Dataset - Real-Life Violence and Non-Violence](https://www.kaggle.com/datasets/karandeep98/real-life-violence-and-nonviolence-data/data)  
- [TensorFlow / Keras Documentation](https://www.tensorflow.org/api_docs/python/tf/keras)  

---

### Author
**Sanjeeth Manikandan**  