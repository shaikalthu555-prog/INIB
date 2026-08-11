# 🤖 AI Image Classification using CNN

## Intern Infobyte Internship Project

This project is an Artificial Intelligence based Image Classification
system developed using a Convolutional Neural Network (CNN).

The model is trained using the CIFAR-10 dataset and can classify
images into 10 different categories.

---

## 🎯 Project Objective

The objective of this project is to develop an AI model that can
automatically classify images into predefined categories.

---

## 📊 Dataset

The project uses the CIFAR-10 dataset.

CIFAR-10 contains 60,000 color images belonging to 10 classes.

### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The images are 32 × 32 pixels in size.

---

## 🧠 Machine Learning Model

A Convolutional Neural Network (CNN) is used for image classification.

### Model Architecture

- Convolutional Layer
- Max Pooling Layer
- Convolutional Layer
- Max Pooling Layer
- Convolutional Layer
- Flatten Layer
- Dense Layer
- Output Layer

The output layer contains 10 neurons corresponding to the 10 CIFAR-10
classes.

---

## 📈 Model Performance

The trained model achieved approximately:

**Test Accuracy: 70.71%**

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pillow
- Matplotlib
- Streamlit

---

## 📁 Project Structure

```text
INIB/
│
├── app/
│   └── app.py
│
├── dataset/
│
├── model/
│   ├── accuracy.png
│   ├── cifar10_model.keras
│   └── train_model.py
│
├── requirements.txt
└── README.md