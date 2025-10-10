#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Week 11: Introduction to Deep Learning
# Theory: Study neural networks, basics of deep learning, and introduction to Keras and TensorFlow.
# Hands-On: Build a simple neural network using Keras.
# Client Project: Implement a simple neural network for image classification(e.g. MNIST dataset).


# **What is Deep Learning?**
# - Deep Learning (DL) is a subset of Machine Learning (ML) that uses Artificial Neural Networks with many layers to learn from large amounts of data.

# **1. Theory: Study neural networks, basics of deep learning, and introduction to Keras and TensorFlow.**

# **What is a Neural Network?**
# 
# - A Neural Network is a computer model inspired by how the human brain works.
# - It is made up of small units called neurons, which are connected in layers to process information.
# 
# - A simple neural network has three main parts:
# - Input Layer – takes the input data (e.g., pixel values of an image)
# - Hidden Layers – where computation happens (the “learning” part)
# - Output Layer – gives the final result (e.g., “cat” or “dog”)
#     
# - Example:
# 
# - If we want to classify emails as spam or not spam:
# - Inputs: words and their frequencies in the email
# - Hidden layer: network learns which words are more “spammy”
# - Output: probability of being spam (e.g., 0.9 → spam)

# **How a Neural Network Learns**
# 
# - The learning process involves:
# 
# - Forward Propagation –
#     - The input data passes through layers and produces an output.
# 
# - Loss Calculation –
#     - The network checks how wrong it was (using a loss function).
# 
# - Backward Propagation (Backprop) –
#     - The network adjusts its internal weights to reduce the error.
# 
# - Optimization –
#     - Uses algorithms like Gradient Descent to minimize loss over many iterations (called epochs).

# **Deep Learning**
# - Deep Learning is a branch of Machine Learning (ML) that focuses on teaching computers to learn .
# - make decisions inspired by how the human brain works — using structures called Artificial Neural Networks (ANNs).

# - Deep Learning uses neural networks with many layers (hence “deep”) to automatically learn features and patterns from large amounts of data.
# 
# - For example:
#     - Instead of a programmer telling a computer how to recognize a cat.
#     - deep learning model learns the features (eyes, ears, shape, fur) automatically from thousands of cat images.

# **How It Works**
# 
# - A deep learning model has layers of neurons, just like the human brain:
# - Input Layer: Receives the raw data (like an image or text).
# - Hidden Layers: Extract important features step by step.
# - Output Layer: Gives the final prediction (e.g., “This is a cat”).
# - Each connection between neurons has weights, which adjust as the model learns — improving prediction accuracy.

# - Deep Learning Frameworks
# 
#     - TensorFlow
#     - Keras
#     - PyTorch

# **What is Keras?**

# - Keras is a high-level Deep Learning framework written in Python that makes it easy to build and train neural networks
# - Keras = Easy way to build Deep Learning models using TensorFlow.
# - Basic Structure of a Keras Model
# - Here’s the typical flow when using Keras:
# 
#     - Import Libraries
#     - Load Data
#     - Build Model
#     - Compile Model
#     - Train Model
#     - Evaluate or Predict

# **Types of Models You Can Build in Keras**
# 
# - CNN (Convolutional Neural Network) → Image classification.
# - RNN/LSTM (Recurrent Neural Network) → Text or time-series analysis.
# - Autoencoder → Data compression / anomaly detection.
# - Transfer Learning Models → Using pretrained models like VGG16, ResNet, etc.

# **TensorFlow**

# - TensorFlow is an open-source deep learning framework developed by Google.
# - It is used to build, train, and deploy machine learning and deep learning models.
# 
# **How it works**
# 
# - Data is represented as tensors (multi-dimensional arrays).
# - These tensors flow through a series of operations (called layers).
# - Each layer helps the system learn patterns and make predictions

# **What you can do with TensorFlow**
# 
# - Recognize images (cats, dogs, faces)
# - Translate languages 
# - Create chatbots 
# - Predict stock prices 
# - Detect diseases from X-rays 

# **2. Hands-On: Build a simple neural network using Keras**

# **Goal**
# 
# - Build and train a neural network that classifies flowers into:
#     - Setosa
#     - Versicolor
#     - Virginica

# **Import Libraries**

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical


# In[1]:


import struct
print(struct.calcsize("P") * 8)


# **Load and prepare the data**

# In[ ]:


# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values to 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Convert labels to one-hot encoding
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)


# **Build the neural network**

# In[ ]:


model = Sequential([
    Flatten(input_shape=(28,28)),      # Flatten 28x28 image to 1D
    Dense(128, activation='relu'),     # Hidden layer with 128 neurons
    Dense(10, activation='softmax')    # Output layer for 10 digits
])


# **Compile the model**

# In[ ]:


model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])


# **Train the model**

# In[ ]:


model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.2)


# **Test the model**

# In[ ]:


test_loss, test_acc = model.evaluate(x_test, y_test)
print("Test Accuracy:", test_acc)


# **3. Client Project: Implement a simple neural network for image classification(e.g. MNIST dataset).**

# **Project Objective**
# 
# - To develop a simple neural network using Keras that can classify handwritten digits (0–9) from the MNIST dataset with high accuracy.

# **Tools and Technologies**
# 
# - Programming Language: Python
# 
# - Frameworks: TensorFlow, Keras
# 
# - IDE: Jupyter Notebook
# 
# - Dataset: MNIST (70,000 grayscale images of handwritten digits)
# 
# - Libraries Used: tensorflow, numpy, matplotlib

# In[ ]:


# 🧠 Simple Neural Network for Image Classification (MNIST)

# Step 1: Import Libraries
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# Step 2: Load and Prepare Data
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Step 3: Visualize One Sample
plt.imshow(x_train[0], cmap='gray')
plt.title("Example Digit")
plt.show()

# Step 4: Build Model
model = Sequential([
    Flatten(input_shape=(28, 28)),      # Converts 2D image (28x28) into 1D
    Dense(128, activation='relu'),      # Hidden layer
    Dense(10, activation='softmax')     # Output layer (10 classes: 0–9)
])

# Step 5: Compile Model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Step 6: Train Model
model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.2)

# Step 7: Evaluate Model
test_loss, test_acc = model.evaluate(x_test, y_test)
print("\n✅ Test Accuracy:", test_acc)

# Step 8: Make Prediction
predictions = model.predict(x_test)
print("\nPredicted label for first test image:", predictions[0].argmax())

