# AI Internship Week 1: Basic Neural Network from Scratch

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Core%20Engine-013243.svg?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c.svg?style=for-the-badge)](https://matplotlib.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg?style=for-the-badge)]()

## 📌 Project Overview
This project satisfies the **Week 1 - Foundations of Artificial Intelligence** requirement. 
Instead of relying on high-level Machine Learning frameworks (like PyTorch or TensorFlow), this project builds a complete 2-layer Neural Network entirely from scratch using only **NumPy**. It is designed to learn and classify handwritten digits (0-9) from the MNIST dataset.

---

## 🧠 Neural Network Architecture

```mermaid
graph LR
    subgraph Input Layer
        I((784 Pixels))
    end
    
    subgraph Hidden Layer
        Z1[Z1 = W1*X + b1]
        A1((ReLU Activation))
    end
    
    subgraph Output Layer
        Z2[Z2 = W2*A1 + b2]
        A2((Softmax Activation))
    end
    
    subgraph Output
        P((10 Class Probabilities))
    end
    
    I -->|Weights 1| Z1
    Z1 --> A1
    A1 -->|Weights 2| Z2
    Z2 --> A2
    A2 --> P
```

---

## 🚀 Challenges Overcome
1. **Forward Propagation & Activation**: Implemented ReLU for the hidden layer and Softmax for the output layer to generate class probabilities.
2. **Backpropagation**: Calculated exact derivatives using calculus to perform gradient descent and update weights/biases.
3. **Loss & Accuracy**: Implemented Categorical Cross-Entropy Loss to evaluate the network's performance during training.
4. **Data Visualization**: Utilized Matplotlib to track the training progress (Loss/Accuracy curves) and visually verify test predictions.

## 🛠️ Tech Stack
* **Python 3**
* **NumPy** (Core engine for all matrix math and neural logic)
* **Matplotlib** (For UI and data visualization)
* *Note: `scikit-learn` is used strictly as a helper to download the MNIST dataset automatically. 100% of the AI logic is pure NumPy.*

## 🏃‍♂️ How to Run
1. Ensure dependencies are installed:
   ```bash
   pip install numpy matplotlib scikit-learn
   ```
2. Execute the script:
   ```bash
   python neural_network.py
   ```
3. The script will train the network and automatically open visual windows to display the results!
