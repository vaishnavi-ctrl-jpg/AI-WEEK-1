import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DATA LOADING 
# ==========================================
def load_data():
    """
    Loads the MNIST dataset. 
    We use sklearn ONLY to fetch the dataset to avoid manually parsing binary files.
    The neural network itself is 100% NumPy.
    """
    try:
        from sklearn.datasets import fetch_openml
        print("Fetching MNIST dataset (this might take a minute)...")
        # Fetching MNIST 784 dataset
        mnist = fetch_openml('mnist_784', version=1, cache=True, parser='auto')
        
        # Normalize pixel values to be between 0 and 1
        X = mnist.data.to_numpy() / 255.0 
        Y = mnist.target.to_numpy().astype(int)
        
        # We transpose X because our network expects features as rows and examples as columns
        # Shape becomes: (784 features, 70000 examples)
        X_train, X_test = X[:60000].T, X[60000:].T
        Y_train, Y_test = Y[:60000], Y[60000:]
        
        return X_train, Y_train, X_test, Y_test
    except ImportError:
        print("Error: scikit-learn is not installed.")
        print("Please run: pip install scikit-learn")
        print("Note: sklearn is ONLY used to download the dataset. The AI is pure NumPy.")
        return None, None, None, None

# ==========================================
# 2. ACTIVATION FUNCTIONS
# ==========================================
def relu(Z):
    """ReLU activation function (returns 0 if negative, Z if positive)"""
    return np.maximum(0, Z)

def relu_derivative(Z):
    """Derivative of ReLU for backpropagation"""
    return Z > 0

def softmax(Z):
    """Softmax activation for the output layer to get probabilities"""
    # Shift Z for numerical stability (prevents exploding exponentials)
    Z_shifted = Z - np.max(Z, axis=0)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=0)

# ==========================================
# 3. NEURAL NETWORK ARCHITECTURE
# ==========================================
def init_params(input_size, hidden_size, output_size):
    """Initialize weights and biases"""
    # Using 'He initialization' which works well with ReLU
    W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2. / input_size)
    b1 = np.zeros((hidden_size, 1))
    W2 = np.random.randn(output_size, hidden_size) * np.sqrt(2. / hidden_size)
    b2 = np.zeros((output_size, 1))
    return W1, b1, W2, b2

def forward_prop(W1, b1, W2, b2, X):
    """Forward pass through the network"""
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def one_hot(Y):
    """Convert integer labels to one-hot encoded vectors"""
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T

def compute_loss(A2, Y):
    """Calculate Categorical Cross-Entropy Loss"""
    m = Y.size
    one_hot_Y = one_hot(Y)
    # Add epsilon to prevent log(0) errors
    epsilon = 1e-15
    loss = -1/m * np.sum(one_hot_Y * np.log(A2 + epsilon))
    return loss

def backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y):
    """Calculate gradients (Backpropagation)"""
    m = Y.size
    one_hot_Y = one_hot(Y)
    
    # Gradients for layer 2
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * dZ2.dot(A1.T)
    db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)
    
    # Gradients for layer 1
    dZ1 = W2.T.dot(dZ2) * relu_derivative(Z1)
    dW1 = 1 / m * dZ1.dot(X.T)
    db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)
    
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    """Update weights and biases using gradient descent"""
    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2
    return W1, b1, W2, b2

# ==========================================
# 4. TRAINING & EVALUATION
# ==========================================
def get_predictions(A2):
    return np.argmax(A2, 0)

def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size

def train_network(X, Y, learning_rate, iterations, hidden_size=128):
    input_size = X.shape[0]  # 784 pixels
    output_size = len(np.unique(Y)) # 10 digits (0-9)
    
    W1, b1, W2, b2 = init_params(input_size, hidden_size, output_size)
    
    loss_history = []
    acc_history = []
    
    print(f"Network Architecture: {input_size} -> {hidden_size} -> {output_size}")
    
    for i in range(iterations):
        # 1. Forward Propagation
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        
        # 2. Backward Propagation
        dW1, db1, dW2, db2 = backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
        
        # 3. Update Weights
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate)
        
        # Record and print metrics every 10 iterations
        if i % 10 == 0:
            predictions = get_predictions(A2)
            accuracy = get_accuracy(predictions, Y)
            loss = compute_loss(A2, Y)
            loss_history.append(loss)
            acc_history.append(accuracy)
            print(f"Iteration {i:03d} | Loss: {loss:.4f} | Accuracy: {accuracy*100:.2f}%")
            
    return W1, b1, W2, b2, loss_history, acc_history

# ==========================================
# 5. VISUALIZATION
# ==========================================
def plot_metrics(loss_history, acc_history):
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Plot Loss on left y-axis
    color = 'tab:red'
    ax1.set_xlabel('Iterations (x10)')
    ax1.set_ylabel('Loss', color=color)
    ax1.plot(loss_history, color=color, label='Loss', marker='o')
    ax1.tick_params(axis='y', labelcolor=color)

    # Plot Accuracy on right y-axis
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Accuracy', color=color)
    ax2.plot(acc_history, color=color, label='Accuracy', marker='s')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title("Neural Network Training Progress")
    plt.show()

def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    predictions = get_predictions(A2)
    return predictions

def visualize_prediction(index, W1, b1, W2, b2, X, Y):
    current_image = X[:, index, None]
    prediction = make_predictions(current_image, W1, b1, W2, b2)
    label = Y[index]
    
    # Reshape the 784-pixel flat array back into a 28x28 image grid
    current_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_image, interpolation='nearest')
    plt.title(f"AI Predicted: {prediction[0]} | Actual Truth: {label}")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test = load_data()
    
    if X_train is not None:
        print("\n--- Starting Training ---")
        # Train for 200 iterations with learning rate 0.1 and 64 hidden nodes
        W1, b1, W2, b2, loss_hist, acc_hist = train_network(
            X_train, Y_train, learning_rate=0.1, iterations=200, hidden_size=64
        )
        
        print("\n--- Training Complete! Plotting Metrics... ---")
        plot_metrics(loss_hist, acc_hist)
        
        print("\n--- Testing on Unseen Data ---")
        test_predictions = make_predictions(X_test, W1, b1, W2, b2)
        test_accuracy = get_accuracy(test_predictions, Y_test)
        print(f"Final Test Accuracy: {test_accuracy*100:.2f}%")
        
        print("\n--- Visualizing a Random Test Prediction ---")
        # Visualize a random test image and its prediction
        random_index = np.random.randint(0, X_test.shape[1])
        visualize_prediction(random_index, W1, b1, W2, b2, X_test, Y_test)
