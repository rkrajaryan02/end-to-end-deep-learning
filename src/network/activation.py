import numpy as np
from src.network.layer import Layer

class Activation(Layer):
    def __init__(self, activation, activation_prime):
        super().__init__()
        self.activation = activation
        self.activation_prime = activation_prime

    def forward(self, input):
        self.input = input
        return self.activation(self.input)

    def backward(self, output_gradient):
        return np.multiply(output_gradient, self.activation_prime(self.input))

class Tanh(Activation):
    def __init__(self):
        def tanh(x):
            return np.tanh(x)

        def tanh_prime(x):
            return 1 - np.tanh(x) ** 2

        super().__init__(tanh, tanh_prime)

class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        def sigmoid_prime(x):
            s = sigmoid(x)
            return s * (1 - s)

        super().__init__(sigmoid, sigmoid_prime)

class ReLU(Activation):
    def __init__(self):
        def relu(x):
            return np.maximum(0, x)

        def relu_prime(x):
            return (x > 0).astype(int)

        super().__init__(relu, relu_prime)

class Softmax(Layer):
    def forward(self, input):
        tmp = np.exp(input - np.max(input, axis=1, keepdims=True))
        self.output = tmp / np.sum(tmp, axis=1, keepdims=True)
        return self.output

    def backward(self, output_gradient):
        # This is a bit complex for a standalone generic layer because output_gradient is usually dL/dY
        # If combined with CrossEntropy, the term cancels out nicely. 
        # For standalone softmax, the full Jacobian is needed, but we usually return J^T * grad
        # Correct implementation below
        # However, typically for simpler implementation we allow Softmax to be the last layer 
        # and handle the gradient in the Loss function (CrossEntropyWithLogits)
        # But if we must implement backward:
        # Since we process batches, the Jacobian is per sample.
        # Efficient implementation:
        # input gradient = (output_gradient - sum(output_gradient * output, axis=1)) * output
        # Let's use this efficient form.
        
        n = self.output.shape[0]
        # output_gradient shape: (batch, features)
        # self.output shape: (batch, features)
        
        # This formula is correct for row-wise softmax
        # dL/dx_i = y_i * (dL/dy_i - sum_k(y_k * dL/dy_k))
        
        tmp = np.sum(output_gradient * self.output, axis=1, keepdims=True)
        return self.output * (output_gradient - tmp)
