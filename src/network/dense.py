import numpy as np
from src.network.layer import Layer

class Dense(Layer):
    def __init__(self, input_size, output_size):
        # He initialization or similar is better, but start with random small numbers
        self.weights = np.random.randn(input_size, output_size) * 0.1
        self.bias = np.random.randn(1, output_size) * 0.1

    def forward(self, input):
        self.input = input
        return np.dot(self.input, self.weights) + self.bias

    def backward(self, output_gradient):
        # Store gradients for the optimizer to use
        self.dweights = np.dot(self.input.T, output_gradient)
        self.dbias = np.sum(output_gradient, axis=0, keepdims=True)
        
        # Calculate input gradient
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        return input_gradient
