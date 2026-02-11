import numpy as np

class Optimizer:
    def step(self, layer):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, layer):
        if hasattr(layer, 'weights'):
            layer.weights -= self.learning_rate * layer.dweights
            layer.bias -= self.learning_rate * layer.dbias

class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

    def step(self, layer):
        if hasattr(layer, 'weights'):
            # Initialize state if not present
            if not hasattr(layer, 'm_weights'):
                layer.m_weights = np.zeros_like(layer.weights)
                layer.v_weights = np.zeros_like(layer.weights)
                layer.m_bias = np.zeros_like(layer.bias)
                layer.v_bias = np.zeros_like(layer.bias)
                layer.t = 0
            
            layer.t += 1
            
            # Update weights
            layer.m_weights = self.beta1 * layer.m_weights + (1 - self.beta1) * layer.dweights
            layer.v_weights = self.beta2 * layer.v_weights + (1 - self.beta2) * (layer.dweights ** 2)
            
            m_hat_weights = layer.m_weights / (1 - self.beta1 ** layer.t)
            v_hat_weights = layer.v_weights / (1 - self.beta2 ** layer.t)
            
            layer.weights -= self.learning_rate * m_hat_weights / (np.sqrt(v_hat_weights) + self.epsilon)
            
            # Update bias
            layer.m_bias = self.beta1 * layer.m_bias + (1 - self.beta1) * layer.dbias
            layer.v_bias = self.beta2 * layer.v_bias + (1 - self.beta2) * (layer.dbias ** 2)
            
            m_hat_bias = layer.m_bias / (1 - self.beta1 ** layer.t)
            v_hat_bias = layer.v_bias / (1 - self.beta2 ** layer.t)
            
            layer.bias -= self.learning_rate * m_hat_bias / (np.sqrt(v_hat_bias) + self.epsilon)
