import numpy as np

class Loss:
    def calculate_loss(self, y_true, y_pred):
        raise NotImplementedError

    def calculate_gradient(self, y_true, y_pred):
        raise NotImplementedError

class MSE(Loss):
    def calculate_loss(self, y_true, y_pred):
        return np.mean(np.power(y_true - y_pred, 2))

    def calculate_gradient(self, y_true, y_pred):
        return 2 * (y_pred - y_true) / np.size(y_true)

class CrossEntropy(Loss):
    def calculate_loss(self, y_true, y_pred):
        # Add epsilon to prevent log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) # Binary Cross Entropy?
        # Or Categorical?
        # Usually for general purpose we assume one-hot encoded y_true if categorical.
        # If y_true is labels, we need to convert. 
        # Let's assume binary classification or multilabel for now based on formula above.
        # But if we use Softmax, we likely want Categorical Cross Entropy.
        # " -np.sum(y_true * np.log(y_pred)) / size "
        
        # Let's implement Categorical Cross Entropy (assuming y_pred is output of Softmax)
        # return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    # Let's rename to BinaryCrossEntropy for the first one and Categorical for the second.
    # The user asked for "new multilayer neural network", usually implies classification.
    # I'll implement Categorical Cross Entropy as default 'CrossEntropy'.
    pass

class CategoricalCrossEntropy(Loss):
    def calculate_loss(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    def calculate_gradient(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        # dL/dy_pred = - y_true / y_pred
        return -y_true / y_pred / y_pred.shape[0] # Normalizing by batch size if mean reduction

