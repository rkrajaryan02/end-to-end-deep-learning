import numpy as np
from src.utils.logger import logging
from src.utils.exception import CustomException
import sys

class ModelTrainer:
    def __init__(self):
        pass

    def train(self, model, X_train, y_train, X_test, y_test, epochs, batch_size, optimizer, loss_fn):
        logging.info("Starting model training")
        try:
            train_loss_history = []
            test_loss_history = []

            for epoch in range(epochs):
                loss = 0
                # Shuffle data
                indices = np.random.permutation(len(X_train))
                X_train = X_train[indices]
                y_train = y_train[indices]

                # Mini-batch training
                for i in range(0, len(X_train), batch_size):
                    X_batch = X_train[i:i+batch_size]
                    y_batch = y_train[i:i+batch_size]

                    # Forward pass
                    output = model.forward(X_batch)

                    # Calculate loss
                    loss += loss_fn.calculate_loss(y_batch, output)

                    # Backward pass
                    grad = loss_fn.calculate_gradient(y_batch, output)
                    model.backward(grad)

                    # Optimize
                    model.step(optimizer)

                loss /= (len(X_train) // batch_size)
                train_loss_history.append(loss)

                # Evaluation
                test_output = model.forward(X_test)
                test_loss = loss_fn.calculate_loss(y_test, test_output)
                test_loss_history.append(test_loss)
                
                if (epoch + 1) % 10 == 0:
                    logging.info(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss:.4f}, Test Loss: {test_loss:.4f}")
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss:.4f}, Test Loss: {test_loss:.4f}")

            logging.info("Model training completed")
            return train_loss_history, test_loss_history

        except Exception as e:
            raise CustomException(e, sys)
