import os
import sys
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from src.utils.exception import CustomException
from src.utils.logger import logging

class DataIngestion:
    def __init__(self):
        self.data_path = os.path.join(os.getcwd(), 'data')
        os.makedirs(self.data_path, exist_ok=True)

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            logging.info("Generating synthetic data (make_moons)")
            # Generate synthetic data
            X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
            y = y.reshape(-1, 1) # Reshape for neural network compatibility

            logging.info("Train test split initiated")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            logging.info(f"Saving data to {self.data_path}")
            # Save data
            np.save(os.path.join(self.data_path, 'X_train.npy'), X_train)
            np.save(os.path.join(self.data_path, 'X_test.npy'), X_test)
            np.save(os.path.join(self.data_path, 'y_train.npy'), y_train)
            np.save(os.path.join(self.data_path, 'y_test.npy'), y_test)

            logging.info("Ingestion of the data is completed")

            return (
                os.path.join(self.data_path, 'X_train.npy'),
                os.path.join(self.data_path, 'X_test.npy'),
                os.path.join(self.data_path, 'y_train.npy'),
                os.path.join(self.data_path, 'y_test.npy')
            )
        except Exception as e:
            raise CustomException(e, sys)

if __name__=="__main__":
    obj = DataIngestion()
    obj.initiate_data_ingestion()
