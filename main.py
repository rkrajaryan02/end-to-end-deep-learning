import numpy as np
import sys
from src.components.data_ingestion import DataIngestion
from src.network.model import Model
from src.network.dense import Dense
from src.network.activation import Tanh, Softmax, ReLU
from src.network.loss import CategoricalCrossEntropy
from src.network.optimizer import Adam, SGD
from src.components.model_trainer import ModelTrainer
from src.utils.logger import logging
from src.utils.exception import CustomException

def one_hot(y, n_classes=2):
    return np.eye(n_classes)[y.reshape(-1)]

def main():
    try:
        logging.info("Starting execution in main.py")
        
        # 1. Data Ingestion
        logging.info("Initiating data ingestion")
        ingestion = DataIngestion()
        x_train_path, x_test_path, y_train_path, y_test_path = ingestion.initiate_data_ingestion()

        X_train = np.load(x_train_path)
        X_test = np.load(x_test_path)
        y_train = np.load(y_train_path)
        y_test = np.load(y_test_path)

        logging.info(f"Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        # 2. Preprocessing
        # One-hot encode targets for Softmax/CategoricalCrossEntropy
        y_train_enc = one_hot(y_train.astype(int))
        y_test_enc = one_hot(y_test.astype(int))

        # 3. Build Model
        logging.info("Building Neural Network Model")
        model = Model()
        model.add(Dense(2, 16)) # Input features: 2 (x, y coordinates from make_moons)
        model.add(ReLU())
        model.add(Dense(16, 16))
        model.add(ReLU())
        model.add(Dense(16, 2)) # Output classes: 2
        model.add(Softmax())

        # 4. Compile
        optimizer = Adam(learning_rate=0.01)
        loss_fn = CategoricalCrossEntropy()
        trainer = ModelTrainer()

        # 5. Train
        logging.info("Starting training")
        trainer.train(model, X_train, y_train_enc, X_test, y_test_enc, epochs=100, batch_size=32, optimizer=optimizer, loss_fn=loss_fn)
        
    except Exception as e:
        logging.error(f"Error in main: {e}")
        raise CustomException(e, sys)

if __name__ == "__main__":
    main()
