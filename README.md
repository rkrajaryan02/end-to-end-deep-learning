# End-to-End Deep Learning Project From Scratch

## Overview
This project implements a complete deep learning framework from scratch using Python and NumPy. It includes custom implementations of neural network layers, activation functions, loss functions, and optimizers, avoiding high-level libraries like PyTorch or TensorFlow for the core logic.

## Features
- **Custom Neural Network Layers**: Dense (Fully Connected) layers.
- **Activation Functions**: ReLU, Sigmoid, Tanh, Softmax.
- **Optimizers**: Stochastic Gradient Descent (SGD), Adam.
- **Loss Functions**: Mean Squared Error (MSE), Cross-Entropy Loss.
- **Data Pipeline**: Synthetic data generation and management.
- **Robustness**: Custom logging and exception handling.

## Project Structure
```
deep_learning_project/
├── data/              # Generated datasets
├── logs/              # Execution logs
├── src/
│   ├── components/    # Data ingestion and training modules
│   ├── network/       # Core neural network implementation
│   └── utils/         # Logger and exception handlers
├── main.py            # Entry point
└── requirements.txt   # Dependencies
```

## Setup
1. Clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate the environment:
   - Windows: `venv\Scripts\activate`
   - Unix/MacOS: `source venv/bin/activate`
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the main script to train the model on synthetic data:
```bash
python main.py
```
