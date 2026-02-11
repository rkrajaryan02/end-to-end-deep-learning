# End-to-End Deep Learning Project From Scratch

## Overview
This project implements a complete deep learning framework from scratch using Python and NumPy. It includes custom implementations of neural network layers, activation functions, loss functions, and optimizers, avoiding high-level libraries like PyTorch or TensorFlow for the core logic.

## Implemented Components
1.  **Project Structure**: Created a modular directory structure with `src`, `components`, `network`, and `utils` packages.
2.  **Custom Logger**: Implemented a robust logging system to track execution flow and errors in `logs/` directory.
3.  **Exception Handling**: Created a custom `CustomException` class to capture detailed error information including file name and line numbers.
4.  **Data Ingestion**: Developed a module to generate synthetic datasets (e.g., 'moons') and split them into training and testing sets.
5.  **Base Layer**: Defined an abstract base `Layer` class for the neural network.
6.  **Dense Layer**: Implemented fully connected layers with forward and backward propagation from scratch.
7.  **Activation Functions**: Implemented `ReLU`, `Sigmoid`, `Tanh`, and `Softmax` activations with their derivatives.
8.  **Loss Functions**: Implemented `CategoricalCrossEntropy` and `MSE` loss functions for model evaluation.
9.  **Optimizers**: Implemented `SGD` and `Adam` optimizers for parameter updates.
10. **Model Class**: Created a `Model` class to assemble layers and manage the forward/backward passes.
11. **Training Loop**: Implemented a comprehensive training loop with mini-batch processing and epoch-based logging.
12. **Main Entry Point**: Created `main.py` to orchestrate the entire pipeline from data generation to model training.

## Libraries Used
-   **NumPy**: For all matrix operations and mathematical computations.
-   **Scikit-Learn**: Only used for generating the synthetic dataset (`make_moons`) and splitting data.
-   **Matplotlib**: (Dependency included, ready for visualization extensions).
-   **Pandas**: (Dependency included for potential data manipulation).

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
