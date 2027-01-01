# ⚡ Smart Home Energy Consumption Prediction

### AI-Powered Energy Prediction Using Artificial Neural Networks

## 📌 Project Overview

Smart Home Energy Consumption Prediction is a Machine Learning project designed to predict household energy consumption using historical energy data.

The project uses an Artificial Neural Network (ANN) trained with the Backpropagation algorithm to learn consumption patterns and generate predictions.

A Streamlit dashboard provides an interactive interface for users to explore energy consumption and predictions.

## 🎯 Project Objectives

- Predict household energy consumption.
- Analyze historical energy consumption patterns.
- Apply Artificial Neural Networks in a real-world application.
- Develop an interactive prediction dashboard.
- Demonstrate the practical application of Machine Learning.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Artificial Neural Network (ANN)
- Backpropagation Algorithm
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

## 📂 Project Structure

```text
Smart-Home-Energy-Prediction/
│
├── assets/
│   └── consumption_graph.png
│
├── dataset/
│   └── energydata_complete.csv
│
├── model/
│   ├── ann_energy_model.keras
│   ├── scalers.pkl
│   └── train_model.py
│
├── utils/
│   └── preprocessing.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

Dataset used: `energydata_complete.csv`

The dataset contains historical household energy consumption information and environmental measurements.

## 🧠 Machine Learning Algorithm

**Artificial Neural Network (ANN)**

The ANN model learns relationships between input features and energy consumption through training.

**Backpropagation** is used to calculate errors and update the network weights to improve predictions.

## ⚙️ Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/rohitsahu-codes/Smart-Home-Energy-Prediction.git
```

### Step 2: Open Project Directory

```bash
cd Smart-Home-Energy-Prediction
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Environment (Windows)

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

## 📈 Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## 💻 Application

The Streamlit dashboard provides an interactive interface for exploring energy consumption and generating predictions.

## 🚀 Future Improvements

- Improve prediction accuracy.
- Integrate real-time smart meter data.
- Add energy consumption forecasting.
- Develop an IoT-based smart home integration.
- Add electricity cost estimation.

## 👨‍💻 Author

**Rohit Sahu**

GitHub: https://github.com/rohitsahu-codes

## 📜 License

This project is developed for educational and academic purposes.