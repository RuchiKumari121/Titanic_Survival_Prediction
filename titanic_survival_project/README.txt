TITANIC SURVIVAL PREDICTION PROJECT

Files:
- app.py: Streamlit frontend + Logistic Regression model
- requirements.txt: dependencies
- .streamlit/config.toml: bright coral, sunshine yellow and teal theme

Run on Windows:
1. Extract this ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal > New Terminal.
4. Optional virtual environment:
   python -m venv venv
   venv\Scripts\activate
5. Install dependencies:
   pip install -r requirements.txt
6. Run:
   streamlit run app.py
7. Open http://localhost:8501 if the browser does not open automatically.

The app loads the Titanic dataset using seaborn.load_dataset('titanic').
An internet connection may be needed the first time to download the dataset.

The model predicts the binary 'survived' target. It uses pclass, sex, age,
sibsp, parch, fare, embarked and alone. Imputation, scaling and one-hot
encoding are fitted inside a pipeline after the train/test split.
