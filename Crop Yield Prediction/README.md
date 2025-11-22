🌾 Crop Yield Predictor

This project is a **machine learning web app** built with **Streamlit** that predicts crop yield (tons/hectare) using agricultural data from India (1997–2020). It demonstrates data preprocessing, feature engineering, model training, evaluation, and interactive predictions.


📌 Features

* Upload your own dataset (CSV) with crop, weather, and input usage details.
* Automatic **feature engineering**:

  * Fertilizer per hectare
  * Pesticide per hectare
  * Years since base year
* Train/test split with Random Forest Regressor inside a scikit-learn **Pipeline**.
* Model evaluation with **MAE, RMSE, R²**.
* Feature importance visualization.
* Interactive prediction playground (input values → get yield prediction).
* Download trained model as `.pkl` for reuse.


 📂 File Structure

├── app.py          # Streamlit application
└── README.md       # Project documentation


## 🛠️ Installation

1. Clone this repository:

   git clone https://github.com/your-username/crop-yield-predictor.git
   cd crop-yield-predictor

2. Install dependencies:

   ```bash
   pip install -r requirements.txt

   Or manually:

   ```bash
   pip install streamlit scikit-learn pandas numpy matplotlib seaborn
   ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

4. Open in your browser: [http://localhost:8501](http://localhost:8501)

---

## 📊 Dataset

The dataset should have the following columns:

* `Crop`: Crop name
* `Crop_Year`: Year of cultivation
* `Season`: Season (Kharif, Rabi, etc.)
* `State`: Indian state
* `Area`: Cultivated area (hectares)
* `Production`: Total production (metric tons)
* `Annual_Rainfall`: Rainfall (mm)
* `Fertilizer`: Fertilizer used (kg)
* `Pesticide`: Pesticide used (kg)
* `Yield`: Crop yield (tons/hectare)

> ⚠️ The dataset is not included here. You can use publicly available data sources such as [Kaggle](https://www.kaggle.com/), [FAO](https://www.fao.org/faostat/), or Indian agriculture statistics.



## 🚀 Future Improvements

* Add support for multiple ML models (XGBoost, CatBoost).
* Hyperparameter tuning with GridSearchCV or Optuna.
* Separate training and deployment pages in Streamlit.
* Integrate real-time weather APIs for forecasting yields.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙌 Acknowledgments

* Dataset sources: Government of India Agriculture Statistics, FAO, Kaggle datasets.
* Built with [Streamlit](https://streamlit.io/) and [scikit-learn](https://scikit-learn.org/).
