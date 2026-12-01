# IT351 - IoT Kitchen Temperature Prediction

1. PROJECT DESCRIPTION

This project uses historical IoT temperature and humidity sensor readings to predict the next kitchen temperature reading after 10 minutes.
The dataset comes from the UCI Appliances Energy Prediction collection.
The project focuses on predicting temperature, not energy consumption, using Linear Regression.

2. PROJECT FILES

main.py
Data preprocessing, exploratory data analysis (EDA), visualization, model training, and evaluation.

app.py
Interactive dashboard developed using Streamlit.

cleaned_dataset.csv
Input sensor data containing date, T1, and RH_1.

requirements.txt
Required Python libraries.

outputs/
Generated data files, prediction results, evaluation metrics, and charts.

3. HOW TO RUN THE PROJECT

1.Open the project folder in PyCharm.
2.Configure a Python 3.11 interpreter.
3.Install the required libraries:

python -m pip install -r requirements.txt

4. Run main.py to generate the output files.
5. Start the interactive dashboard:

python -m streamlit run app.py

6. Open the dashboard in your browser:

http://localhost:8501

4. DASHBOARD SECTIONS

The dashboard contains five interactive sections:

- Overview:** General dataset information and sensor statistics.
- Temperature:** Historical kitchen temperature visualization.
- Humidity:** Historical humidity visualization.
- Prediction:** Comparison between actual and predicted temperatures.
- Evaluation:** Model performance metrics.

5. EXPECTED RESULTS

| Description | Expected Value |
|---|---:|
| Dataset Records | 19,735 |
| Machine Learning Records | 19,734 |
| Training Records | 15,787 |
| Testing Records | 3,947 |
| MAE | 0.0271 |
| MSE | 0.0018 |
| R2 Score | 0.9986 |

6. SUBMISSION NOTES

Include the following files and folders in the final submission:

- main.py
- app.py
- cleaned_dataset.csv
- requirements.txt
- outputs/

Do not include the following folders:

- .venv
- .idea
- __pycache__

7. IMPORTANT NOTE

The dashboard uses historical IoT sensor readings and does not represent live IoT sensor measurements.
The prediction model uses Linear Regression with T1 and RH_1 as input features to predict the next temperature reading.