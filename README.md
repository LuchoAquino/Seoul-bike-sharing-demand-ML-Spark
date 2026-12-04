# Seoul Bike Sharing Demand – Machine Learning with Apache Spark

Final project of the **IBDS (Big Data) course at IMT**. The goal is to predict **how many public bikes are rented each hour in Seoul** from the weather, the time of day and the type of day, using **Apache Spark** from start to finish.

## What the notebook does

1. **Loads** the CSV with Spark and describes the dataset.
2. **Simulates dirty data**: missing values, impossible values, inconsistent text and duplicates are injected on purpose to demonstrate a cleaning pipeline.
3. **Saves and reads the data in Parquet**.
4. **Diagnoses and cleans** the data with the Spark DataFrame API.
5. **Explores** the data with **Spark SQL**, a window function and the **pandas API on Spark** (interactive plotly charts).
6. Computes **correlations** with Spark ML.
7. Builds a **Spark ML Pipeline**:
   - **Transformers**: `SQLTransformer`, `VectorAssembler`.
   - **Estimators**: `Imputer`, `StringIndexer`, `OneHotEncoder`, `StandardScaler`.
   - **Two models**: `LinearRegression` and `RandomForestRegressor`.
   - **Evaluation**: `RegressionEvaluator` (RMSE, MAE, R²) against a baseline.
   - **Tuning**: `ParamGridBuilder` + `CrossValidator`.

## Results (test set)

| Model | Features | RMSE | MAE | R² |
|---|---|---|---|---|
| Baseline (mean) | – | 653.7 | 517.5 | 0.00 |
| Linear Regression | 12 | 378.1 | 282.3 | 0.665 |
| Random Forest | 12 | 213.0 | 140.3 | 0.894 |
| Random Forest | 8 | 207.7 | 134.4 | 0.899 |
| Random Forest (tuned, `maxDepth=15`) | 8 | 186.9 | 118.7 | **0.918** |

## Repository structure

```
├── seoul_bike_demand.ipynb   # the whole project (EDA + ML pipeline)
├── data/
│   └── SeoulBikeData.csv     # original dataset (UCI)
├── requirements.txt          # Python dependencies
└── README.md
```

The Parquet files (`data/*.parquet`) and the virtual environment are **not** included: the notebook creates the Parquet files when it runs, and the environment is rebuilt from `requirements.txt`.

## How to run it

In an environment with PySpark, open `seoul_bike_demand.ipynb` and click *Run All*. The first cell (**0. Installation**) installs `plotly` and `pyarrow` if they are missing and downloads the dataset from UCI if `data/SeoulBikeData.csv` is not there.

To recreate the exact environment we used (Python **3.11**, **Java 17 or 21**):

```bash
git clone https://github.com/LuchoAquino/Seoul-bike-sharing-demand-ML-Spark.git
cd Seoul-bike-sharing-demand-ML-Spark

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab seoul_bike_demand.ipynb
```

Then run all the cells (*Run → Run All Cells*). The whole notebook takes a few minutes; the cross-validation cell is the slowest one.

## Dataset

*Seoul Bike Sharing Demand* — UCI Machine Learning Repository (2020), DOI [10.24432/C5F62R](https://doi.org/10.24432/C5F62R).
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 8,760 hourly records from December 2017 to November 2018.
