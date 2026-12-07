# Customer Churn Prediction

Team: Angelos Stavrakoglou ([@Aarion90](https://github.com/Aarion90)) and Dimitrios Arvanitis ([@ArvanitisD](https://github.com/ArvanitisD))

Big Blue Data Academy, AI Engineering bootcamp, GitHub Project 1

## About the project

We try to predict which customers of a telecom company are going to leave (churn), using historical customer data. It is a binary classification problem: 1 means the customer left and 0 means the customer stayed.

The data is the [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) dataset from IBM (also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)). It has 7,043 customers and 21 columns, and the target is the `Churn` column (Yes/No). About 26.5% of the customers left.

## What we focused on

The dataset has contract details, billing, demographics and the services each customer pays for. We decided to work only with the services, because our question was which services are connected with customers leaving. That is why we did not use columns like `Contract`, `tenure` or `PaymentMethod`, even though some of them predict churn well. Adding them is a possible next step.

## Why these services

Before choosing features we compared all the internet related services in `eda.ipynb` (correlation with churn, churn rate per answer, correlation with the monthly bill):

- `OnlineSecurity` and `TechSupport` make the biggest difference. Customers without them leave at about 42%, customers with them at about 15%.
- `OnlineBackup` and `DeviceProtection` show the same pattern but weaker (about 40% against 22%).
- `StreamingTV` and `StreamingMovies` barely change anything (about 34% against 30%). They are also strongly correlated with `MonthlyCharges` (0.63), so most of what they say is already in the monthly bill.
- `InternetService` matters a lot. Fiber optic customers leave at 42%, DSL customers at 19% and customers with no internet at 7%.
- Customers who left pay more per month (74.4 on average against 61.3 for the ones who stayed).

We also tested a few feature sets with Logistic Regression and 5-fold cross validation on the training set only. Adding `OnlineSecurity` and `TechSupport` to `InternetService` and `MonthlyCharges` raises the ROC AUC from 0.752 to 0.780. Adding the other four services on top of that only brings it to 0.789, so we kept the smaller set.

Final features: `InternetService`, `OnlineSecurity`, `TechSupport`, `MonthlyCharges`.

## Preprocessing

- Yes/No columns are turned into 1/0, and "No internet service" counts as 0.
- `InternetService` is one-hot encoded (DSL, Fiber optic, No).
- 80/20 train/test split, stratified on `Churn`, with `random_state=42`.
- `MonthlyCharges` is scaled with `StandardScaler`, fitted on the training set only.

## Models

- Logistic Regression with `max_iter=1_000_000`.
- Random Forest with 200 trees, `max_depth=6` and `class_weight='balanced'`.
- A small neural network in PyTorch: 6 inputs, one hidden layer of 270 units with ReLU and dropout 0.1, and one output with sigmoid. It is trained with `BCELoss` and Adam (lr 0.001), batch size 32, for 100 epochs. We keep 10% of the training set for validation and record train and validation loss, accuracy and validation AUC after every epoch.

## Results

Test set of 1,409 customers, 374 of them churned. Precision, recall and F1 are for class 1 (churn).

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Training time | Size |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.765 | 0.576 | 0.436 | 0.496 | 0.770 | 0.005 s | 7 parameters |
| Random Forest | 0.699 | 0.459 | 0.746 | 0.568 | 0.767 | 0.5 s | 21,300 tree nodes |
| Neural network | 0.759 | 0.554 | 0.479 | 0.514 | 0.776 | 11 s | 2,161 parameters |

Training times come from our run and will be a little different on another machine.

## The model we chose

We chose Logistic Regression. The three models are very close in ROC AUC (0.767 to 0.776), so the extra complexity of the other two does not give us much. Logistic Regression trains in milliseconds instead of seconds, has 7 parameters instead of thousands, and its coefficients are easy to explain: customers with no internet, or with `OnlineSecurity` or `TechSupport`, are less likely to leave, while fiber optic customers are more likely to leave.

The neural network does not improve with more training either. Its validation loss stays around 0.48 from the first epochs, so with these four features there is not much more to learn.

One thing to keep in mind is recall. With the default threshold of 0.5, Logistic Regression catches 44% of the customers who leave. The Random Forest with balanced class weights catches 75%, but with more false alarms. If finding as many leaving customers as possible matters more than precision, the threshold of Logistic Regression can be lowered.

## Repository structure

```
customer_churn_prediction/
├── data/
│   ├── raw/telco_customer_churn.csv
│   └── processed/
├── notebooks/
│   ├── 01_eda/eda.ipynb
│   ├── 02_models/
│   │   ├── logistic_regression.ipynb
│   │   ├── random_forest.ipynb
│   │   └── neural_network.ipynb
│   └── 03_evaluation/
│       ├── logistic_regression_evaluation.ipynb
│       └── all_models_evaluation.ipynb
├── models/
├── documentation/pipeline.md
├── requirements.txt
└── README.md
```

- `01_eda/eda.ipynb`: data exploration, feature selection and preprocessing. It creates `X_train`, `X_test`, `y_train` and `y_test`.
- `02_models/`: one notebook per model.
- `03_evaluation/logistic_regression_evaluation.ipynb`: confusion matrix, classification report, ROC curve and coefficients of the chosen model.
- `03_evaluation/all_models_evaluation.ipynb`: the same for all three models, plus the comparison table above.
- `documentation/pipeline.md`: a diagram of how the notebooks connect.

## How to run

```bash
git clone https://github.com/Aarion90/customer_churn_prediction.git
cd customer_churn_prediction
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is already in `data/raw/`. Each notebook loads the step before it with `%run` and relative paths, so any of them can be opened and run on its own. For the full picture, open `notebooks/03_evaluation/all_models_evaluation.ipynb` and run all cells.
