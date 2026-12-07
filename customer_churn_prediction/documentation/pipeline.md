# Pipeline

```mermaid
flowchart LR
    A[data/raw/telco_customer_churn.csv] --> B[01_eda/eda<br/>correlations, encoding, split, scaling]
    B --> C[02_models/logistic_regression]
    B --> D[02_models/random_forest]
    B --> E[02_models/neural_network]
    C --> F[03_evaluation/logistic_regression_evaluation]
    C --> G[03_evaluation/all_models_evaluation]
    D --> G
    E --> G
```
