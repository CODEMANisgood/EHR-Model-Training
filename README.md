# EHR Model Training

A general-purpose script for training and comparing classifiers on electronic health record (EHR) data. Point it at any CSV with a target column and it works out which columns are categories and which are numbers.

This repository contains code only. **No patient data is included.** Without a dataset, the scripts generate synthetic sample data so they can be run as a demo.

## What it does

- Detects categorical and numerical columns automatically
- One-hot encodes categories and scales numbers
- Splits the data into train, validation and test sets
- Trains five models: logistic regression, random forest, gradient boosting, AdaBoost and a support vector machine
- Reports accuracy, precision, recall, F1 and ROC AUC, with cross-validation and feature importance
- Saves the best model to a file

## Files

| File | Purpose |
|---|---|
| `ehr_model_training.py` | The full pipeline: prepare data, train all five models, evaluate, save |
| `ehr_one_hot_encoder.py` | A smaller example that shows the one-hot encoding step with a random forest |

## Run it

```bash
pip install pandas numpy scikit-learn
python ehr_model_training.py
```

With no dataset present, it runs on synthetic sample data. To use your own data, edit the last line of `ehr_model_training.py`:

```python
main(dataset_path='your_dataset.csv', target_column='readmission')
```

## Related repositories

- [OUD-model-trainer](https://github.com/CODEMANisgood/OUD-model-trainer): a larger pipeline that trains ten models, including sequence and graph models, to predict opioid use disorder
