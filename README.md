# Early Disease Prediction Using Machine Learning on Health Data

**Live App:** https://early-disease-prediction-dzdaepmvfn3erz6mxuordr.streamlit.app/

**Disclaimer:** educational project; NOT for clinical diagnosis without medical supervision.

## Run
    pip install -r requirements.txt
    python generate_dataset.py   # 500 provided rows + 4,500 synthetic -> data/dataset_extended.csv
    python pipeline.py           # cleaning, EDA plots, 3 models, SHAP, saves models/ + outputs/
    streamlit run app.py         # demo app

## Note on data
The provided dataset.csv (500 rows) shows no relationship between features and label
(max |corr| = 0.04). The 4,500 added rows are synthetic and generated from a risk model, so
reported metrics demonstrate the pipeline, not real clinical performance.
