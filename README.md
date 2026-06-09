# JOA25 Preoperative and Intraoperative Risk Prediction Model

This Streamlit app predicts severe early poor recovery after cervical spine surgery.

## Outcome
Early JOA improvement rate <25%.

## Final model
SVM_Kernel.

## Files
- `app.py`
- `requirements.txt`
- `final_best_model_SVM_Kernel_JOA25.joblib`
- `model_metadata.json`

## Local deployment
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud deployment
Upload all four files to the root directory of a GitHub repository, then deploy `app.py`.
