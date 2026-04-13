import os
import pandas as pd

# Path Configuration
data_path=os.path.join("data","paddydataset.csv")
model_dir=os.path.join("models")
os.makedirs(model_dir,exist_ok=True)
pickle_path=os.path.join(model_dir,"paddydataset.pkl")

# Data Ingestion
def data_ingestion():
    df=pd.read_csv(data_path)
    return df