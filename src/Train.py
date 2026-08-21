import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklift.datasets import fetch_hillstrom

from model import TLearner, definePipeline
from Preprocessing import Preprocessing

# Path Setup (using / for pathlib path joining)
BASE_PATH = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = BASE_PATH / "artifacts"
SCHEMA_PATH = ARTIFACTS_PATH / "schema.json"
MODEL_PATH = ARTIFACTS_PATH / "uplift_model.joblib"

with open(SCHEMA_PATH, "r") as f:
    schema = json.load(f)

dataset = fetch_hillstrom(target_col="visit")

numeric_features = schema["numeric_features"]
categorical_features = schema["categorical_features"]

# Initialize preprocessor and clean dataset
model_preprocess = Preprocessing(
    dataset, numeric_features, categorical_features
)
cleaned_data = model_preprocess.processData()

# Define pipelines directly with fresh preprocessing instances
treat_pipe = definePipeline(
    model_preprocess.pipelineProcessing(),
    params={"C": 1.0},
    classifier=LogisticRegression,
)

control_pipe = definePipeline(
    model_preprocess.pipelineProcessing(),
    params={"C": 0.5},
    classifier=LogisticRegression,
)

# Train and save T-Learner
t_learner = TLearner(treat_pipe, control_pipe)
t_learner.fit(cleaned_data)

joblib.dump(t_learner, MODEL_PATH)