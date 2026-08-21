from sklearn.pipeline import Pipeline
from pandas import DataFrame, Series
from typing import Optional, Self, Union
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def definePipeline( preprocessor: ColumnTransformer,
                    params:dict = None,
                    classifier: Optional[Union[BaseEstimator, str]] = None
                  )->Pipeline:

        if classifier is None:
            classifier = LogisticRegression

        params = params | {}        
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier(
                **params
            ))
        ])

        return pipeline

class TLearner:

    def __init__(self, treatment_model : Pipeline, control_model : Pipeline):

        self.treatment_model = treatment_model
        self.control_model = control_model

    
    def fit(self, cleaned_data:tuple)->Self:

        X, T, Y = cleaned_data

        X_train,X_test, T_train, T_test, Y_train, Y_test = train_test_split(
             X,
             T,
             Y,
            test_size=0.2,
            random_state=42,
            stratify=T
        )

        mask = T_train.values == True
        X_train_treat = X_train[mask]
        y_train_treat = Y_train[mask]

        X_train_control = X_train[~mask]
        y_train_control = Y_train[~mask]

        self.treatment_model.fit(X_train_treat, y_train_treat)
        self.control_model.fit(X_train_control, y_train_control)

        self.X_test = X_test
        self.T_test = T_test
        self.Y_test = Y_test
        
        return self

    def predict(self, X:dict[str, int | float | str] | DataFrame)->float:

        if isinstance(X, dict):
            X = DataFrame([X])
        treatment_probs = self.treatment_model.predict_proba(X)[:, -1]
        control_probs = self.control_model.predict_proba(X)[:, -1]

        return float((treatment_probs - control_probs)[0])
