from sklearn.utils import Bunch
from pandas import DataFrame,Series
from typing import Optional, Self, Union
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator


class Preprocessing:

    def __init__(self, 
                 dataset:Bunch, 
                 numeric_features:list[str], 
                 categorical_features:list[str])->None:

        self.dataset = dataset
        self.data = dataset.data
        self.visit = dataset.target
        self.segment = dataset.treatment
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

        self.features = numeric_features + categorical_features

    def processData(self,  
                    #    history_segment:Optional[Series] = None
                       )->tuple[DataFrame, Series, Series]:

        data = self.data.copy()

        if 'history_segment' in data.columns:
            data = data.drop(columns='history_segment')

        data['segment'] = self.segment
        data['visit'] = self.visit
        data['segment'] = data['segment'].replace(['Mens E-Mail', 'Womens E-Mail'], 'E-Mail')

        data['T'] = (data.segment != "No E-Mail").astype(int)

        X = data[self.features]
        T = data['T']
        Y = data.visit

        return (X,T,Y)


    def pipelineProcessing(self, 
                           scaler: Optional[Union[BaseEstimator, str]] = None,
                           encoder: Optional[Union[BaseEstimator, str]]= None
                           ) -> ColumnTransformer:

        if scaler is None:  scaler = StandardScaler()
        if encoder is None: encoder = OneHotEncoder()

        # Numeric preprocessing
        numeric_transformer = Pipeline([
            ("scaler", scaler)
        ])

        # Categorical preprocessing
        categorical_transformer = Pipeline([
            ("encoder", encoder)
        ])

        # Combine preprocessing for different column types
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features)
            ]
        )

        return preprocessor
