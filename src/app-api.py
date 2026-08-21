from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Annotated, Literal
import pandas as pd
import joblib


BASE_PATH = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = BASE_PATH / 'artifacts'
MODEL_PATH = ARTIFACTS_PATH / "uplift_model.joblib"

app = FastAPI(title="Uplifting API")
model = joblib.load(MODEL_PATH)

class PredictRequest(BaseModel):

    recency : Annotated[int, Field(..., ge=1, le=12)]
    history: Annotated[float, Field(..., ge=0)]
    mens : Annotated[bool, Field(...)]
    womens : Annotated[bool, Field(...)]
    newbie : Annotated[bool, Field(...)]
    channel : Annotated[
        Literal['Phone', 'Web', 'Multichannel'],
        Field(...)]
    zip_code : Annotated[
        Literal['Surburban', 'Rural', 'Urban'],
        Field(...)
    ]

@app.post('/predict')
async def predict(req: PredictRequest) ->dict:

    request_df = pd.DataFrame([req.model_dump()])
    uplift = model.predict(request_df)
    return {"Uplift" : uplift, 'status' : 'ok'}

@app.get('/health')
async def health():
    return {"status" : "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.2", port=8000)