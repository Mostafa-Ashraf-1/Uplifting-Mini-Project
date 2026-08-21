# Uplifting Mini Project

A small end-to-end ML project for predicting **uplift**.

The idea is not just to predict whether a customer will visit. We want to estimate whether sending an email actually changes the chance of a visit.

## What is Uplift?

Normal ML asks:

> Will this customer visit?

Uplift modeling asks:

> Will this customer visit **because of the treatment**?

For this project, the treatment is sending an email.

## What I used

- Python 3.12
- Scikit-learn
- scikit-uplift
- Pandas
- FastAPI
- Uvicorn
- Joblib
- Pytest
- Docker
- uv

## How the model works

I used a simple **T-Learner**.

It trains two separate models:

- One model for customers who received the treatment.
- One model for customers who did not receive the treatment.

The final uplift is calculated from the difference between the two predicted probabilities.

```text
Treatment model probability
          -
Control model probability
          =
        Uplift
```

The training code uses the Hillstrom dataset from `scikit-uplift`.

## Project Structure

```text
Uplifting-Mini-Project/
│
├── artifacts/
├      ├── schema.json
├      ├── uplift_model.joblib
├
├── notebooks/
├       ├── Uplifting.ipynb
├
├── src/
├    ├── uplifting_api/
│             ├── __init_.py
│             ├── Preprocessing.py
│             ├── Train.py
│             ├── model.py
│             ├── app-api.py
│             └── uplifting_api/
│
├── tests/
|     ├── test_model.py
|
| pyproject.toml
| Dockerfile
| uv.lock
└ README.md
```

## API

The project exposes a small FastAPI API.

### Health check

```http
GET /health
```

Response:

```json
{
  "status": "healthy"
}
```

### Prediction

```http
POST /predict
```

Example request:

```json
{
  "recency": 1,
  "history": 0,
  "mens": true,
  "womens": true,
  "newbie": true,
  "channel": "Phone",
  "zip_code": "Surburban"
}
```

The API returns the predicted uplift.

## Run it locally

Install the dependencies with `uv`:

```bash
uv sync
```

Train the model:

```bash
python src/Train.py
```

Run the API:

```bash
uvicorn uplifting_api.app_api:app --host 127.0.0.2 --port 8000
```

Then open:

```text
http://127.0.0.2:8000/docs
```

## Run with Docker

Build the image:

```bash
docker build -t uplifting-api .
```

Run it:

```bash
docker run -p 8000:8000 uplifting-api
```

Then open:

```text
http://localhost:8000/docs
```

## Why I made this

This project was mainly about putting different parts together instead of only training a model in a notebook.

It has:

- Data preprocessing
- A custom T-Learner
- Scikit-learn pipelines
- Model saving with Joblib
- A FastAPI API
- Tests
- Docker

It is still a small project, but it gave me a chance to work on the whole flow from training the model to serving it through an API.
