# House Price Prediction System

A mini machine learning project with an attractive browser UI and a dependency-free Python backend.

## Features

- Ridge regression model implemented with the Python standard library
- Deterministic synthetic training data for a housing market
- Price estimate, confidence range, model metrics, and top value drivers
- Responsive HTML, CSS, and JavaScript interface

## Run

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:8000
```

## Deploy On Render

Use these settings when creating a Render Web Service:

```text
Runtime: Python
Build Command: pip install -r requirements.txt
Start Command: python app.py
```

Render will provide the `PORT` environment variable automatically, and `app.py` already uses it.

## Project Structure

```text
app.py              HTTP server and prediction API
model.py            Training data, regression model, metrics, prediction logic
static/index.html   UI markup
static/styles.css   UI styling
static/app.js       Form handling and API calls
requirements.txt    Deployment dependency file
Procfile            Optional web process command
```

## Inputs

- Built-up area in square feet
- Bedrooms and bathrooms
- Property age
- Distance from city center
- Parking slots
- Furnishing level
