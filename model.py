from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import mean


FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_km",
    "parking",
    "furnishing",
]


@dataclass(frozen=True)
class Prediction:
    price_lakhs: float
    low_lakhs: float
    high_lakhs: float
    confidence: float
    top_factors: list[dict[str, float | str]]


class HousePriceModel:
    """Small ridge-regression model trained on a deterministic synthetic market."""

    def __init__(self) -> None:
        self.rows = _build_training_rows()
        self.means = {name: mean(row[name] for row in self.rows) for name in FEATURES}
        self.stds = {
            name: _std([row[name] for row in self.rows]) or 1.0 for name in FEATURES
        }
        self.coefficients = self._fit()
        self.metrics = self._score()
        self.residual_std = self.metrics["rmse_lakhs"]

    def predict(self, values: dict[str, float]) -> Prediction:
        clean = self._clean(values)
        x = [1.0] + [self._scale(name, clean[name]) for name in FEATURES]
        price = _dot(self.coefficients, x)
        price = max(8.0, price)

        spread = max(5.0, self.residual_std * 1.25)
        confidence = max(72.0, min(96.0, 100.0 - (spread / max(price, 1.0)) * 100.0))

        impacts = []
        for name, coef in zip(FEATURES, self.coefficients[1:]):
            scaled_delta = self._scale(name, clean[name])
            impacts.append(
                {
                    "name": _label(name),
                    "impact": round(coef * scaled_delta, 2),
                    "direction": "up" if coef * scaled_delta >= 0 else "down",
                }
            )
        impacts.sort(key=lambda item: abs(float(item["impact"])), reverse=True)

        return Prediction(
            price_lakhs=round(price, 2),
            low_lakhs=round(max(5.0, price - spread), 2),
            high_lakhs=round(price + spread, 2),
            confidence=round(confidence, 1),
            top_factors=impacts[:4],
        )

    def _clean(self, values: dict[str, float]) -> dict[str, float]:
        bounds = {
            "area_sqft": (350.0, 6000.0),
            "bedrooms": (1.0, 6.0),
            "bathrooms": (1.0, 6.0),
            "age_years": (0.0, 60.0),
            "distance_km": (0.2, 35.0),
            "parking": (0.0, 4.0),
            "furnishing": (0.0, 2.0),
        }
        cleaned = {}
        for name, (low, high) in bounds.items():
            raw = float(values.get(name, self.means[name]))
            cleaned[name] = min(high, max(low, raw))
        return cleaned

    def _scale(self, name: str, value: float) -> float:
        return (value - self.means[name]) / self.stds[name]

    def _fit(self) -> list[float]:
        x_rows = [
            [1.0] + [self._scale(name, row[name]) for name in FEATURES] for row in self.rows
        ]
        y_values = [row["price_lakhs"] for row in self.rows]
        ridge = 0.55
        xtx = [[0.0 for _ in range(len(FEATURES) + 1)] for _ in range(len(FEATURES) + 1)]
        xty = [0.0 for _ in range(len(FEATURES) + 1)]

        for x, y in zip(x_rows, y_values):
            for i, xi in enumerate(x):
                xty[i] += xi * y
                for j, xj in enumerate(x):
                    xtx[i][j] += xi * xj

        for i in range(1, len(xtx)):
            xtx[i][i] += ridge

        return _solve_linear_system(xtx, xty)

    def _score(self) -> dict[str, float]:
        actual = [row["price_lakhs"] for row in self.rows]
        predicted = []
        for row in self.rows:
            x = [1.0] + [self._scale(name, row[name]) for name in FEATURES]
            predicted.append(_dot(self.coefficients, x))

        avg = mean(actual)
        sse = sum((a - p) ** 2 for a, p in zip(actual, predicted))
        sst = sum((a - avg) ** 2 for a in actual)
        mae = mean(abs(a - p) for a, p in zip(actual, predicted))
        rmse = math.sqrt(mean((a - p) ** 2 for a, p in zip(actual, predicted)))
        r2 = 1.0 - sse / sst
        return {
            "samples": float(len(self.rows)),
            "r2": round(r2, 3),
            "mae_lakhs": round(mae, 2),
            "rmse_lakhs": round(rmse, 2),
        }


def _build_training_rows() -> list[dict[str, float]]:
    rng = random.Random(42)
    rows: list[dict[str, float]] = []
    for _ in range(260):
        bedrooms = rng.choice([1, 2, 2, 3, 3, 3, 4, 4, 5])
        bathrooms = max(1, min(6, bedrooms + rng.choice([-1, 0, 0, 1])))
        area = rng.uniform(430, 650) + bedrooms * rng.uniform(260, 470)
        age = max(0.0, rng.gauss(12, 9))
        distance = max(0.4, rng.gauss(9.5, 5.5))
        parking = max(0, min(4, int(round(rng.gauss(1.2 + bedrooms / 5, 0.8)))))
        furnishing = rng.choice([0, 1, 1, 1, 2, 2])
        location_premium = max(0, 18 - distance) * rng.uniform(1.15, 1.95)
        size_value = area * rng.uniform(0.047, 0.064)
        price = (
            10.0
            + size_value
            + bedrooms * 4.2
            + bathrooms * 3.8
            + parking * 4.6
            + furnishing * 6.5
            + location_premium
            - age * rng.uniform(0.35, 0.58)
            + rng.gauss(0, 5.8)
        )
        rows.append(
            {
                "area_sqft": round(area, 0),
                "bedrooms": float(bedrooms),
                "bathrooms": float(bathrooms),
                "age_years": round(age, 1),
                "distance_km": round(distance, 1),
                "parking": float(parking),
                "furnishing": float(furnishing),
                "price_lakhs": round(max(12.0, price), 2),
            }
        )
    return rows


def _std(values: list[float]) -> float:
    avg = mean(values)
    return math.sqrt(mean((value - avg) ** 2 for value in values))


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        if abs(pivot_value) < 1e-12:
            raise ValueError("Training matrix is singular.")

        for j in range(col, n + 1):
            aug[col][j] /= pivot_value

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _label(name: str) -> str:
    return {
        "area_sqft": "Built-up area",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "age_years": "Property age",
        "distance_km": "Distance to center",
        "parking": "Parking",
        "furnishing": "Furnishing",
    }[name]
