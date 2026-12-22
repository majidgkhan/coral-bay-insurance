"""Settings for Coral Bay's synthetic data."""

from datetime import date

SEED = 42
START_DATE = date(2024, 1, 1)
END_DATE = date(2026, 12, 31)

N_AGENTS = 60
N_CUSTOMERS = 30_000

# Approximate population weights for Trinidad's regional corporations and municipalities
REGIONS = {
    "Tunapuna-Piarco": 215,
    "Couva-Tabaquite-Talparo": 179,
    "San Juan-Laventille": 158,
    "Diego Martin": 102,
    "Princes Town": 102,
    "Penal-Debe": 89,
    "Siparia": 86,
    "Chaguanas": 83,
    "Sangre Grande": 75,
    "San Fernando": 48,
    "Port of Spain": 37,
    "Mayaro-Rio Claro": 35,
    "Arima": 33,
    "Point Fortin": 20,
}

CHANNELS = {"agent": 0.70, "broker": 0.20, "direct": 0.10}
GENDERS = {"F": 0.50, "M": 0.50}

# Marital status depends on age: (upper age limit, weights)
MARITAL_BY_AGE = [
    (25, {"single": 85, "married": 10, "common-law": 5}),
    (40, {"single": 40, "married": 45, "common-law": 12, "divorced": 3}),
    (60, {"single": 20, "married": 60, "common-law": 8, "divorced": 10, "widowed": 2}),
    (200, {"single": 10, "married": 55, "divorced": 12, "widowed": 23}),
]

# Working-age occupations; "student" and "retired" are assigned by age instead
OCCUPATIONS = {
    "professional": 18,
    "clerical": 14,
    "skilled trade": 14,
    "sales and service": 16,
    "public servant": 14,
    "energy sector": 6,
    "self-employed": 10,
}
STUDENT_UNDER_AGE = 23
RETIRED_FROM_AGE = 62

# Monthly income bands in TT$, and how likely each band is for each occupation
INCOME_BANDS = ["under 5k", "5k-10k", "10k-20k", "20k-35k", "35k plus"]
INCOME_BY_OCCUPATION = {
    "professional": [2, 8, 30, 35, 25],
    "clerical": [15, 45, 30, 8, 2],
    "skilled trade": [10, 40, 35, 12, 3],
    "sales and service": [25, 45, 22, 6, 2],
    "public servant": [5, 30, 45, 15, 5],
    "energy sector": [2, 8, 25, 35, 30],
    "self-employed": [15, 25, 25, 20, 15],
    "student": [80, 15, 5, 0, 0],
    "retired": [30, 35, 25, 8, 2],
}
