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
