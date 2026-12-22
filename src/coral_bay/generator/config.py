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

# --- Vehicles ---------------------------------------------------------------
VALUE_YEAR = 2024  # vehicle values are as at the start of 2024

# How many vehicles a customer owns (0 = home or commercial property only)
VEHICLES_PER_CUSTOMER = {0: 15, 1: 60, 2: 20, 3: 5}

# make, model, body type, approximate new price in TT$, popularity weight,
# and whether it is a performance car that young drivers favour
VEHICLE_MODELS = [
    ("Toyota", "Corolla", "sedan", 280_000, 14, False),
    ("Toyota", "Yaris", "hatchback", 200_000, 8, False),
    ("Toyota", "Hilux", "pickup", 350_000, 7, False),
    ("Toyota", "RAV4", "SUV", 420_000, 5, False),
    ("Toyota", "Land Cruiser Prado", "SUV", 650_000, 2, False),
    ("Nissan", "Tiida", "hatchback", 190_000, 7, False),
    ("Nissan", "Navara", "pickup", 330_000, 5, False),
    ("Nissan", "X-Trail", "SUV", 380_000, 4, False),
    ("Nissan", "NV200", "van", 260_000, 3, False),
    ("Hyundai", "Elantra", "sedan", 260_000, 5, False),
    ("Hyundai", "Tucson", "SUV", 400_000, 5, False),
    ("Kia", "Rio", "hatchback", 190_000, 5, False),
    ("Kia", "Sportage", "SUV", 390_000, 4, False),
    ("Honda", "Fit", "hatchback", 190_000, 6, False),
    ("Honda", "Civic", "sedan", 290_000, 4, False),
    ("Honda", "CR-V", "SUV", 420_000, 3, False),
    ("Suzuki", "Swift", "hatchback", 170_000, 5, False),
    ("Suzuki", "Vitara", "SUV", 280_000, 3, False),
    ("Mazda", "Mazda3", "sedan", 270_000, 3, False),
    ("Mazda", "CX-5", "SUV", 400_000, 2, False),
    ("Mitsubishi", "L200", "pickup", 320_000, 3, False),
    ("Subaru", "WRX", "sedan", 480_000, 1, True),
    ("Honda", "Civic Type R", "hatchback", 520_000, 1, True),
    ("BMW", "X5", "SUV", 950_000, 1, False),
    ("Mercedes-Benz", "C-Class", "sedan", 700_000, 1, False),
]
YOUNG_DRIVER_AGE = 25
YOUNG_PERFORMANCE_BOOST = (
    12  # young drivers are this many times likelier to pick a performance car
)

DEPRECIATION_PER_YEAR = 0.88  # a car keeps 88% of its value each year
MAX_VEHICLE_AGE = 18

# Chance a vehicle is used commercially, by body type
COMMERCIAL_SHARE = {"pickup": 0.35, "van": 0.50}
COMMERCIAL_SHARE_OTHER = 0.03

# --- Policies -----------------------------------------------------------------
NEW_POLICIES_FIRST_YEAR = 25_000
NEW_POLICIES_LATER_YEARS = 5_000  # new business on top of renewals
LINES_OF_BUSINESS = {"motor": 80, "home": 15, "commercial property": 5}
RENEWAL_RATE = 0.80
CANCELLATION_RATE = 0.03  # cancelled part-way through the term
RATE_CUT_DATE = date(2025, 1, 1)
MOTOR_RATE_CUT = 0.90  # motor rates were cut by 10% from this date

# Motor rating: premium = sum insured x base rate x factors, with a minimum
MOTOR_BASE_RATE = 0.035
MOTOR_MIN_PREMIUM = 1_500
DRIVER_AGE_FACTORS = [
    (25, 1.60),
    (30, 1.25),
    (60, 1.00),
    (200, 1.10),
]  # (under age, factor)
NEW_DRIVER_YEARS = 3
NEW_DRIVER_FACTOR = 1.30
COMMERCIAL_USE_FACTOR = 1.30
MOTOR_REGION_FACTORS = {
    "Port of Spain": 1.10,
    "San Juan-Laventille": 1.10,
    "Chaguanas": 1.05,
    "Tunapuna-Piarco": 1.05,
    "Mayaro-Rio Claro": 0.95,
    "Point Fortin": 0.95,
}  # regions not listed have a factor of 1.0

# --- Properties ---------------------------------------------------------------
PROPERTY_VALUE = {
    "home": (1_500_000, 0.40),
    "commercial property": (5_000_000, 0.60),
}  # median, spread
PROPERTY_RATE = {"home": 0.0030, "commercial property": 0.0040}
CONSTRUCTION = {"concrete": 70, "mixed": 22, "wood": 8}
CONSTRUCTION_FACTORS = {"concrete": 1.00, "mixed": 1.20, "wood": 1.50}
FLOOD_ZONE_BY_REGION = {
    "Couva-Tabaquite-Talparo": "high",
    "Chaguanas": "high",
    "Sangre Grande": "high",
    "Penal-Debe": "high",
    "Mayaro-Rio Claro": "medium",
    "Siparia": "medium",
    "Princes Town": "medium",
    "Tunapuna-Piarco": "medium",
}  # regions not listed are low
FLOOD_ZONE_FACTORS = {"low": 1.00, "medium": 1.10, "high": 1.25}

# --- Planted story: who the 2025 rate cut attracted ---------------------------
SEGMENT_REGIONS = ["Chaguanas", "San Juan-Laventille", "Tunapuna-Piarco"]
SEGMENT_MAX_AGE = 25  # drivers under this age
SEGMENT_MIN_VALUE = 250_000  # vehicles worth more than this (TT$)
YOUNG_INFLUX = {2025: 800, 2026: 200}  # young drivers who joined after the cut
INFLUX_MODELS = [
    "WRX",
    "Civic Type R",
    "C-Class",
    "X5",
    "Land Cruiser Prado",
    "RAV4",
    "CR-V",
]

# --- Claims -------------------------------------------------------------------
TARGET_LOSS_RATIO = {
    "motor": 0.58,
    "home": 0.30,
    "commercial property": 0.35,
}  # before floods
SEGMENT_RISK_MULTIPLIER = 3.0  # true cost of the risky group versus what it is charged
CLAIM_FREQUENCY = {
    "motor": 0.16,
    "home": 0.05,
    "commercial property": 0.08,
}  # per policy year
SEGMENT_FREQUENCY_MULTIPLIER = 2.5
CLAIM_CAUSES = {
    "motor": {"collision": (78, 1.0), "theft": (7, 2.5), "windscreen": (15, 0.15)},
    "home": {"fire": (25, 2.0), "storm": (45, 0.7), "burglary": (30, 0.6)},
    "commercial property": {
        "fire": (35, 1.8),
        "storm": (40, 0.7),
        "burglary": (25, 0.6),
    },
}  # cause: (share of claims, size relative to average)
SEVERITY_SPREAD = 0.8

# Decoy 1: floods every June to November, worst in flood-zone areas
FLOOD_MONTHS = range(6, 12)
FLOOD_FREQUENCY = {
    "low": 0.004,
    "medium": 0.015,
    "high": 0.04,
}  # per policy year in season
FLOOD_SEVERITY = {
    "motor": 0.25,
    "home": 0.06,
    "commercial property": 0.04,
}  # share of sum insured

# Decoy 2: a small fraud ring through two agents
FRAUD_AGENTS = ["AG0017", "AG0044"]
FRAUD_RATE = 0.06  # share of their motor terms with a staged claim
FRAUD_AMOUNTS = [15_000, 20_000, 25_000, 30_000, 40_000, 50_000]

DECLINE_RATE = 0.05
OPEN_WITHIN_DAYS = 60  # claims reported this close to the cut-off are still open

# --- Payments -----------------------------------------------------------------
PAYMENT_PLANS = {"annual": 60, "monthly": 40}
PAYMENT_METHODS = {"cash": 25, "card": 40, "bank transfer": 35}
LATE_PAYMENT_RATE = 0.08
