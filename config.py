
"""
config.py
Central configuration for Pakistan Price Atlas.

All project paths, cities, food items, statistical assumptions,
modelling settings and affordability assumptions are maintained here.
"""

from pathlib import Path

# --------------------------------------------------------------- paths ----

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
REF_DIR = ROOT / "data" / "reference"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLEAU_DIR = ROOT / "tableau"

PBS_FILE = RAW_DIR / "weekly_spi_city_item_prices.csv"
WFP_FILE = RAW_DIR / "wfp_pakistan_food_prices.csv"
INCOME_FILE = REF_DIR / "income_benchmarks.csv"


# --------------------------------------------------------------- branding ----

PROJECT_NAME = "Pakistan Price Atlas"
PROJECT_TAGLINE = "Mapping Food Prices. Understanding Affordability."

THEME = {
    "primary": "#173C35",
    "primary_light": "#315C50",
    "background": "#F7F5EF",
    "surface": "#FFFFFF",
    "gold": "#B99A5B",
    "sage": "#82978A",
    "text": "#252D29",
    "muted": "#747C75",
    "border": "#E5E2D9",
    "danger": "#A75B50",
}


# --------------------------------------------------------------- cities ----

CITIES = [
    "Karachi",
    "Lahore",
    "Islamabad",
    "Peshawar",
    "Quetta",
]

CITY_REGION = {
    "Karachi": "Sindh",
    "Lahore": "Punjab",
    "Islamabad": "Federal capital (ICT)",
    "Peshawar": "Khyber Pakhtunkhwa",
    "Quetta": "Balochistan",
}

CITY_COLORS = {
    "Karachi": "#315C50",
    "Lahore": "#B28D50",
    "Islamabad": "#718B78",
    "Peshawar": "#9A765D",
    "Quetta": "#8C879C",
}


# ----------------------------------------------------------- commodities ----

ITEM_META = {
    1: ("Wheat Flour", "Cereals & Bread"),
    2: ("Rice Basmati (Broken)", "Cereals & Bread"),
    3: ("Rice IRRI-6/9", "Cereals & Bread"),
    4: ("Bread (Small)", "Cereals & Bread"),
    5: ("Beef with Bone", "Meat & Poultry"),
    6: ("Mutton", "Meat & Poultry"),
    7: ("Chicken (Live Broiler)", "Meat & Poultry"),
    8: ("Fresh Milk", "Dairy & Eggs"),
    9: ("Curd (Dahi)", "Dairy & Eggs"),
    10: ("Powdered Milk (NIDO)", "Dairy & Eggs"),
    11: ("Eggs (Farm)", "Dairy & Eggs"),
    12: ("Mustard Oil", "Oils & Ghee"),
    13: ("Cooking Oil (5L Tin)", "Oils & Ghee"),
    14: ("Vegetable Ghee (2.5kg Tin)", "Oils & Ghee"),
    15: ("Vegetable Ghee (1kg Pouch)", "Oils & Ghee"),
    16: ("Bananas", "Fruit"),
    17: ("Pulse Masoor", "Pulses"),
    18: ("Pulse Moong", "Pulses"),
    19: ("Pulse Mash", "Pulses"),
    20: ("Pulse Gram (Chana)", "Pulses"),
    21: ("Potatoes", "Vegetables"),
    22: ("Onions", "Vegetables"),
    23: ("Tomatoes", "Vegetables"),
    24: ("Sugar", "Sugar, Spices & Tea"),
    25: ("Gur (Jaggery)", "Sugar, Spices & Tea"),
    26: ("Salt Powdered", "Sugar, Spices & Tea"),
    27: ("Chilli Powder", "Sugar, Spices & Tea"),
    28: ("Garlic", "Vegetables"),
    29: ("Tea (Lipton)", "Sugar, Spices & Tea"),
    30: ("Cooked Beef (Hotel)", "Prepared Food"),
    31: ("Cooked Daal (Hotel)", "Prepared Food"),
    32: ("Tea Prepared (Cup)", "Prepared Food"),
}

FOOD_ITEM_NUMBERS = list(range(1, 30))


# --------------------------------------------------------- data cleaning ----

MAX_INTERP_GAP_WEEKS = 2
LARGE_JUMP_THRESHOLD = 0.40
LEVEL_IQR_K = 1.5


# --------------------------------------------------------------- stats ----

ALPHA = 0.05


# ------------------------------------------------------------ modelling ----

RANDOM_STATE = 42
TEST_FRACTION = 0.20
CV_SPLITS = 5
MIN_HISTORY = 3


# --------------------------------------------------------- affordability ----

# Monthly essential basket for a reference household of six people.
# These quantities are project assumptions, not survey results.

DEFAULT_BASKET = {
    1: 60.0,
    2: 6.0,
    8: 30.0,
    24: 6.0,
    13: 4.0,
    11: 2.0,
    7: 4.0,
    17: 2.0,
    20: 2.0,
    21: 6.0,
    22: 6.0,
    23: 4.0,
}
