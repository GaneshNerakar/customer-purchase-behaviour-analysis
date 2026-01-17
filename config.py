"""
Configuration file for Customer Purchase Behavior Analysis
"""

import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Output paths
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# Data file
RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, 'customer_data.csv')
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'customer_data_processed.csv')

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Analysis parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Visualization settings
FIGURE_SIZE = (12, 8)
DPI = 300
STYLE = 'seaborn-v0_8-darkgrid'

# Customer segmentation parameters
N_CLUSTERS = 4

# Column names
COLUMNS = {
    'id': 'id',
    'age': 'age',
    'gender': 'gender',
    'income': 'income',
    'education': 'education',
    'region': 'region',
    'loyalty_status': 'loyalty_status',
    'purchase_frequency': 'purchase_frequency',
    'purchase_amount': 'purchase_amount',
    'product_category': 'product_category',
    'promotion_usage': 'promotion_usage',
    'satisfaction_score': 'satisfaction_score'
}