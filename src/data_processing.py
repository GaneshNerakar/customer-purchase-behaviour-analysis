"""
Data Processing Module
Functions for loading, cleaning, and preprocessing customer data
"""

import pandas as pd
import numpy as np
from config import RAW_DATA_FILE, PROCESSED_DATA_FILE

def load_data(filepath=RAW_DATA_FILE):
    """
    Load customer data from CSV file
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"✗ Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"✗ Error loading data: {str(e)}")
        return None

def explore_data(df):
    """
    Print basic information about the dataset
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    """
    print("\n" + "="*80)
    print("DATA EXPLORATION")
    print("="*80)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of Records: {df.shape[0]:,}")
    print(f"Number of Features: {df.shape[1]}")
    
    print("\n" + "-"*80)
    print("Column Information:")
    print("-"*80)
    print(df.info())
    
    print("\n" + "-"*80)
    print("First 5 Rows:")
    print("-"*80)
    print(df.head())
    
    print("\n" + "-"*80)
    print("Statistical Summary:")
    print("-"*80)
    print(df.describe())
    
    print("\n" + "-"*80)
    print("Missing Values:")
    print("-"*80)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing Count'] > 0])
    
    if missing_df['Missing Count'].sum() == 0:
        print("No missing values found!")
    
    print("\n" + "-"*80)
    print("Duplicate Rows:")
    print("-"*80)
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")

def clean_data(df):
    """
    Clean and preprocess the data
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe
    """
    df_clean = df.copy()
    
    print("\n" + "="*80)
    print("DATA CLEANING")
    print("="*80)
    
    # Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    removed_duplicates = initial_rows - len(df_clean)
    print(f"✓ Removed {removed_duplicates} duplicate rows")
    
    # Handle missing values
    missing_before = df_clean.isnull().sum().sum()
    df_clean = df_clean.dropna()
    missing_after = df_clean.isnull().sum().sum()
    print(f"✓ Removed {missing_before - missing_after} rows with missing values")
    
    # Remove any invalid values
    # Age should be positive
    df_clean = df_clean[df_clean['age'] > 0]
    
    # Income should be positive
    df_clean = df_clean[df_clean['income'] > 0]
    
    # Purchase amount should be positive
    df_clean = df_clean[df_clean['purchase_amount'] > 0]
    
    # Satisfaction score should be between reasonable range (1-10)
    df_clean = df_clean[df_clean['satisfaction_score'].between(1, 10)]
    
    print(f"✓ Final dataset: {len(df_clean):,} rows")
    
    return df_clean

def feature_engineering(df):
    """
    Create new features from existing data
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new features
    """
    df_enhanced = df.copy()
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING")
    print("="*80)
    
    # Age groups
    df_enhanced['age_group'] = pd.cut(df_enhanced['age'], 
                                      bins=[0, 25, 35, 45, 55, 100],
                                      labels=['18-25', '26-35', '36-45', '46-55', '56+'])
    print("✓ Created 'age_group' feature")
    
    # Income brackets
    df_enhanced['income_bracket'] = pd.cut(df_enhanced['income'],
                                           bins=[0, 30000, 60000, 90000, 150000],
                                           labels=['Low', 'Medium', 'High', 'Very High'])
    print("✓ Created 'income_bracket' feature")
    
    # Purchase size category
    purchase_amount_median = df_enhanced['purchase_amount'].median()
    df_enhanced['purchase_size'] = df_enhanced['purchase_amount'].apply(
        lambda x: 'Small' if x < purchase_amount_median else 'Large'
    )
    print("✓ Created 'purchase_size' feature")
    
    # Customer value score (combining multiple factors)
    df_enhanced['customer_value_score'] = (
        df_enhanced['purchase_amount'] / df_enhanced['purchase_amount'].max() * 0.4 +
        df_enhanced['satisfaction_score'] / 10 * 0.3 +
        df_enhanced['promotion_usage'] * 0.3
    )
    print("✓ Created 'customer_value_score' feature")
    
    return df_enhanced

def save_processed_data(df, filepath=PROCESSED_DATA_FILE):
    """
    Save processed data to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to save
    filepath : str
        Output file path
    """
    try:
        df.to_csv(filepath, index=False)
        print(f"\n✓ Processed data saved to: {filepath}")
    except Exception as e:
        print(f"✗ Error saving data: {str(e)}")

def load_and_process_data():
    """
    Complete data loading and processing pipeline
    
    Returns:
    --------
    pd.DataFrame
        Processed dataframe
    """
    # Load data
    df = load_data()
    if df is None:
        return None
    
    # Explore data
    explore_data(df)
    
    # Clean data
    df_clean = clean_data(df)
    
    # Feature engineering
    df_processed = feature_engineering(df_clean)
    
    # Save processed data
    save_processed_data(df_processed)
    
    return df_processed

if __name__ == "__main__":
    df = load_and_process_data()
    print("\n" + "="*80)
    print("DATA PROCESSING COMPLETE")
    print("="*80)