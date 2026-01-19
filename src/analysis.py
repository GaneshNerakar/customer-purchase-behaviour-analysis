"""
Analysis Module
Functions for customer segmentation, pattern analysis, and insights generation
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def purchasing_pattern_analysis(df):
    """
    Analyze purchasing patterns across different dimensions
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
        
    Returns:
    --------
    dict
        Dictionary containing analysis results
    """
    print("\n" + "="*80)
    print("PURCHASING PATTERN ANALYSIS")
    print("="*80)
    
    results = {}
    
    # Overall statistics
    results['total_customers'] = len(df)
    results['total_revenue'] = df['purchase_amount'].sum()
    results['avg_purchase'] = df['purchase_amount'].mean()
    results['median_purchase'] = df['purchase_amount'].median()
    
    print(f"\nTotal Customers: {results['total_customers']:,}")
    print(f"Total Revenue: ${results['total_revenue']:,.2f}")
    print(f"Average Purchase: ${results['avg_purchase']:,.2f}")
    print(f"Median Purchase: ${results['median_purchase']:,.2f}")
    
    # Purchase frequency analysis
    print("\n" + "-"*80)
    print("Purchase Frequency Distribution:")
    print("-"*80)
    freq_dist = df['purchase_frequency'].value_counts()
    results['frequency_distribution'] = freq_dist.to_dict()
    print(freq_dist)
    
    # Purchase amount by frequency
    print("\n" + "-"*80)
    print("Average Purchase Amount by Frequency:")
    print("-"*80)
    freq_amount = df.groupby('purchase_frequency')['purchase_amount'].agg(['mean', 'median', 'count'])
    results['amount_by_frequency'] = freq_amount.to_dict()
    print(freq_amount)
    
    # Gender-based analysis
    print("\n" + "-"*80)
    print("Purchase Patterns by Gender:")
    print("-"*80)
    gender_stats = df.groupby('gender').agg({
        'purchase_amount': ['mean', 'median', 'sum'],
        'satisfaction_score': 'mean',
        'id': 'count'
    }).round(2)
    results['gender_analysis'] = gender_stats.to_dict()
    print(gender_stats)
    
    # Age group analysis
    print("\n" + "-"*80)
    print("Purchase Patterns by Age Group:")
    print("-"*80)
    age_stats = df.groupby('age_group').agg({
        'purchase_amount': ['mean', 'median'],
        'satisfaction_score': 'mean',
        'id': 'count'
    }).round(2)
    results['age_analysis'] = age_stats.to_dict()
    print(age_stats)
    
    # Income bracket analysis
    print("\n" + "-"*80)
    print("Purchase Patterns by Income Bracket:")
    print("-"*80)
    income_stats = df.groupby('income_bracket').agg({
        'purchase_amount': ['mean', 'median'],
        'satisfaction_score': 'mean',
        'id': 'count'
    }).round(2)
    results['income_analysis'] = income_stats.to_dict()
    print(income_stats)
    
    # Regional analysis
    print("\n" + "-"*80)
    print("Purchase Patterns by Region:")
    print("-"*80)
    region_stats = df.groupby('region').agg({
        'purchase_amount': ['mean', 'sum'],
        'satisfaction_score': 'mean',
        'id': 'count'
    }).round(2)
    results['region_analysis'] = region_stats.to_dict()
    print(region_stats)
    
    return results

def product_preference_analysis(df):
    """
    Analyze product category preferences
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
        
    Returns:
    --------
    dict
        Dictionary containing product preference insights
    """
    print("\n" + "="*80)
    print("PRODUCT PREFERENCE ANALYSIS")
    print("="*80)
    
    results = {}
    
    # Overall product category distribution
    print("\n" + "-"*80)
    print("Product Category Distribution:")
    print("-"*80)
    category_dist = df['product_category'].value_counts()
    results['category_distribution'] = category_dist.to_dict()
    print(category_dist)
    
    # Product preferences by gender
    print("\n" + "-"*80)
    print("Product Preferences by Gender:")
    print("-"*80)
    gender_product = pd.crosstab(df['gender'], df['product_category'], normalize='index') * 100
    results['gender_product_preferences'] = gender_product.to_dict()
    print(gender_product.round(2))
    
    # Product preferences by age group
    print("\n" + "-"*80)
    print("Product Preferences by Age Group:")
    print("-"*80)
    age_product = pd.crosstab(df['age_group'], df['product_category'], normalize='index') * 100
    results['age_product_preferences'] = age_product.to_dict()
    print(age_product.round(2))
    
    # Product preferences by income bracket
    print("\n" + "-"*80)
    print("Product Preferences by Income Bracket:")
    print("-"*80)
    income_product = pd.crosstab(df['income_bracket'], df['product_category'], normalize='index') * 100
    results['income_product_preferences'] = income_product.to_dict()
    print(income_product.round(2))
    
    # Average purchase amount by category
    print("\n" + "-"*80)
    print("Average Purchase Amount by Product Category:")
    print("-"*80)
    category_amount = df.groupby('product_category')['purchase_amount'].agg(['mean', 'median', 'count'])
    results['category_purchase_amount'] = category_amount.to_dict()
    print(category_amount.round(2))
    
    return results

def customer_segmentation(df, n_clusters=4):
    """
    Perform customer segmentation using K-Means clustering
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    n_clusters : int
        Number of clusters
        
    Returns:
    --------
    pd.DataFrame, dict
        Dataframe with cluster labels and segmentation insights
    """
    print("\n" + "="*80)
    print("CUSTOMER SEGMENTATION ANALYSIS")
    print("="*80)
    
    # Select features for clustering
    features_for_clustering = ['age', 'income', 'purchase_amount', 
                               'satisfaction_score', 'promotion_usage']
    
    X = df[features_for_clustering].copy()
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-Means clustering
    print(f"\nPerforming K-Means clustering with {n_clusters} clusters...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    
    print("✓ Clustering complete")
    
    # Analyze clusters
    print("\n" + "-"*80)
    print("Cluster Statistics:")
    print("-"*80)
    
    cluster_stats = df.groupby('cluster').agg({
        'age': 'mean',
        'income': 'mean',
        'purchase_amount': 'mean',
        'satisfaction_score': 'mean',
        'promotion_usage': 'mean',
        'id': 'count'
    }).round(2)
    
    cluster_stats.columns = ['Avg Age', 'Avg Income', 'Avg Purchase', 
                             'Avg Satisfaction', 'Avg Promo Usage', 'Count']
    
    print(cluster_stats)
    
    # Name clusters based on characteristics
    cluster_names = {}
    for cluster_id in range(n_clusters):
        cluster_data = cluster_stats.loc[cluster_id]
        
        if cluster_data['Avg Purchase'] > df['purchase_amount'].median():
            if cluster_data['Avg Satisfaction'] > 7:
                name = "Premium Happy Customers"
            else:
                name = "High Spenders"
        else:
            if cluster_data['Avg Satisfaction'] > 7:
                name = "Satisfied Budget Shoppers"
            else:
                name = "At-Risk Customers"
        
        cluster_names[cluster_id] = name
    
    df['cluster_name'] = df['cluster'].map(cluster_names)
    
    print("\n" + "-"*80)
    print("Cluster Profiles:")
    print("-"*80)
    for cluster_id, name in cluster_names.items():
        print(f"Cluster {cluster_id}: {name}")
    
    # Cluster distribution
    print("\n" + "-"*80)
    print("Cluster Distribution:")
    print("-"*80)
    cluster_dist = df['cluster_name'].value_counts()
    print(cluster_dist)
    
    results = {
        'cluster_stats': cluster_stats.to_dict(),
        'cluster_names': cluster_names,
        'cluster_distribution': cluster_dist.to_dict()
    }
    
    return df, results

def promotion_effectiveness_analysis(df):
    """
    Analyze promotion effectiveness
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
        
    Returns:
    --------
    dict
        Promotion effectiveness insights
    """
    print("\n" + "="*80)
    print("PROMOTION EFFECTIVENESS ANALYSIS")
    print("="*80)
    
    results = {}
    
    # Promotion usage statistics
    print("\n" + "-"*80)
    print("Promotion Usage Overview:")
    print("-"*80)
    promo_stats = df.groupby('promotion_usage').agg({
        'purchase_amount': ['mean', 'median', 'sum'],
        'satisfaction_score': 'mean',
        'id': 'count'
    }).round(2)
    results['promo_stats'] = promo_stats.to_dict()
    print(promo_stats)
    
    # Promotion impact by loyalty status
    print("\n" + "-"*80)
    print("Promotion Impact by Loyalty Status:")
    print("-"*80)
    loyalty_promo = df.groupby(['loyalty_status', 'promotion_usage']).agg({
        'purchase_amount': 'mean',
        'id': 'count'
    }).round(2)
    results['loyalty_promo_impact'] = loyalty_promo.to_dict()
    print(loyalty_promo)
    
    # Promotion effectiveness by product category
    print("\n" + "-"*80)
    print("Promotion Effectiveness by Product Category:")
    print("-"*80)
    category_promo = df.groupby(['product_category', 'promotion_usage']).agg({
        'purchase_amount': 'mean',
        'satisfaction_score': 'mean'
    }).round(2)
    results['category_promo_effectiveness'] = category_promo.to_dict()
    print(category_promo)
    
    return results

def satisfaction_analysis(df):
    """
    Analyze customer satisfaction drivers
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
        
    Returns:
    --------
    dict
        Satisfaction analysis results
    """
    print("\n" + "="*80)
    print("CUSTOMER SATISFACTION ANALYSIS")
    print("="*80)
    
    results = {}
    
    # Overall satisfaction statistics
    print("\n" + "-"*80)
    print("Satisfaction Score Distribution:")
    print("-"*80)
    sat_stats = df['satisfaction_score'].describe()
    results['satisfaction_stats'] = sat_stats.to_dict()
    print(sat_stats)
    
    # Satisfaction by loyalty status
    print("\n" + "-"*80)
    print("Satisfaction by Loyalty Status:")
    print("-"*80)
    loyalty_sat = df.groupby('loyalty_status')['satisfaction_score'].agg(['mean', 'median', 'count'])
    results['loyalty_satisfaction'] = loyalty_sat.to_dict()
    print(loyalty_sat.round(2))
    
    # Satisfaction by product category
    print("\n" + "-"*80)
    print("Satisfaction by Product Category:")
    print("-"*80)
    category_sat = df.groupby('product_category')['satisfaction_score'].agg(['mean', 'count'])
    results['category_satisfaction'] = category_sat.to_dict()
    print(category_sat.round(2))
    
    # Correlation with purchase amount
    print("\n" + "-"*80)
    print("Satisfaction vs Purchase Amount Correlation:")
    print("-"*80)
    correlation = df['satisfaction_score'].corr(df['purchase_amount'])
    results['purchase_satisfaction_correlation'] = correlation
    print(f"Correlation coefficient: {correlation:.4f}")
    
    return results

def generate_insights(df, analysis_results):
    """
    Generate business insights from analysis
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data with cluster labels
    analysis_results : dict
        Results from various analyses
    """
    print("\n" + "="*80)
    print("KEY BUSINESS INSIGHTS")
    print("="*80)
    
    print("\n1. CUSTOMER BASE OVERVIEW:")
    print(f"   • Total active customers: {len(df):,}")
    print(f"   • Total revenue generated: ${df['purchase_amount'].sum():,.2f}")
    print(f"   • Average customer value: ${df['purchase_amount'].mean():,.2f}")
    
    print("\n2. PURCHASE PATTERNS:")
    top_freq = df['purchase_frequency'].value_counts().index[0]
    print(f"   • Most common purchase frequency: {top_freq}")
    print(f"   • High-frequency customers spend ${df[df['purchase_frequency']=='Weekly']['purchase_amount'].mean():,.2f} on average")
    
    print("\n3. CUSTOMER SEGMENTATION:")
    for cluster_name, count in df['cluster_name'].value_counts().items():
        pct = (count / len(df)) * 100
        print(f"   • {cluster_name}: {count:,} customers ({pct:.1f}%)")
    
    print("\n4. PRODUCT PREFERENCES:")
    top_category = df['product_category'].value_counts().index[0]
    print(f"   • Most popular category: {top_category}")
    category_revenue = df.groupby('product_category')['purchase_amount'].sum().sort_values(ascending=False)
    print(f"   • Highest revenue category: {category_revenue.index[0]} (${category_revenue.iloc[0]:,.2f})")
    
    print("\n5. PROMOTION EFFECTIVENESS:")
    promo_users = df[df['promotion_usage'] == 1]['purchase_amount'].mean()
    non_promo = df[df['promotion_usage'] == 0]['purchase_amount'].mean()
    print(f"   • Promo users avg spend: ${promo_users:,.2f}")
    print(f"   • Non-promo users avg spend: ${non_promo:,.2f}")
    print(f"   • Promotion impact: {((promo_users - non_promo) / non_promo * 100):.1f}% increase")
    
    print("\n6. SATISFACTION INSIGHTS:")
    avg_sat = df['satisfaction_score'].mean()
    print(f"   • Average satisfaction score: {avg_sat:.2f}/10")
    high_sat = len(df[df['satisfaction_score'] >= 8]) / len(df) * 100
    print(f"   • Highly satisfied customers (8+): {high_sat:.1f}%")
    
    print("\n7. RECOMMENDATIONS:")
    print("   • Focus retention efforts on at-risk customer segments")
    print("   • Increase promotion targeting for high-value customer groups")
    print("   • Develop category-specific strategies based on demographic preferences")
    print("   • Implement loyalty programs to convert medium-frequency to high-frequency shoppers")

def run_complete_analysis(df):
    """
    Run complete analysis pipeline
    
    Parameters:
    -----------
    df : pd.DataFrame
        Processed customer data
        
    Returns:
    --------
    pd.DataFrame, dict
        Enhanced dataframe and analysis results
    """
    results = {}
    
    # 1. Purchasing pattern analysis
    results['purchasing_patterns'] = purchasing_pattern_analysis(df)
    
    # 2. Product preference analysis
    results['product_preferences'] = product_preference_analysis(df)
    
    # 3. Customer segmentation
    df_segmented, seg_results = customer_segmentation(df, n_clusters=4)
    results['segmentation'] = seg_results
    
    # 4. Promotion effectiveness
    results['promotion_effectiveness'] = promotion_effectiveness_analysis(df_segmented)
    
    # 5. Satisfaction analysis
    results['satisfaction'] = satisfaction_analysis(df_segmented)
    
    # 6. Generate insights
    generate_insights(df_segmented, results)
    
    return df_segmented, results

if __name__ == "__main__":
    from data_processing import load_and_process_data
    
    # Load and process data
    df = load_and_process_data()
    
    if df is not None:
        # Run analysis
        df_analyzed, results = run_complete_analysis(df)
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE")
        print("="*80)