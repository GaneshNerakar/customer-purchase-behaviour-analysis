"""
Visualization Module
Functions for creating insightful visualizations of customer data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import FIGURES_DIR, FIGURE_SIZE, DPI
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = FIGURE_SIZE
plt.rcParams['figure.dpi'] = DPI

def save_figure(filename):
    """Helper function to save figures"""
    filepath = os.path.join(FIGURES_DIR, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=DPI, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_demographic_distribution(df):
    """
    Create demographic distribution visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("\nGenerating demographic distribution plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Age distribution
    axes[0, 0].hist(df['age'], bins=30, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Age Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Frequency')
    
    # Gender distribution
    gender_counts = df['gender'].value_counts()
    axes[0, 1].pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
                   colors=['lightcoral', 'lightskyblue'], startangle=90)
    axes[0, 1].set_title('Gender Distribution', fontsize=14, fontweight='bold')
    
    # Income distribution
    axes[0, 2].hist(df['income'], bins=30, color='lightgreen', edgecolor='black')
    axes[0, 2].set_title('Income Distribution', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Income ($)')
    axes[0, 2].set_ylabel('Frequency')
    
    # Education distribution
    education_counts = df['education'].value_counts()
    axes[1, 0].barh(education_counts.index, education_counts.values, color='orange')
    axes[1, 0].set_title('Education Level Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Count')
    
    # Region distribution
    region_counts = df['region'].value_counts()
    axes[1, 1].bar(region_counts.index, region_counts.values, color='purple', alpha=0.7)
    axes[1, 1].set_title('Regional Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # Age group distribution
    age_group_counts = df['age_group'].value_counts().sort_index()
    axes[1, 2].bar(age_group_counts.index, age_group_counts.values, color='teal', alpha=0.7)
    axes[1, 2].set_title('Age Group Distribution', fontsize=14, fontweight='bold')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    save_figure('01_demographic_distribution.png')

def plot_purchase_patterns(df):
    """
    Create purchase pattern visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating purchase pattern plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Purchase amount distribution
    axes[0, 0].hist(df['purchase_amount'], bins=50, color='gold', edgecolor='black')
    axes[0, 0].set_title('Purchase Amount Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Purchase Amount ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(df['purchase_amount'].mean(), color='red', 
                       linestyle='--', label=f'Mean: ${df["purchase_amount"].mean():.2f}')
    axes[0, 0].legend()
    
    # Purchase frequency distribution
    freq_counts = df['purchase_frequency'].value_counts()
    axes[0, 1].bar(freq_counts.index, freq_counts.values, color='coral')
    axes[0, 1].set_title('Purchase Frequency Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Purchase amount by frequency - FIXED VERSION
    freq_order = ['rare', 'occasional', 'frequent']
    freq_order = [f for f in freq_order if f in df['purchase_frequency'].unique()]
    
    if len(freq_order) > 0:
        df_freq = df[df['purchase_frequency'].isin(freq_order)].copy()
        df_freq['purchase_frequency'] = pd.Categorical(df_freq['purchase_frequency'], 
                                                        categories=freq_order, ordered=True)
        
        # Use simplified boxplot without palette parameter
        try:
            sns.boxplot(data=df_freq, x='purchase_frequency', y='purchase_amount', 
                        ax=axes[1, 0], color='skyblue')
        except:
            # Fallback to basic plotting if boxplot fails
            for i, freq in enumerate(freq_order):
                data = df_freq[df_freq['purchase_frequency'] == freq]['purchase_amount']
                axes[1, 0].boxplot([data], positions=[i], widths=0.6)
            axes[1, 0].set_xticks(range(len(freq_order)))
            axes[1, 0].set_xticklabels(freq_order)
        
        axes[1, 0].set_title('Purchase Amount by Frequency', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Purchase Frequency')
        axes[1, 0].set_ylabel('Purchase Amount ($)')
        axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Loyalty status vs purchase amount - FIXED VERSION
    try:
        sns.boxplot(data=df, x='loyalty_status', y='purchase_amount', 
                    ax=axes[1, 1], color='lightgreen')
    except:
        # Fallback method
        loyalty_groups = df.groupby('loyalty_status')['purchase_amount'].apply(list)
        axes[1, 1].boxplot(loyalty_groups.values, labels=loyalty_groups.index)
    
    axes[1, 1].set_title('Purchase Amount by Loyalty Status', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Loyalty Status')
    axes[1, 1].set_ylabel('Purchase Amount ($)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    save_figure('02_purchase_patterns.png')

def plot_product_preferences(df):
    """
    Create product preference visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating product preference plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Product category distribution
    category_counts = df['product_category'].value_counts()
    axes[0, 0].pie(category_counts, labels=category_counts.index, autopct='%1.1f%%',
                   startangle=90, colors=sns.color_palette('pastel'))
    axes[0, 0].set_title('Product Category Distribution', fontsize=14, fontweight='bold')
    
    # Product preferences by gender
    gender_product = pd.crosstab(df['gender'], df['product_category'], normalize='index') * 100
    gender_product.plot(kind='bar', ax=axes[0, 1], width=0.8)
    axes[0, 1].set_title('Product Preferences by Gender', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Gender')
    axes[0, 1].set_ylabel('Percentage (%)')
    axes[0, 1].legend(title='Product Category', bbox_to_anchor=(1.05, 1))
    axes[0, 1].tick_params(axis='x', rotation=0)
    
    # Product preferences by age group
    age_product = pd.crosstab(df['age_group'], df['product_category'], normalize='index') * 100
    age_product.plot(kind='bar', ax=axes[1, 0], width=0.8, stacked=True)
    axes[1, 0].set_title('Product Preferences by Age Group (Stacked)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Age Group')
    axes[1, 0].set_ylabel('Percentage (%)')
    axes[1, 0].legend(title='Product Category', bbox_to_anchor=(1.05, 1))
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Average purchase amount by category
    category_avg = df.groupby('product_category')['purchase_amount'].mean().sort_values(ascending=False)
    axes[1, 1].barh(category_avg.index, category_avg.values, color='steelblue')
    axes[1, 1].set_title('Average Purchase Amount by Category', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Average Purchase Amount ($)')
    
    save_figure('03_product_preferences.png')

def plot_customer_segmentation(df):
    """
    Create customer segmentation visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data with cluster labels
    """
    print("Generating customer segmentation plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Cluster distribution
    cluster_counts = df['cluster_name'].value_counts()
    axes[0, 0].bar(range(len(cluster_counts)), cluster_counts.values, 
                   color=sns.color_palette('Set3', len(cluster_counts)))
    axes[0, 0].set_xticks(range(len(cluster_counts)))
    axes[0, 0].set_xticklabels(cluster_counts.index, rotation=45, ha='right')
    axes[0, 0].set_title('Customer Segment Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Number of Customers')
    
    # Income vs Purchase Amount by cluster
    for cluster_name in df['cluster_name'].unique():
        cluster_data = df[df['cluster_name'] == cluster_name]
        axes[0, 1].scatter(cluster_data['income'], cluster_data['purchase_amount'], 
                          label=cluster_name, alpha=0.6, s=50)
    axes[0, 1].set_title('Income vs Purchase Amount by Segment', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Income ($)')
    axes[0, 1].set_ylabel('Purchase Amount ($)')
    axes[0, 1].legend(bbox_to_anchor=(1.05, 1))
    
    # Age vs Satisfaction by cluster
    for cluster_name in df['cluster_name'].unique():
        cluster_data = df[df['cluster_name'] == cluster_name]
        axes[1, 0].scatter(cluster_data['age'], cluster_data['satisfaction_score'], 
                          label=cluster_name, alpha=0.6, s=50)
    axes[1, 0].set_title('Age vs Satisfaction by Segment', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Age')
    axes[1, 0].set_ylabel('Satisfaction Score')
    axes[1, 0].legend(bbox_to_anchor=(1.05, 1))
    
    # Cluster characteristics heatmap
    cluster_stats = df.groupby('cluster_name').agg({
        'age': 'mean',
        'income': 'mean',
        'purchase_amount': 'mean',
        'satisfaction_score': 'mean',
        'promotion_usage': 'mean'
    })
    
    # Normalize for better visualization
    cluster_stats_norm = (cluster_stats - cluster_stats.min()) / (cluster_stats.max() - cluster_stats.min())
    
    sns.heatmap(cluster_stats_norm.T, annot=True, fmt='.2f', cmap='YlOrRd', 
                ax=axes[1, 1], cbar_kws={'label': 'Normalized Value'})
    axes[1, 1].set_title('Cluster Characteristics (Normalized)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Customer Segment')
    
    save_figure('04_customer_segmentation.png')

def plot_satisfaction_analysis(df):
    """
    Create satisfaction analysis visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating satisfaction analysis plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Satisfaction score distribution
    axes[0, 0].hist(df['satisfaction_score'], bins=10, color='lightblue', 
                    edgecolor='black', range=(1, 11))
    axes[0, 0].set_title('Satisfaction Score Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Satisfaction Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(df['satisfaction_score'].mean(), color='red', 
                       linestyle='--', label=f'Mean: {df["satisfaction_score"].mean():.2f}')
    axes[0, 0].legend()
    
    # Satisfaction by loyalty status
    sns.violinplot(data=df, x='loyalty_status', y='satisfaction_score', 
                   ax=axes[0, 1], palette='muted')
    axes[0, 1].set_title('Satisfaction by Loyalty Status', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Loyalty Status')
    axes[0, 1].set_ylabel('Satisfaction Score')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Satisfaction by product category
    category_sat = df.groupby('product_category')['satisfaction_score'].mean().sort_values(ascending=False)
    axes[1, 0].barh(category_sat.index, category_sat.values, color='mediumseagreen')
    axes[1, 0].set_title('Average Satisfaction by Product Category', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Average Satisfaction Score')
    axes[1, 0].axvline(df['satisfaction_score'].mean(), color='red', linestyle='--', alpha=0.7)
    
    # Satisfaction vs Purchase Amount
    axes[1, 1].scatter(df['satisfaction_score'], df['purchase_amount'], alpha=0.3, s=30)
    axes[1, 1].set_title('Satisfaction vs Purchase Amount', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Satisfaction Score')
    axes[1, 1].set_ylabel('Purchase Amount ($)')
    
    # Add trend line
    z = np.polyfit(df['satisfaction_score'], df['purchase_amount'], 1)
    p = np.poly1d(z)
    axes[1, 1].plot(df['satisfaction_score'].sort_values(), 
                    p(df['satisfaction_score'].sort_values()), 
                    "r--", alpha=0.8, linewidth=2, label='Trend')
    axes[1, 1].legend()
    
    save_figure('05_satisfaction_analysis.png')

def plot_promotion_analysis(df):
    """
    Create promotion effectiveness visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating promotion analysis plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Promotion usage distribution
    promo_counts = df['promotion_usage'].value_counts()
    colors = ['lightcoral', 'lightgreen']
    axes[0, 0].pie(promo_counts, labels=['No Promotion', 'Used Promotion'], 
                   autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0, 0].set_title('Promotion Usage Distribution', fontsize=14, fontweight='bold')
    
    # Purchase amount: Promotion vs No Promotion
    promo_groups = df.groupby('promotion_usage')['purchase_amount'].mean()
    axes[0, 1].bar(['No Promotion', 'Used Promotion'], promo_groups.values, 
                   color=colors, edgecolor='black')
    axes[0, 1].set_title('Average Purchase Amount by Promotion Usage', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Average Purchase Amount ($)')
    
    # Add value labels
    for i, v in enumerate(promo_groups.values):
        axes[0, 1].text(i, v + 50, f'${v:.2f}', ha='center', fontweight='bold')
    
    # Promotion effectiveness by loyalty status
    loyalty_promo = df.groupby(['loyalty_status', 'promotion_usage'])['purchase_amount'].mean().unstack()
    loyalty_promo.plot(kind='bar', ax=axes[1, 0], color=colors, width=0.8)
    axes[1, 0].set_title('Promotion Impact by Loyalty Status', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Loyalty Status')
    axes[1, 0].set_ylabel('Average Purchase Amount ($)')
    axes[1, 0].legend(['No Promotion', 'Used Promotion'])
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Satisfaction: Promotion users vs non-users
    sns.boxplot(data=df, x='promotion_usage', y='satisfaction_score', 
                ax=axes[1, 1], palette=colors)
    axes[1, 1].set_title('Satisfaction Score by Promotion Usage', fontsize=14, fontweight='bold')
    axes[1, 1].set_xticklabels(['No Promotion', 'Used Promotion'])
    axes[1, 1].set_ylabel('Satisfaction Score')
    
    save_figure('06_promotion_analysis.png')

def plot_correlation_heatmap(df):
    """
    Create correlation heatmap for numerical features
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating correlation heatmap...")
    
    # Select numerical columns
    numerical_cols = ['age', 'income', 'purchase_amount', 'promotion_usage', 'satisfaction_score']
    correlation_matrix = df[numerical_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={'label': 'Correlation'})
    plt.title('Correlation Heatmap of Key Metrics', fontsize=16, fontweight='bold', pad=20)
    
    save_figure('07_correlation_heatmap.png')

def plot_income_analysis(df):
    """
    Create income-related visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data
    """
    print("Generating income analysis plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Income bracket distribution
    income_counts = df['income_bracket'].value_counts()
    axes[0, 0].bar(income_counts.index, income_counts.values, color='gold', edgecolor='black')
    axes[0, 0].set_title('Income Bracket Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Purchase amount by income bracket
    sns.boxplot(data=df, x='income_bracket', y='purchase_amount', 
                ax=axes[0, 1], palette='YlOrRd')
    axes[0, 1].set_title('Purchase Amount by Income Bracket', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Income Bracket')
    axes[0, 1].set_ylabel('Purchase Amount ($)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Product preferences by income
    income_product = pd.crosstab(df['income_bracket'], df['product_category'], normalize='index') * 100
    income_product.plot(kind='bar', ax=axes[1, 0], stacked=True, width=0.8)
    axes[1, 0].set_title('Product Preferences by Income (Stacked %)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Income Bracket')
    axes[1, 0].set_ylabel('Percentage (%)')
    axes[1, 0].legend(title='Product Category', bbox_to_anchor=(1.05, 1))
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Satisfaction by income bracket
    income_sat = df.groupby('income_bracket')['satisfaction_score'].mean().sort_index()
    axes[1, 1].plot(income_sat.index, income_sat.values, marker='o', 
                    linewidth=2, markersize=10, color='darkgreen')
    axes[1, 1].set_title('Average Satisfaction by Income Bracket', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Income Bracket')
    axes[1, 1].set_ylabel('Average Satisfaction Score')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    save_figure('08_income_analysis.png')

def create_all_visualizations(df):
    """
    Generate all visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        Customer data with all features and cluster labels
    """
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    plot_demographic_distribution(df)
    plot_purchase_patterns(df)
    plot_product_preferences(df)
    plot_customer_segmentation(df)
    plot_satisfaction_analysis(df)
    plot_promotion_analysis(df)
    plot_correlation_heatmap(df)
    plot_income_analysis(df)
    
    print("\n" + "="*80)
    print(f"✓ All visualizations saved to: {FIGURES_DIR}")
    print("="*80)

if __name__ == "__main__":
    from data_processing import load_and_process_data
    from analysis import run_complete_analysis
    
    # Load and process data
    df = load_and_process_data()
    
    if df is not None:
        # Run analysis to get cluster labels
        df_analyzed, _ = run_complete_analysis(df)
        
        # Create visualizations
        create_all_visualizations(df_analyzed)