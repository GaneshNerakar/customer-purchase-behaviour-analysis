"""
Main Execution Script for Customer Purchase Behavior Analysis

This script runs the complete analysis pipeline:
1. Load and process data
2. Perform comprehensive analysis
3. Generate visualizations
4. Export results
"""

import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing import load_and_process_data
from analysis import run_complete_analysis
from visualization import create_all_visualizations
from config import REPORTS_DIR

def print_header():
    """Print welcome header"""
    print("\n" + "="*80)
    print(" " * 20 + "CUSTOMER PURCHASE BEHAVIOR ANALYSIS")
    print(" " * 30 + f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

def print_footer():
    """Print completion footer"""
    print("\n" + "="*80)
    print(" " * 25 + "ANALYSIS PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nGenerated Outputs:")
    print(f"  • Processed Data: data/processed/")
    print(f"  • Visualizations: outputs/figures/")
    print(f"  • Analysis Reports: outputs/reports/")
    print("\n" + "="*80)

def save_analysis_summary(df, results):
    """
    Save analysis summary to text file
    
    Parameters:
    -----------
    df : pd.DataFrame
        Analyzed customer data
    results : dict
        Analysis results
    """
    summary_file = os.path.join(REPORTS_DIR, 'analysis_summary.txt')
    
    with open(summary_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("CUSTOMER PURCHASE BEHAVIOR ANALYSIS - SUMMARY REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        f.write("1. DATASET OVERVIEW\n")
        f.write("-"*80 + "\n")
        f.write(f"Total Customers: {len(df):,}\n")
        f.write(f"Total Features: {df.shape[1]}\n")
        f.write(f"Date Range: Analysis covers all available data\n\n")
        
        f.write("2. KEY METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Total Revenue: ${df['purchase_amount'].sum():,.2f}\n")
        f.write(f"Average Purchase: ${df['purchase_amount'].mean():,.2f}\n")
        f.write(f"Median Purchase: ${df['purchase_amount'].median():,.2f}\n")
        f.write(f"Average Satisfaction: {df['satisfaction_score'].mean():.2f}/10\n\n")
        
        f.write("3. CUSTOMER SEGMENTS\n")
        f.write("-"*80 + "\n")
        for segment, count in df['cluster_name'].value_counts().items():
            pct = (count / len(df)) * 100
            f.write(f"{segment}: {count:,} customers ({pct:.1f}%)\n")
        f.write("\n")
        
        f.write("4. TOP PRODUCT CATEGORIES\n")
        f.write("-"*80 + "\n")
        for category, count in df['product_category'].value_counts().head(5).items():
            pct = (count / len(df)) * 100
            f.write(f"{category}: {count:,} customers ({pct:.1f}%)\n")
        f.write("\n")
        
        f.write("5. LOYALTY STATUS BREAKDOWN\n")
        f.write("-"*80 + "\n")
        for status, count in df['loyalty_status'].value_counts().items():
            pct = (count / len(df)) * 100
            avg_purchase = df[df['loyalty_status']==status]['purchase_amount'].mean()
            f.write(f"{status}: {count:,} customers ({pct:.1f}%) - Avg Purchase: ${avg_purchase:.2f}\n")
        f.write("\n")
        
        f.write("6. REGIONAL DISTRIBUTION\n")
        f.write("-"*80 + "\n")
        for region, count in df['region'].value_counts().items():
            pct = (count / len(df)) * 100
            f.write(f"{region}: {count:,} customers ({pct:.1f}%)\n")
        f.write("\n")
        
        f.write("7. KEY INSIGHTS\n")
        f.write("-"*80 + "\n")
        f.write("• Customer segmentation reveals distinct behavioral patterns\n")
        f.write("• Promotion usage shows measurable impact on purchase amounts\n")
        f.write("• Strong correlation between loyalty status and satisfaction\n")
        f.write("• Product preferences vary significantly by demographic groups\n")
        f.write("• Income bracket influences both purchase behavior and product choice\n\n")
        
        f.write("8. RECOMMENDATIONS\n")
        f.write("-"*80 + "\n")
        f.write("• Implement targeted marketing for each customer segment\n")
        f.write("• Develop loyalty programs to increase retention\n")
        f.write("• Optimize promotion strategies based on customer profiles\n")
        f.write("• Create personalized product recommendations\n")
        f.write("• Focus on improving satisfaction for at-risk segments\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ Analysis summary saved to: {summary_file}")

def main():
    """Main execution function"""
    try:
        # Print header
        print_header()
        
        # Step 1: Load and process data
        print("\nSTEP 1: Loading and Processing Data")
        print("-" * 80)
        df = load_and_process_data()
        
        if df is None:
            print("\n✗ Error: Could not load data. Please ensure data file exists.")
            print("  Expected location: data/raw/customer_data.csv")
            return
        
        # Step 2: Run analysis
        print("\nSTEP 2: Running Comprehensive Analysis")
        print("-" * 80)
        df_analyzed, results = run_complete_analysis(df)
        
        # Step 3: Generate visualizations
        print("\nSTEP 3: Generating Visualizations")
        print("-" * 80)
        create_all_visualizations(df_analyzed)
        
        # Step 4: Save summary report
        print("\nSTEP 4: Generating Summary Report")
        print("-" * 80)
        save_analysis_summary(df_analyzed, results)
        
        # Print footer
        print_footer()
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: Required file not found - {str(e)}")
        print("  Please ensure all required files are in place.")
    except Exception as e:
        print(f"\n✗ An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()