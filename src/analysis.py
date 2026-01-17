"""
DAXWELL DATA ANALYST PROJECT
Superstore Sales Analysis
Author: Ramadhantya Arumbinang
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_and_explore_data(filepath):
    """Load dataset dan lakukan exploratory analysis"""
    print("📂 Loading Superstore dataset...")
    
    # Load data
    df = pd.read_csv(filepath, encoding='latin1')
    
    print(f"✅ Dataset loaded successfully!")
    print(f"   Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Size: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    
    # Basic info
    print("\n📊 DATASET OVERVIEW:")
    print("=" * 50)
    print(df.info())
    
    print("\n🔍 FIRST 5 ROWS:")
    print(df.head())
    
    print("\n📈 BASIC STATISTICS:")
    print(df.describe())
    
    return df

def data_cleaning(df):
    """Clean data dan handle missing values"""
    print("\n🧹 DATA CLEANING PROCESS:")
    print("=" * 50)
    
    # 1. Check missing values
    missing_values = df.isnull().sum()
    print("Missing values per column:")
    print(missing_values[missing_values > 0])
    
    # 2. Convert date columns
    date_columns = ['Order Date', 'Ship Date']
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            print(f"✓ Converted {col} to datetime")
    
    # 3. Handle duplicates
    duplicates = df.duplicated().sum()
    print(f"✓ Found {duplicates} duplicate rows")
    df = df.drop_duplicates()
    
    # 4. Check data types
    print("\n📋 DATA TYPES:")
    print(df.dtypes)
    
    return df

def business_analysis(df):
    """Perform business-focused analysis"""
    print("\n💼 BUSINESS PERFORMANCE ANALYSIS:")
    print("=" * 50)
    
    # 1. Overall Performance
    total_sales = df['Sales'].sum()
    total_profit = df['Profit'].sum()
    total_orders = df['Order ID'].nunique()
    total_customers = df['Customer ID'].nunique()
    
    print(f"💰 Total Sales: ${total_sales:,.2f}")
    print(f"💵 Total Profit: ${total_profit:,.2f}")
    print(f"📦 Total Orders: {total_orders:,}")
    print(f"👥 Total Customers: {total_customers:,}")
    print(f"📊 Profit Margin: {(total_profit/total_sales*100):.1f}%")
    
    # 2. Monthly Trends
    df['Order Month'] = df['Order Date'].dt.to_period('M')
    monthly_sales = df.groupby('Order Month').agg({
        'Sales': 'sum',
        'Profit': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    
    monthly_sales['Profit Margin'] = (monthly_sales['Profit'] / monthly_sales['Sales']) * 100
    
    print("\n📅 MONTHLY PERFORMANCE:")
    print(monthly_sales.tail(6))  # Last 6 months
    
    # 3. Category Performance
    category_perf = df.groupby('Category').agg({
        'Sales': 'sum',
        'Profit': 'sum',
        'Quantity': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    
    category_perf['Profit Margin'] = (category_perf['Profit'] / category_perf['Sales']) * 100
    category_perf = category_perf.sort_values('Sales', ascending=False)
    
    print("\n📦 CATEGORY PERFORMANCE:")
    print(category_perf)
    
    # 4. Customer Segmentation
    customer_summary = df.groupby('Segment').agg({
        'Customer ID': 'nunique',
        'Sales': 'sum',
        'Profit': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    
    customer_summary['Avg Order Value'] = customer_summary['Sales'] / customer_summary['Order ID']
    customer_summary['Profit per Customer'] = customer_summary['Profit'] / customer_summary['Customer ID']
    
    print("\n👥 CUSTOMER SEGMENT ANALYSIS:")
    print(customer_summary)
    
    return {
        'monthly_sales': monthly_sales,
        'category_perf': category_perf,
        'customer_summary': customer_summary
    }

def generate_visualizations(df, analysis_results):
    """Generate charts and save to file"""
    print("\n🎨 GENERATING VISUALIZATIONS...")
    
    # Create outputs directory
    os.makedirs('outputs/charts', exist_ok=True)
    
    # 1. Monthly Sales Trend
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    monthly_data = analysis_results['monthly_sales']
    plt.plot(monthly_data['Order Month'].astype(str), monthly_data['Sales'], 
             marker='o', linewidth=2, markersize=6)
    plt.title('Monthly Sales Trend', fontsize=14, fontweight='bold')
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    
    # 2. Category Performance
    plt.subplot(1, 2, 2)
    category_data = analysis_results['category_perf']
    bars = plt.bar(category_data['Category'], category_data['Sales'], 
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.title('Sales by Category', fontsize=14, fontweight='bold')
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1000,
                f'${height:,.0f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('outputs/charts/monthly_category_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: monthly_category_analysis.png")
    
    # 3. Profit Margin by Category
    plt.figure(figsize=(10, 6))
    colors = ['green' if x > 0 else 'red' for x in category_data['Profit Margin']]
    bars = plt.bar(category_data['Category'], category_data['Profit Margin'], color=colors)
    plt.title('Profit Margin by Category (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Profit Margin %', fontsize=12)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10,
                fontweight='bold' if height > 0 else 'normal')
    
    plt.tight_layout()
    plt.savefig('outputs/charts/profit_margin_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: profit_margin_analysis.png")
    
    # 4. Customer Segment Analysis
    plt.figure(figsize=(12, 5))
    
    customer_data = analysis_results['customer_summary']
    
    plt.subplot(1, 3, 1)
    plt.pie(customer_data['Customer ID'], labels=customer_data['Segment'], 
            autopct='%1.1f%%', startangle=90)
    plt.title('Customer Distribution')
    
    plt.subplot(1, 3, 2)
    plt.bar(customer_data['Segment'], customer_data['Avg Order Value'])
    plt.title('Average Order Value')
    plt.ylabel('Amount ($)')
    
    plt.subplot(1, 3, 3)
    plt.bar(customer_data['Segment'], customer_data['Profit per Customer'])
    plt.title('Profit per Customer')
    plt.ylabel('Amount ($)')
    
    plt.tight_layout()
    plt.savefig('outputs/charts/customer_segment_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: customer_segment_analysis.png")

def generate_business_report(df, analysis_results):
    """Generate text report dengan insights bisnis"""
    print("\n📝 GENERATING BUSINESS REPORT...")
    
    report = []
    report.append("=" * 60)
    report.append("DAXWELL DATA ANALYST PROJECT - BUSINESS REPORT")
    report.append("=" * 60)
    report.append(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Executive Summary
    report.append("📌 EXECUTIVE SUMMARY")
    report.append("-" * 40)
    total_sales = df['Sales'].sum()
    total_profit = df['Profit'].sum()
    report.append(f"• Total Revenue: ${total_sales:,.2f}")
    report.append(f"• Total Profit: ${total_profit:,.2f}")
    report.append(f"• Overall Profit Margin: {(total_profit/total_sales*100):.1f}%")
    report.append(f"• Number of Orders: {df['Order ID'].nunique():,}")
    report.append(f"• Unique Customers: {df['Customer ID'].nunique():,}")
    
    # Key Insights
    report.append("\n🔑 KEY BUSINESS INSIGHTS")
    report.append("-" * 40)
    
    # Best performing category
    best_category = analysis_results['category_perf'].iloc[0]
    report.append(f"1. TOP PERFORMING CATEGORY: {best_category['Category']}")
    report.append(f"   • Sales: ${best_category['Sales']:,.2f}")
    report.append(f"   • Profit Margin: {best_category['Profit Margin']:.1f}%")
    
    # Best customer segment
    best_segment = analysis_results['customer_summary'].sort_values('Profit per Customer', ascending=False).iloc[0]
    report.append(f"\n2. MOST VALUABLE CUSTOMER SEGMENT: {best_segment['Segment']}")
    report.append(f"   • Profit per Customer: ${best_segment['Profit per Customer']:,.2f}")
    report.append(f"   • Average Order Value: ${best_segment['Avg Order Value']:,.2f}")
    
    # Monthly trend insight
    monthly_data = analysis_results['monthly_sales']
    best_month = monthly_data.loc[monthly_data['Sales'].idxmax()]
    report.append(f"\n3. BEST PERFORMING MONTH: {best_month['Order Month']}")
    report.append(f"   • Sales: ${best_month['Sales']:,.2f}")
    report.append(f"   • Profit Margin: {best_month['Profit Margin']:.1f}%")
    
    # Recommendations
    report.append("\n💡 STRATEGIC RECOMMENDATIONS")
    report.append("-" * 40)
    report.append("1. FOCUS ON PROFITABLE CATEGORIES")
    report.append("   • Invest more in high-margin product categories")
    report.append("   • Review pricing strategy for low-margin categories")
    report.append("")
    report.append("2. CUSTOMER RETENTION STRATEGY")
    report.append("   • Develop loyalty programs for high-value segments")
    report.append("   • Personalize marketing for different customer segments")
    report.append("")
    report.append("3. INVENTORY OPTIMIZATION")
    report.append("   • Stock up before peak seasons identified in monthly trends")
    report.append("   • Reduce inventory for slow-moving products")
    
    report.append("\n" + "=" * 60)
    report.append("END OF REPORT")
    report.append("=" * 60)
    
    # Save report
    os.makedirs('outputs/reports', exist_ok=True)
    report_path = 'outputs/reports/business_insights_report.txt'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"✅ Report saved: {report_path}")
    
    # Print summary to console
    print("\n📋 REPORT SUMMARY:")
    for line in report[:20]:  # Print first 20 lines
        print(line)

def main():
    """Main function to run the analysis"""
    print("=" * 60)
    print("DAXWELL DATA ANALYST PROJECT - SUPERSTORE ANALYSIS")
    print("=" * 60)
    
    try:
        # Step 1: Load data
        filepath = 'data/Superstore.csv'  # Update path sesuai lokasi file
        df = load_and_explore_data(filepath)
        
        # Step 2: Data cleaning
        df = data_cleaning(df)
        
        # Step 3: Business analysis
        analysis_results = business_analysis(df)
        
        # Step 4: Generate visualizations
        generate_visualizations(df, analysis_results)
        
        # Step 5: Generate report
        generate_business_report(df, analysis_results)
        
        print("\n" + "=" * 60)
        print("🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\n📁 OUTPUTS GENERATED:")
        print("• Charts: outputs/charts/")
        print("• Report: outputs/reports/business_insights_report.txt")
        print("\n🚀 Ready for video presentation!")
        
    except FileNotFoundError:
        print(f"❌ ERROR: File not found at {filepath}")
        print("Please download Superstore.csv from Kaggle and place it in the 'data' folder")
        print("Download link: https://www.kaggle.com/datasets/vivek468/superstore-dataset-final")
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        print("Please check your Python installation and dependencies")

if __name__ == "__main__":
    main()