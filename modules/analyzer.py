import pandas as pd
import plotly.express as px

def run_business_analysis(df):
    """
    Consolidates Steps 3-9 and Step 11.
    Focuses on extraction and insights for InsightForge.
    """
    # --- Step 3: Preparation ---
    df['Date'] = pd.to_datetime(df['Date'])
    
    # --- Step 4: Metrics ---
    total_sales = df['Sales'].sum()
    average_sale = df['Sales'].mean()
    median_sale = df['Sales'].median()
    std_dev_sale = df['Sales'].std()    
    
    # --- Step 5: Time-based ---
    df['YearMonth'] = df['Date'].dt.to_period('M')
    
    # Reset index and convert Period to Timestamp for Plotly compatibility
    monthly_sales = df.groupby('YearMonth')['Sales'].sum().reset_index()
    monthly_sales['Date_Display'] = monthly_sales['YearMonth'].dt.to_timestamp()
    
    best_month = str(monthly_sales.loc[monthly_sales['Sales'].idxmax(), 'YearMonth'])
    worst_month = str(monthly_sales.loc[monthly_sales['Sales'].idxmin(), 'YearMonth'])  
    
    # --- Step 6-8: Extraction ---
    top_selling_product_value = df.groupby('Product')['Sales'].sum().idxmax()
    most_frequent_product = df['Product'].mode()[0] 
    
    top_region = df.groupby('Region')['Sales'].sum().idxmax()
    worst_region = df.groupby('Region')['Sales'].sum().idxmin()

    avg_satisfaction = df['Customer_Satisfaction'].mean()
    std_dev_satisfaction = df['Customer_Satisfaction'].std()

    # Gender-based average sales
    gender_sales = df.groupby('Customer_Gender')['Sales'].mean().to_dict()
    
    # Best performing age group
    bins = [0, 17, 25, 35, 45, 55, 65, 100]
    labels = ['<18', '18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    df['Age_Group'] = pd.cut(df['Customer_Age'], bins=bins, labels=labels)
    best_age_group = df.groupby('Age_Group')['Sales'].mean().idxmax()
    
    # --- Step 9: Generate Summary ---
    summary = f"""
### 📊 Business Intelligence Summary

#### Overall Sales Metrics
- **Total Sales:** ${total_sales:,.2f}
- **Average Sale:** ${average_sale:.2f}
- **Median Sale:** ${median_sale:.2f}
- **Sales Standard Deviation:** ${std_dev_sale:.2f}

#### Time-based Analysis
- **Best Performing Month:** {best_month}
- **Worst Performing Month:** {worst_month}

#### Product & Regional Performance
- **Top Selling Product (Value):** {top_selling_product_value}
- **Most Frequently Sold:** {most_frequent_product}
- **Best Performing Region:** {top_region}
- **Worst Performing Region:** {worst_region}

#### Customer Insights
- **Avg. Satisfaction:** {avg_satisfaction:.2f}/5
- **Best Performing Age Group:** {best_age_group}
- **Gender-based Avg Sales:**
    - Male: ${gender_sales.get('Male', 0):.2f}
    - Female: ${gender_sales.get('Female', 0):.2f}
    """

    # --- Step 11: Create Plotly Chart ---
    fig = px.line(
        monthly_sales, 
        x='Date_Display', 
        y='Sales',
        title='Monthly Sales Trend',
        labels={'Date_Display': 'Month', 'Sales': 'Total Revenue ($)'},
        markers=True,
        template="plotly_white"
    )
    
    return summary, df, fig