import streamlit as st
import pandas as pd  # Necessary to load the data
from modules.analyzer import run_business_analysis

st.title("📊 Business Intelligence Dashboard")

# 1. Load the data (Requirement: Step 1-2)
data_path = "Dataset/sales_data.csv"

try:
    # Read the file
    df = pd.read_csv(data_path)
    
    # 2. Pass 'df' into the function (Fixes the TypeError)
    summary, analyzed_df, sales_chart = run_business_analysis(df)

    if analyzed_df is not None:
        # Requirement: Visualizations (Requirement 13)
        st.plotly_chart(sales_chart, use_container_width=True)
        
        # Requirement: Statistical Measures (Requirement 9)
        st.write("### 💡 Key Insights")
        st.markdown(summary)
        
        # Requirement: Displaying the data
        with st.expander("View Processed Data Table"):
            st.dataframe(analyzed_df)
            
except FileNotFoundError:
    st.error(f"⚠️ Dataset not found! Please ensure 'sales_data.csv' is in the 'Dataset/' folder.")
except Exception as e:
    st.error(f"❌ An error occurred: {e}")