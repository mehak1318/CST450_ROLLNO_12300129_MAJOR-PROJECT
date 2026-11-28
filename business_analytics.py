import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load Dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Business KPIs
total_customers = len(df)

churned_customers = len(df[df["Churn"] == "Yes"])

retained_customers = len(df[df["Churn"] == "No"])

churn_rate = (churned_customers / total_customers) * 100

retention_rate = (retained_customers / total_customers) * 100

average_monthly_charges = df["MonthlyCharges"].mean()

# Display Results
print("\n===== BUSINESS ANALYTICS =====")

print("Total Customers:", total_customers)

print("Churned Customers:", churned_customers)

print("Retained Customers:", retained_customers)

print("Churn Rate:", round(churn_rate, 2), "%")

print("Retention Rate:", round(retention_rate, 2), "%")

print("Average Monthly Charges:", round(average_monthly_charges, 2))

# Customer Distribution Pie Chart

plt.figure(figsize=(7, 6))

plt.pie(
    [churned_customers, retained_customers],
    labels=["Churned Customers", "Retained Customers"],
    autopct="%1.2f%%",
    colors=["lightcoral", "lightgreen"],
    explode=[0.05, 0]
)

plt.title("Customer Churn and Retention Analysis")
plt.tight_layout()
plt.show()
# Contract-wise Churn Rate Analysis

contract_analysis = df.groupby("Contract").agg(
    Total_Customers=("Churn", "size"),
    Churned_Customers=("Churn", lambda x: (x == "Yes").sum())
)

contract_analysis["Churn_Rate"] = (
    contract_analysis["Churned_Customers"] /
    contract_analysis["Total_Customers"]
) * 100

print("\n===== CONTRACT-WISE CHURN ANALYSIS =====")

print(contract_analysis.round(2))

# Contract-wise Churn Rate Graph

plt.figure(figsize=(8, 5))

sns.barplot(
    x=contract_analysis.index,
    y=contract_analysis["Churn_Rate"],
    color="steelblue"
)

plt.title("Contract-wise Customer Churn Rate")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.tight_layout()
plt.show()
# Customer Segmentation Based on Tenure

df["Customer_Segment"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "New Customers",
        "Regular Customers",
        "Established Customers",
        "Long-term Customers"
    ]
)

segment_analysis = df.groupby(
    "Customer_Segment",
    observed=True
).agg(
    Total_Customers=("Churn", "size"),
    Churned_Customers=("Churn", lambda x: (x == "Yes").sum()),
    Average_Monthly_Charges=("MonthlyCharges", "mean")
)

segment_analysis["Churn_Rate"] = (
    segment_analysis["Churned_Customers"] /
    segment_analysis["Total_Customers"]
) * 100

print("\n===== CUSTOMER SEGMENTATION =====")
print(segment_analysis.round(2))

# Customer Segmentation Graph

plt.figure(figsize=(10, 5))

sns.barplot(
    x=segment_analysis.index,
    y=segment_analysis["Churn_Rate"],
    color="steelblue"
)

plt.title("Customer Segmentation and Churn Rate")
plt.xlabel("Customer Segment")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
# Revenue Loss Analysis

total_monthly_revenue = df["MonthlyCharges"].sum()

retained_revenue = df.loc[
    df["Churn"] == "No", "MonthlyCharges"
].sum()

monthly_revenue_loss = df.loc[
    df["Churn"] == "Yes", "MonthlyCharges"
].sum()

annual_revenue_loss = monthly_revenue_loss * 12

revenue_loss_percentage = (
    monthly_revenue_loss / total_monthly_revenue
) * 100

print("\n===== REVENUE LOSS ANALYSIS =====")

print("Total Monthly Revenue:",
      round(total_monthly_revenue, 2))

print("Retained Customer Revenue:",
      round(retained_revenue, 2))

print("Estimated Monthly Revenue Loss:",
      round(monthly_revenue_loss, 2))

print("Estimated Annual Revenue Loss:",
      round(annual_revenue_loss, 2))

print("Revenue Loss Percentage:",
      round(revenue_loss_percentage, 2), "%")


# Revenue Loss Visualization

plt.figure(figsize=(8, 6))

plt.bar(
    ["Retained Revenue", "Revenue Loss"],
    [retained_revenue, monthly_revenue_loss],
    color=["seagreen", "indianred"]
)

plt.title("Customer Churn Revenue Loss Analysis")
plt.xlabel("Revenue Category")
plt.ylabel("Monthly Revenue")
plt.tight_layout()
plt.show()
# Revenue Risk Analysis

# Load Saved Machine Learning Model
churn_model = joblib.load("churn_model.pkl")

# Select Existing Customers
active_customers = df[df["Churn"] == "No"].copy()

# Select Original Input Features
X_active = active_customers[
    churn_model.feature_names_in_
].copy()

# Convert TotalCharges into Numeric
X_active["TotalCharges"] = pd.to_numeric(
    X_active["TotalCharges"],
    errors="coerce"
)

# Predict Churn Probability
active_customers["Churn_Probability"] = (
    churn_model.predict_proba(X_active)[:, 1]
)

# Identify Customer Risk Levels
active_customers["Risk_Level"] = pd.cut(
    active_customers["Churn_Probability"],
    bins=[0, 0.30, 0.60, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"],
    include_lowest=True
)

# Calculate Estimated Revenue Risk
active_customers["Revenue_At_Risk"] = (
    active_customers["MonthlyCharges"] *
    active_customers["Churn_Probability"]
)

# Risk-wise Business Analysis
risk_analysis = active_customers.groupby(
    "Risk_Level",
    observed=True
).agg(
    Total_Customers=("customerID", "count"),
    Monthly_Charges=("MonthlyCharges", "sum"),
    Estimated_Revenue_Risk=("Revenue_At_Risk", "sum")
)

print("\n===== REVENUE RISK ANALYSIS =====")

print(risk_analysis.round(2).to_string())

print(
    "\nTotal Estimated Revenue at Risk:",
    round(active_customers["Revenue_At_Risk"].sum(), 2)
)

# Risk Analysis Graph
plt.figure(figsize=(8, 5))

plt.bar(
    risk_analysis.index.astype(str),
    risk_analysis["Total_Customers"],
    color=["seagreen", "orange", "indianred"]
)

plt.title("Customer Risk Level Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()
# Customer Retention Strategies

retention_strategies = {
    "Low Risk": "Loyalty rewards and regular engagement",

    "Medium Risk": "Personalized discounts and feedback",

    "High Risk": "Priority support and special retention offers"
}

active_customers["Retention_Strategy"] = (
    active_customers["Risk_Level"].map(retention_strategies)
)

# Display Customer Retention Recommendations

print("\n===== CUSTOMER RETENTION STRATEGIES =====")

retention_analysis = active_customers.groupby(
    "Risk_Level",
    observed=True
).agg(
    Total_Customers=("customerID", "count"),
    Revenue_At_Risk=("Revenue_At_Risk", "sum"),
    Recommended_Strategy=("Retention_Strategy", "first")
)

print(retention_analysis.round(2).to_string())

# Save Customer Risk and Retention Report

active_customers[
    [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Churn_Probability",
        "Risk_Level",
        "Revenue_At_Risk",
        "Retention_Strategy"
    ]
].to_csv(
    "customer_retention_report.csv",
    index=False
)

print("\nCustomer Retention Report saved successfully!")

print("Business Analytics completed successfully!")