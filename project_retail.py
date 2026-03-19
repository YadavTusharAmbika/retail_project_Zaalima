from datetime import datetime
import pandas as pd
import mysql.connector
from sqlalchemy import create_engine
from sqlalchemy import types
import smtplib
from email.message import EmailMessage
from mlxtend.frequent_patterns import apriori, association_rules

conn=mysql.connector.connect(host="localhost",
                             user="root",
                             password="kantha",
                             database="retail")
engine=create_engine('mysql+mysqlconnector://root:kantha@localhost/retail')

sql_query = """
SELECT 
    f.InvoiceNo,
    c.CustomerID,
    p.Description,
    f.Quantity,
    m.email AS Email,
    f.InvoiceTimestamp AS InvoiceDate,
    p.UnitPrice,
    f.TotalAmount
FROM FactSales f
JOIN DimCustomer c ON f.CustomerKey = c.CustomerKey
JOIN DimProduct p ON f.ProductKey = p.ProductKey
JOIN customer_master_list m ON f.CustomerKey = m.CustomerKey
"""

df = pd.read_sql(sql_query, engine)
#print(df)

snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
    'InvoiceNo': 'nunique',                                # Frequency
    'TotalAmount': 'sum'                                   # Monetary
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# 4. Scoring & Segmentation (R, F, M: 1-5)
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])

def assign_segment(row):
    r, f = int(row['R_Score']), int(row['F_Score'])
    if r >= 4 and f >= 4: return 'Champions'
    if r <= 2 and f <= 2: return 'Hibernating'
    if r <= 2 and f >= 4: return 'At Risk'
    if r >= 4 and f <= 2: return 'New Customers'
    return 'Loyal Customers'

rfm['Segment'] = rfm.apply(assign_segment, axis=1)
#sorted_table = rfm[['Segment']].sort_values(by='Segment', ascending=False)

#print("-" * 40)
#print(f"{'CUSTOMER ID':<15} | {'SEGMENT NAME':<20}")
#print("-" * 40)
#print(sorted_table)
#print("-" * 40)
# --- NEW: PRINT LOGIC FOR CONSOLE ---
'''print("-" * 30)
print("CUSTOMER SEGMENTATION REPORT")
print("-" * 30)
# Print the count of customers in each segment
print(rfm['Segment'].value_counts())

print("\nTHE CHAMPIONS:")
# Print specific high-value customers
print(rfm[rfm['Segment'] == 'Champions'])
print("-" * 30)

print("\n AT RISK:")
# Print specific at risk customers
print(rfm[rfm['Segment'] == 'At Risk'])
print("-" * 30)

print("\n HIBERNATING:")
# Print specific hibernating customers
print(rfm[rfm['Segment'] == 'Hibernating'])
print("-" * 30)

print("\n LOYAL CUSTOMER")
#Print specific Loyal Customers
print(rfm[rfm['Segment']=='Loyal Customers'])
print("-"*30)
'''
# rfm_final = rfm.reset_index()
#------------------------------------------------------
#who is the most spending customer
# 1. Calculate Total Expenditure per Customer
# We group by CustomerID and sum the TotalAmount
customer_expenditure = df.groupby('CustomerID')['TotalAmount'].sum().reset_index()

# 2. Rename columns for clarity
customer_expenditure.columns = ['Customer_ID', 'Total_Spent']

# 3. Sort by Total Spent in Descending Order (Highest spenders first)
sorted_expenditure = customer_expenditure.sort_values(by='Total_Spent', ascending=False)

# --- PRINT THE RESULTS ---
'''print("-" * 35)
print("TOTAL CUSTOMER EXPENDITURE REPORT")
print("-" * 35)
print(sorted_expenditure.head(100)) # Shows the Top 10 spenders
print("-" * 35)
'''
# 6. Create Last Update Metadata
# This helps the dashboard user know when the data was last processed
last_update_df = pd.DataFrame({
    'Process_Name': ['RFM_Segmentation_Update'],
    'Last_Run_Timestamp': [datetime.now()],
    'Rows_Processed': [len(df)]
})

# 7. SAVE TO SQL (The Production Part)
# ======================================================

# Save RFM Segments (index=True keeps the CustomerID)
rfm.to_sql(
    name='customer_segments',
    con=engine,
    if_exists='replace',
    index=True,
    dtype={'CustomerID': types.VARCHAR(50)}  # This fixes the "key length" error
)

# Save Expenditure Tracking
sorted_expenditure.to_sql(name='customer_expenditure', con=engine, if_exists='replace', index=False)

# Save Last Update Table
last_update_df.to_sql(name='process_metadata', con=engine, if_exists='replace', index=False)

print("-" * 35)
print("SUCCESS: DATABASE TABLES UPDATED")
print("-" * 35)
print(f"Tables 'customer_segments', 'customer_expenditure', and 'process_metadata' are now live in MySQL.")

# ======================================================
# CONSOLE PRINTOUTS (For Verification)
# ======================================================
print("\n[Segment Distribution]")
print(rfm['Segment'].value_counts())

print("\n[Top 5 Spenders]")
print(sorted_expenditure.head(5))
#---------------------------------------------------------------------
# --- 1. PREPARE THE DATA FOR Master Basket Algorithm ---
# We need a matrix where each row is an Invoice and each column is a Product
basket = (df.groupby(['InvoiceNo', 'Description'])['Quantity']
          .sum().unstack().reset_index().fillna(0)
          .set_index('InvoiceNo'))

# Convert quantities to 1 (Bought) or 0 (Not Bought)
def encode_units(x):
    if x <= 0: return 0
    if x >= 1: return 1

basket_sets = basket.map(encode_units)
# --- 2. RUN APRIORI ALGORITHM ---
# Find frequent itemsets (products bought together in at least 3% of transactions)
frequent_itemsets = apriori(basket_sets, min_support=0.005, use_colnames=True)

# Generate Association Rules
# 'lift' > 1 means the products are likely to be bought together
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Clean up the rules for the database
# Convert frozensets to strings so MySQL can read them
rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

# Sort by 'confidence' (the probability that if they buy A, they will buy B)
recommendations = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].sort_values('confidence', ascending=False)

# --- 3. SAVE RECOMMENDATIONS TO MYSQL ---
recommendations.to_sql(name='product_recommendations', con=engine, if_exists='replace', index=False)

print("\n[SUCCESS] Market Basket Analysis complete. Recommendations saved to 'product_recommendations' table.")
#------------------------------------------------------------------------------
# # --- 1. SETTINGS: SMTP CONFIGURATION ---
# SMTP_SERVER = "smtp.gmail.com"
# SMTP_PORT = 587
# SENDER_EMAIL = "subkan4907@gmail.com"
# SENDER_PASSWORD = "ptujhujapesdqneu"
#
#
# # --- 2. THE EMAIL DISPATCH FUNCTION ---
# def send_marketing_email(receiver_email, customer_id, segment):
#     msg = EmailMessage()
#
#     # Customize content based on segment
#     if segment == 'Champions':
#         subject = "VIP Reward Inside! 🌟"
#         content = f"Hi {customer_id}, as a Champion, here is early access to our new stock!"
#     elif segment == 'At Risk':
#         subject = "We miss you! 25% Off Code 🎁"
#         content = f"Hi {customer_id}, we'd love to see you back. Use code COMEBACK25 for 25% off!"
#     elif segment == 'New Customers':
#         subject = "Welcome to the Family! 👋"
#         content = f"Hi {customer_id}, thanks for your first order! Here's a gift for your next one."
#     else:
#         subject = "Check out our latest arrivals! 🔥"
#         content = f"Hi {customer_id}, we have new items you might love!"
#
#     msg['Subject'] = subject
#     msg['From'] = SENDER_EMAIL
#     msg['To'] = receiver_email
#     msg.set_content(content)
#
#     try:
#         with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as smtp:
#             smtp.starttls()
#             smtp.login(SENDER_EMAIL, SENDER_PASSWORD)
#             smtp.send_message(msg)
#         return True
#     except Exception as e:
#         print(f"❌ Failed to send to {receiver_email}: {e}")
#         return False
# # --- 3. EXECUTION LOOP ---
# print(f"🚀 Starting Email Dispatch for {len(rfm_final)} unique customers...")
#
# for index, row in rfm_final.iterrows():
#     # Now row['Email'] will exist and be unique per customer
#     success = send_marketing_email(row['Email'], row['CustomerID'], row['Segment'])
#     if success:
#         print(f"✅ Email sent to {row['CustomerID']} ({row['Segment']})")
