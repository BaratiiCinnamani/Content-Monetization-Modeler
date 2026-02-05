import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

#Models
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import joblib

#Dataset Loading
df= pd.read_csv("youtube_ad_revenue_dataset.csv")

#Keep target column and unique value column Video_id separate
target="ad_revenue_usd"
id_col="video_id"
date_col="date"


#Features only - drop target and Unique value column Video_id 
features_df=df.drop(columns=[date_col,id_col,target])

#Data Inspecting
"""print("Shape of Dataset:", features_df.shape)
print("\nColumns:\n", features_df.columns)
print("\nFirst 20 rows:\n", features_df.head(20))
print("\nData Types:\n", features_df.dtypes)
print("\nMissing Values:\n", features_df.isnull().sum())
print("\nDuplicates:\n", features_df.duplicated().sum())
print("\nDataset Numeric Summary:\n", features_df.describe())

#Checking duplicates in each column, getting unique and total values for each column
for col in features_df.columns:
   duplicate_count=features_df[col].duplicated().sum()
   unique_count=features_df[col].nunique()
   total_count=features_df[col].shape[0]
   print(f"Column '{col}' has {duplicate_count} duplicate values")
   print(f"Column '{col}' has {unique_count} unique values out of {total_count} ")

#Viewing actual duplicate rows
duplicate_rows=features_df[features_df.duplicated(keep=False)]
print(duplicate_rows.head(10))"""



#Univariant Analysis  (One column at a time - Numerical Columns)
num_cols=["views", "likes", "comments", "watch_time_minutes", "video_length_minutes", "subscribers"]

"""for col in num_cols:
    plt.figure(figsize=(8,8))
    sns.histplot(features_df[col],bins=30,kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()"""

#Bivariant Analysis
#------------------------
# Numerical Vs Numerical
# -----------------------
"""def bivariate_num_num(features_df, num_cols):
    #Scatterplots for all pairs
    for i in range(len(num_cols)):
      for j in range(i+1,len(num_cols)):
         plt.figure(figsize=(6,4))
         sns.scatterplot(data=features_df, x=num_cols[i], y=num_cols[j])
         plt.title(f"{num_cols[i]} vs {num_cols[j]}")
         plt.show()

    
#--------------------------
# Numerical Vs Categorical 
# -------------------------
def bivariate_num_cat(features_df, num_cols, cat_cols):
   for num in num_cols:
      for cat in cat_cols:
         # Skip if category has too many unique values
            if features_df[cat].nunique() > 15:
                continue
            plt.figure(figsize=(8,5))
            sns.boxplot(data=features_df, x=cat, y=num)
            plt.xticks(rotation=45)
            plt.title(f"{num} across {cat}")
            plt.show()

#----------------------------
# Categorical Vs Categorical
# ---------------------------
def bivariate_cat_cat(features_df, cat_cols):
   for i in range(len(cat_cols)):
      for j in range(i+1, len(cat_cols)):
         if features_df[cat_cols[i]].nunique() > 10 or features_df[cat_cols[j]].nunique() > 10:
                continue
         crosstab=pd.crosstab(features_df[cat_cols[i]], features_df[cat_cols[j]])

         #Stacked Bar Chart
         crosstab.plot(kind="bar", stacked=True, figsize=(8,5))
         plt.title(f"{cat_cols[i]} vs {cat_cols[j]} (Stacked Bar)")
         plt.ylabel("Count")
         plt.show()

         #Heat Map
         plt.figure(figsize=(6,4))
         sns.heatmap(crosstab, annot=True, fmt="d", cmap="Blues")
         plt.title(f"{cat_cols[i]} Vs {cat_cols[j]} (Heatmap)")
         plt.show()

#-----------------
#Run All Analysis
#-----------------"""

#Identify numeric and categorical columns
num_cols=features_df.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_cols=features_df.select_dtypes(include=["object"]).columns.tolist()

print("Numerical Columns:", num_cols)
print("Categorical Columns:", cat_cols)

"""#Run Analysis
bivariate_num_num(features_df, num_cols)
bivariate_num_cat(features_df, num_cols, cat_cols)
bivariate_cat_cat(features_df, cat_cols)

#-----------------------
# Multivariant Analysis
# ----------------------
#Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(features_df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

#Revenue Vs Numerical Columns
for col in num_cols:
   if col!="ad_revenue_usd":
      plt.figure(figsize=(6,4))
      sns.scatterplot(x=df[col], y=df["ad_revenue_usd"])
      plt.title(f"{col} vs Ad Revenue")
      plt.show()

#Revenue Vs Categorical Columns
for col in cat_cols:
   plt.figure(figsize=(8,4))
   sns.boxplot(x=features_df[col], y=df["ad_revenue_usd"])
   plt.title(f"Ad Revenue by {col}")
   plt.xticks(rotation=45)
   plt.show()

#Outliers Detection
for col in num_cols:
   plt.figure(figsize=(6,4))
   sns.boxplot(x=features_df[col])
   plt.title(f"Boxplot of {col}")
   plt.show()"""

def preprocess_features(features_df):
    process_df=features_df.copy()
#----------------------------
# 1.Handling Missing Values
# ---------------------------
#Numeric columns filled with Mean as very few outliers and data is normally distributed
    for col in num_cols:
        process_df[col]=process_df[col].fillna(process_df[col].mean())
#Categorical columns filled with "Missing" value        
    for col in cat_cols:
        process_df[col]=process_df[col].fillna("Missing")
    print("Missing Values Filled")          
#----------------------------
# Encode Categorical Columns 
# ---------------------------
#Separate Columns byCardinality
    low_card=[col for col in cat_cols if process_df[col].nunique()<=30]
    high_card=[col for col in cat_cols if process_df[col].nunique()>30]

#One-Hot Encoding for low cardinality columns
    process_df=pd.get_dummies(process_df, columns=cat_cols, drop_first=True)
    le_dict={}
    for col in high_card:
        le=LabelEncoder()
        process_df[col]=le.fit_transform(process_df[col].astype(str))
        le_dict[col]=le   
    print("Categorical Columns Encoded")

#----------------------------
# Normalize Numeric Columns               
#----------------------------
    scaler=StandardScaler()
    process_df[num_cols]=scaler.fit_transform(process_df[num_cols])
    print("Numeric Columns Normalized using Standard Scaler")
    return process_df,scaler,le_dict
# Preprocessed Features_df
x_processed,scaler,le_dict=preprocess_features(features_df)

print("Preprocessed dataset shape:", x_processed.shape)
print("Shape of Dataset:", features_df.shape)

x=x_processed
y=df[target]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

print("Train Shape:", x_train.shape)
print("Test Shape:",x_test.shape)

#Define Models
models={"Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "SGD Regressor (Gradient Descent)": SGDRegressor(max_iter=1000, tol=1e-3,random_state=42),
        "SVR": SVR(kernel="linear",C=1.0)}
#Train & Evaluate
results=[]
for name, model in models.items():
    print(f"Training{name}.....")
    if name=="SVR": #train on smaller subset for speed
        x_train_small=x_train[:10000]
        y_train_small=y_train[:10000]
        model.fit(x_train_small,y_train_small)
        y_pred=model.predict(x_test[:10000])
        y_act=y_test[:10000]
    else:
        model.fit(x_train,y_train)
        y_pred=model.predict(x_test)
        y_act=y_test 

    mse=mean_squared_error(y_act,y_pred)
    rmse=np.sqrt(mse)
    mae=mean_absolute_error(y_act,y_pred)
    r2=r2_score(y_act,y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE":rmse,
        "R2 Score":r2})
#Printing Results
results_df=pd.DataFrame(results).sort_values(by="R2 Score", ascending=False)
print("\n Model Comparison: \n", results_df)

#Plot Results (R2 Comparison)
plt.figure(figsize=(8,5))
plt.bar(results_df["Model"],results_df["R2 Score"], color="skyblue")
plt.title("Model Performance (R2 Score)")
plt.ylabel("R2 Score")
plt.xticks(rotation=30)
plt.show()

#Selected Liner Regression model for Streamlit app
model_final=LinearRegression()
model_final.fit(x_train,y_train)

#Scaling Numeric Features
#scaler=StandardScaler()
#x_scaled=scaler.fit_transform(features_df)

#Saving Model and Scaler
joblib.dump(model_final,"linear_regression_model.pkl")
joblib.dump(scaler,"scaler.pkl")
joblib.dump(le_dict,"label_encoders.pkl")

#Saving cleaned dataset(with target for analytics)
processed_target=x_processed.copy()
processed_target[target]=y.values
processed_target.to_csv("cleaned_youtube_dataset.csv",index=False)

print("Training Complete. Saved linear_regression_model.pkl,scaler.pkl, and cleaned_youtube_dataset.csv")


