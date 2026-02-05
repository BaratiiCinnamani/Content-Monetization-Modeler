import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

#Loading model_final, scaler, and dataset
model_final=joblib.load("linear_regression_model.pkl")
scaler=joblib.load("scaler.pkl")
le_dict=joblib.load("label_encoders.pkl")
data=pd.read_csv("cleaned_youtube_dataset.csv")

#Feature Columns (must match training)
feature_cols=[col for col in data.columns if col!="ad_revenue_usd"]

st.title("YouTube Content Monetization Predictor")

#sidebar navigation
page=st.sidebar.radio("Go to:", ["Home","Predict Revenue", "Analytics"])

#Home Page
if page=="Home":
    st.header("Welcome to the Prediction App")
    st.write("This app predicts Ad Revenue for YouTube videos using a Linear Regression Model")
    st.subheader("Sample of cleaned Dataset")
    st.dataframe(data.head())

#Prediction Page
elif page=="Predict Revenue":
    st.header("Predict Ad Revenue")
    st.write("Enter video details to predict **AD REVENUE IN USD**")

    #Take user input
    views=st.number_input("Views",min_value=0, step=1000)
    likes=st.number_input("Likes",min_value=0, step=10)
    comments=st.number_input("Comments",min_value=0, step=5)
    watch_time=st.number_input("Watch Time (minutes)",min_value=0, step=10)
    video_length=st.number_input("Video Length (minutes)",min_value=1, step=1)
    subs=st.number_input("Subscribers",min_value=0, step=10)

    category=st.selectbox("Category",["Education","Gaming","Entertainment","Music","Missing"])
    device=st.selectbox("Device",["Mobile","Desktop","Tablet","TV","Missing"])
    country=st.selectbox("Country",["Australia","Canada","Denmark","India","UK","US"])

    #Process User Input
    #Convert to dataframe
    input_df=pd.DataFrame({
        "views":[views],
        "likes":[likes],
        "comments":[comments],
        "watch_time_minutes":[watch_time],
        "video_length_minutes":[video_length],
        "subscribers":[subs],
        "category":[category],
        "device":[device],
        "country":[country]})
    
    #Apply label encoders to high-cardinality categorical columns
    for col, le in le_dict.items():
        if col in input_df:
            input_df[col]=le.transform(input_df[col].astype(str))

    #Scale user numeric inputs
    num_cols=["views","likes","comments","watch_time_minutes","video_length_minutes","subscribers"]
    input_df[num_cols]=scaler.transform(input_df[num_cols])

    #Align columns to match training features
    #Add missing dummy columns with 0
    trained_columns=model_final.feature_names_in_
    for col in trained_columns:
        if col not in input_df.columns:
            input_df[col]=0
    input_df=input_df[trained_columns]        
    
    if st.button("Predict Revenue"):
        prediction=model_final.predict(input_df)[0]
        st.success(f"Predicted Ad Revenue:  ${prediction:.2f}")

#Analytics Page
elif page=="Analytics":
    st.header("Dataset Analytics")

    #Revenue Distribution
    st.subheader("Ad Revenue Distribution")
    fig, ax=plt.subplots()
    ax.hist(data["ad_revenue_usd"],bins=30, color="skyblue", edgecolor="black")
    st.pyplot(fig)

    #Scatter plot views Vs Revenue if views is present
    if "views" in data.columns:
        st.subheader("Views Vs Revenue")
        fig,ax=plt.subplots()
        ax.scatter(data["views"], data["ad_revenue_usd"], alpha=0.5)
        ax.set_xlabel("Views")
        ax.set_ylabel("Ad Revenue (USD)")
        st.pyplot(fig)

    #Correlation heatmap
    st.subheader("Correlation Heatmap")
    corr=data.corr()
    st.dataframe(corr.style.background_gradient(cmap="coolwarm"))                