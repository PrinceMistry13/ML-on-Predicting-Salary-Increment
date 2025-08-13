import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# --- Function to Perform RFE and Train Model ---
@st.cache_data # Cache the result to avoid re-running on every interaction
def process_data(df, n_features_to_select):
    """
    This function performs data preprocessing, RFE, and trains the final model.
    """
    # Drop employee_id if it exists
    if 'employee_id' in df.columns:
        df = df.drop('employee_id', axis=1)

    # Handle missing values
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        elif pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mode()[0])
        else: # Assumes object type for categorical
            df[col] = df[col].fillna(df[col].mode()[0])

    # Encode categorical and boolean features
    df_encoded = df.copy()
    for column in df.select_dtypes(include=['object', 'bool']).columns:
        le = LabelEncoder()
        df_encoded[column] = le.fit_transform(df_encoded[column])
        
    # Define features (X) and target (y)
    X = df_encoded.drop('salary_increment_pct', axis=1)
    y = df_encoded['salary_increment_pct']

    # Initialize model and RFE
    regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    rfe = RFE(estimator=regressor, n_features_to_select=n_features_to_select)
    
    # Fit RFE and transform the data to get the selected features
    X_rfe = rfe.fit_transform(X, y)
    
    # Get the names of the selected columns
    selected_features = X.columns[rfe.support_].tolist()
    
    # Create the feature ranking dataframe
    feature_ranking = pd.DataFrame({
        'Feature': X.columns,
        'Ranking': rfe.ranking_
    }).sort_values(by='Ranking')

    # Train a new model ONLY on the selected features
    final_model = RandomForestRegressor(n_estimators=100, random_state=42)
    final_model.fit(X_rfe, y)
    
    return selected_features, feature_ranking, final_model

# --- Streamlit App ---

st.set_page_config(page_title="Salary Increment Predictor", layout="wide")

# Title
st.title("🚀 Salary Increment Predictor & Feature Selector")
st.write("This app uses RFE to find the best features and then predicts salary increment based on your inputs.")

# --- Sidebar for User Settings ---
with st.sidebar:
    st.header("⚙ Your Settings")
    
    # File Uploader
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        try:
            df = pd.read_csv("MasterSalaryGrowthDataset_WithNulls.csv")
        except FileNotFoundError:
            st.error("Default 'MasterSalaryGrowthDataset_WithNulls.csv' not found. Please upload a file.")
            st.stop()
            
    # Slider for number of features
    num_features = st.slider(
        "1. Select the number of features for the model:",
        min_value=1,
        max_value=len(df.columns)-2,
        value=5,
        step=1
    )
    
    # Analyze button
    analyze_button = st.button("Analyze & Build Model", type="primary")

# --- Main Panel for Displaying Results ---

# Initialize session state to store results
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False

if analyze_button:
    with st.spinner('Performing feature selection and training model...'):
        selected, ranking, model = process_data(df.copy(), num_features)
        st.session_state.selected_features = selected
        st.session_state.feature_ranking = ranking
        st.session_state.model = model
        st.session_state.analysis_done = True
        st.success("Model is ready for predictions!")


# This section runs only after the analysis is done
if st.session_state.analysis_done:
    st.header("Step 2: Feature Analysis Results")
    st.dataframe(st.session_state.feature_ranking, use_container_width=True)
    
    st.header("Step 3: Predict Your Salary Increment")
    st.info(f"The model was trained using these *{len(st.session_state.selected_features)} features*: {', '.join(st.session_state.selected_features)}")
    
    with st.form("prediction_form"):
        st.subheader("Enter values for the selected features:")
        
        # Create a dictionary to hold user inputs dynamically
        user_inputs = {}
        # Create 2 columns for a cleaner layout
        col1, col2 = st.columns(2)
        
        for i, feature in enumerate(st.session_state.selected_features):
            label = feature.replace('_', ' ').title()
            if i % 2 == 0:
                with col1:
                    user_inputs[feature] = st.number_input(label, format="%.2f", key=feature)
            else:
                with col2:
                    user_inputs[feature] = st.number_input(label, format="%.2f", key=feature)
        
        # Prediction button
        predict_button = st.form_submit_button("Predict Increment")

    if predict_button:
        # Create a dataframe from the user's inputs in the correct order
        input_df = pd.DataFrame([user_inputs])
        input_df = input_df[st.session_state.selected_features] 

        # Make prediction
        prediction = st.session_state.model.predict(input_df)

        # Display prediction
        st.subheader("📈 Prediction Result")
        st.metric(label="Predicted Salary Increment", value=f"{prediction[0]:.2f}%")
        st.balloons()
else:
    st.info("Adjust settings in the sidebar and click 'Analyze & Build Model' to get started.")