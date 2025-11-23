import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import requests
import json
import streamlit as st
from PIL import Image
import io
import google.generativeai as genai
import os
from dotenv import load_dotenv




# Load environment variables (for API key)
load_dotenv()

# Part 1: Crop Recommendation Model
def build_crop_recommendation_model(crop_data_path):
    # [unchanged code]
    # Load crop recommendation dataset
    crop_data = pd.read_csv(crop_data_path)
    print("Crop data shape:", crop_data.shape)
    print("\nCrop data info:")
    print(crop_data.info())
    print("\nSample crop data:")
    print(crop_data.head())

    # Feature and target separation
    X_crop = crop_data[['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH_Value', 'Rainfall']]
    y_crop = crop_data['Crop']

    # Split the data
    X_crop_train, X_crop_test, y_crop_train, y_crop_test = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42)

    # Standardize features
    crop_scaler = StandardScaler()
    X_crop_train_scaled = crop_scaler.fit_transform(X_crop_train)
    X_crop_test_scaled = crop_scaler.transform(X_crop_test)

    # Train Random Forest for crop recommendation
    crop_rf = RandomForestClassifier(random_state=42)

    # Hyperparameter tuning
    crop_param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 20, 30],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    crop_grid_search = GridSearchCV(
        estimator=crop_rf,
        param_grid=crop_param_grid,
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    crop_grid_search.fit(X_crop_train_scaled, y_crop_train)

    # Best model from grid search
    best_crop_model = crop_grid_search.best_estimator_
    print("\nBest crop model parameters:", crop_grid_search.best_params_)

    # Evaluate model
    y_crop_pred = best_crop_model.predict(X_crop_test_scaled)
    crop_accuracy = accuracy_score(y_crop_test, y_crop_pred)
    print(f"\nCrop prediction accuracy: {crop_accuracy:.4f}")

    print("\nCrop Classification Report:")
    print(classification_report(y_crop_test, y_crop_pred))

    # Feature importance
    crop_feature_importance = pd.DataFrame(
        {'feature': X_crop.columns,
         'importance': best_crop_model.feature_importances_}
    ).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=crop_feature_importance)
    plt.title('Crop Prediction: Feature Importance')
    plt.tight_layout()
    plt.savefig('crop_feature_importance.png')

    return best_crop_model, crop_scaler, X_crop.columns

# Part 2: Fertilizer Recommendation Model
def build_fertilizer_recommendation_model(fertilizer_data_path):
    """
    Build a fertilizer recommendation model using manual label encoding.
    """
    # Load the data
    data = pd.read_csv(fertilizer_data_path)
    
    # Manual Label Encoding for categorical variables
    soil_dict = {'Sandy': 0, 'Loamy': 1, 'Black': 2, 'Red': 3, 'Clayey': 4}
    crop_dict = {
        'Sugarcane': 0, 'Cotton': 1, 'Millets': 2, 'Paddy': 3,
        'Pulses': 4, 'Barley': 5, 'Oil seeds': 6, 'Wheat': 7,
        'Tobacco': 8, 'Ground Nuts': 9, 'Maize': 10
    }
    fertilizer_dict = {
        'Urea': 0, 'DAP': 1, '14-35-14': 2, '28-28': 3,
        '17-17-17': 4, '20-20': 5, '10-26-26': 6
    }
    
    # Apply manual encoding
    data['Soil Type_encoded'] = data['Soil Type'].map(soil_dict)
    data['Crop Type_encoded'] = data['Crop Type'].map(crop_dict)
    data['Fertilizer Name_encoded'] = data['Fertilizer Name'].map(fertilizer_dict)
    
    # Create feature matrix
    X = data[['Temparature', 'Humidity ', 'Moisture', 'Soil Type_encoded', 
              'Crop Type_encoded', 'Nitrogen', 'Potassium', 'Phosphorous']]
    y = data['Fertilizer Name_encoded']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a Random Forest model
    model = RandomForestClassifier(n_estimators=100, criterion='gini', random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nFertilizer prediction accuracy: {accuracy:.4f}")
    
    print("\nFertilizer Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame(
        {'feature': X.columns,
         'importance': model.feature_importances_}
    ).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title('Fertilizer Prediction: Feature Importance')
    plt.tight_layout()
    plt.savefig('fertilizer_feature_importance.png')
    
    # Store the dictionaries for later use in prediction
    label_encoders = {
        'Soil Type': soil_dict,
        'Crop Type': crop_dict,
        'Fertilizer Name': {v: k for k, v in fertilizer_dict.items()}  # Reverse mapping for prediction
    }
    
    # No need for scaler as we're using the raw values
    return model, None, label_encoders, X.columns, []

# Part 3: Gemini LLM Integration (replacing the mock LLM)
def initialize_gemini():
    """
    Initialize the Gemini API client
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-2.5-flash')

def get_llm_insights(crop_data, fertilizer_data, crop_predictions, fertilizer_predictions):
    """
    Send data and predictions to Gemini API to get farm management insights.
    """
    try:
        model = initialize_gemini()

        # Create prompt for Gemini
        prompt = f"""
        Based on soil and environmental analysis for a farm with the following characteristics:

        ENVIRONMENTAL CONDITIONS:
        - Temperature: {crop_data['Temperature']}°C
        - Humidity: {crop_data['Humidity']}%
        - Rainfall: {crop_data['Rainfall']} mm
        - Soil pH: {crop_data['pH_Value']}
        - Soil Moisture: {fertilizer_data.get('Moisture', 'N/A')}%

        SOIL NUTRIENT LEVELS:
        - Nitrogen: {crop_data['Nitrogen']} kg/ha
        - Phosphorus: {crop_data['Phosphorus']} kg/ha
        - Potassium: {crop_data['Potassium']} kg/ha

        CROP RECOMMENDATION:
        - Top recommended crop: {crop_predictions[0][0]} (confidence: {crop_predictions[0][1]:.2f})
        - Second choice: {crop_predictions[1][0]} (confidence: {crop_predictions[1][1]:.2f})
        - Third choice: {crop_predictions[2][0]} (confidence: {crop_predictions[2][1]:.2f})

        FERTILIZER RECOMMENDATION:
        - Top recommended fertilizer: {fertilizer_predictions[0][0]} (confidence: {fertilizer_predictions[0][1]:.2f})
        - Second choice: {fertilizer_predictions[1][0]} (confidence: {fertilizer_predictions[1][1]:.2f})
        - Third choice: {fertilizer_predictions[2][0]} (confidence: {fertilizer_predictions[2][1]:.2f})

        ADDITIONAL CONTEXT:
        - Soil Type: {fertilizer_data.get('Soil Type', 'N/A')}

        Please provide comprehensive farming advice in Markdown format including:
        1. Detailed explanation of why these crops are suitable for these conditions
        2. Best practices for applying the recommended fertilizer ( dont mention about the low confidence )

        Format your response as a well-structured agricultural advisory report with headings and bullet points.
        """

        # Make request to Gemini API
        response = model.generate_content(prompt)

        # Get the response text
        if hasattr(response, 'text'):
            return response.text
        elif response.parts and hasattr(response.parts[0], 'text'):
            return response.parts[0].text
        else:
            return "Could not retrieve text from Gemini response."

    except Exception as e:
        st.error(f"Error connecting to Gemini API: {str(e)}")

        # Fallback response in case of API failure
        fallback_response = f"""
        # Agricultural Advisory Report - Fallback Mode

        *Note: This is a fallback response as we couldn't connect to the Gemini API.*

        ## Crop Recommendation Summary

        The model recommends **{crop_predictions[0][0]}** as your primary crop based on your soil and environmental conditions.

        ## Fertilizer Recommendation

        **{fertilizer_predictions[0][0]}** appears to be the most suitable fertilizer for your needs.

        ## Basic Farming Guidelines

        - Ensure proper irrigation based on your rainfall data ({crop_data['Rainfall']} mm)
        - Monitor soil pH regularly (currently {crop_data['pH_Value']})
        - Apply fertilizers according to manufacturer recommendations

        *For more detailed insights, please try again when the API connection is restored.*
        """
        return fallback_response

# Part 4: Prediction Functions (unchanged)
def predict_crop(model, scaler, features, n_recommendations=3):
    """
    Predict the best crop based on soil and environmental conditions.
    """
    # Scale the input features
    features_scaled = scaler.transform([features])

    # Get probability predictions
    crop_probs = model.predict_proba(features_scaled)[0]

    # Get top recommendations
    top_crops = [(crop, prob) for crop, prob in zip(model.classes_, crop_probs)]
    top_crops.sort(key=lambda x: x[1], reverse=True)

    return top_crops[:n_recommendations]

def predict_fertilizer(model, scaler, label_encoders, features, n_recommendations=3):
    """
    Predict the best fertilizer based on soil, crop, and environmental conditions.
    """
    # Get the dictionaries for encoding
    soil_dict = label_encoders['Soil Type']
    crop_dict = label_encoders['Crop Type']
    
    # Encode categorical variables
    soil_encoded = soil_dict.get(features['soil_type'], 0)  # Default to 0 if not found
    crop_encoded = crop_dict.get(features['crop_type'], 0)  # Default to 0 if not found
    
    # Create feature array
    feature_list = [
        features['temperature'],
        features['humidity'],
        features['moisture'],
        soil_encoded,
        crop_encoded,
        features['nitrogen'],
        features['potassium'],
        features['phosphorous']
    ]
    
    # Convert to numpy array for prediction
    input_data = np.array([feature_list])
    
    # Get probability predictions
    fertilizer_probs = model.predict_proba(input_data)[0]
    
    # Get top recommendations
    fertilizer_dict = label_encoders['Fertilizer Name']  # This is the reverse mapping
    top_fertilizers = [(fertilizer_dict[i], prob) for i, prob in enumerate(fertilizer_probs)]
    top_fertilizers.sort(key=lambda x: x[1], reverse=True)
    
    return top_fertilizers[:n_recommendations]

# Part 5: Main Application
def main():
    """
    Main function to build models and save for deployment.
    """
    # Paths to datasets
    crop_data_path = 'crop_data.csv'
    fertilizer_data_path = 'fertilizer_data.csv'

    # Build and save crop recommendation model
    print("Building crop recommendation model...")
    crop_model, crop_scaler, crop_features = build_crop_recommendation_model(crop_data_path)

    # Build and save fertilizer recommendation model with manual label encoding
    print("\nBuilding fertilizer recommendation model with manual label encoding...")
    fert_model, fert_scaler, label_encoders, fert_features, _ = build_fertilizer_recommendation_model(fertilizer_data_path)

    # Save models and encoders for later use
    with open('crop_model.pkl', 'wb') as f:
        pickle.dump((crop_model, crop_scaler, crop_features), f)

    with open('fertilizer_model.pkl', 'wb') as f:
        pickle.dump((fert_model, fert_scaler, label_encoders, fert_features), f)

    print("\nModels built and saved successfully!")

# Part 6: Streamlit Web Application (updated with API key input)
def create_streamlit_app():
    """
    Create a Streamlit web application for the integrated agricultural advisor.
    """
    st.set_page_config(page_title="Smart Farm Advisor", layout="wide")

    # Add custom CSS
    st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .harvest-header {
        color: #2e7d32;
        font-size: 3em;
        font-weight: bold;
        margin-bottom: 0.5em;
        text.align: center;
    }
    .section-header {
        color: #1b5e20;
        font-size: 1.5em;
        font-weight: bold;
        margin: 1em 0;
        padding-left: 0.5em;
        border-left: 4px solid #2e7d32;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<div class="harvest-header">Smart Farm Advisor</div>', unsafe_allow_html=True)
    st.markdown("Use machine learning and AI for optimal crop selection and fertilizer recommendations.")

    # API Key Input (with session state to persist)
    if 'api_key_saved' not in st.session_state:
        st.session_state.api_key_saved = False

    if not st.session_state.api_key_saved:
        with st.expander("API Configuration", expanded=True):
            st.info("To use AI-powered insights, you need to provide a Google Gemini API key.")
            api_key = st.text_input("Enter your Gemini API Key:", type="password")
            if st.button("Save API Key"):
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                    st.session_state.api_key_saved = True
                    st.success("API key saved successfully!")
                else:
                    st.error("Please enter a valid API key.")

    # Load models
    try:
        with open('crop_model.pkl', 'rb') as f:
            crop_model, crop_scaler, crop_features = pickle.load(f)

        with open('fertilizer_model.pkl', 'rb') as f:
            fert_model, fert_scaler, label_encoders, fert_features = pickle.load(f)
    except FileNotFoundError:
        st.error("Model files not found. Please run the model training (uncomment and run the `main()` function) first")
        return

    # Create a tab layout
    tab1, tab2, tab3 = st.tabs(["Field Inputs", "Recommendations", "Knowledge Base"])
    
    # Store user inputs in session state
    if 'soil_type' not in st.session_state:
        st.session_state.soil_type = "Loamy"
    if 'crop_predictions' not in st.session_state:
        st.session_state.crop_predictions = None
    if 'fertilizer_predictions' not in st.session_state:
        st.session_state.fertilizer_predictions = None
    if 'llm_insights' not in st.session_state:
        st.session_state.llm_insights = None
    
    with tab1:
        st.markdown('<div class="section-header">Soil and Environmental Parameters</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            nitrogen = st.slider("Nitrogen (kg/ha)", 0, 140, 40)
            phosphorus = st.slider("Phosphorus (kg/ha)", 0, 140, 40)
            potassium = st.slider("Potassium (kg/ha)", 0, 200, 40)
            temperature = st.slider("Temperature (°C)", 10.0, 40.0, 25.0)
        
        with col2:
            humidity = st.slider("Humidity (%)", 20.0, 100.0, 60.0)
            ph_value = st.slider("pH Value", 4.0, 9.0, 6.5, 0.1)
            rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 100.0)
            moisture = st.slider("Soil Moisture (%)", 20.0, 70.0, 40.0)
        
        st.markdown('<div class="section-header">Farm Details</div>', unsafe_allow_html=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            # Get available options from the label encoders
            soil_options = list(label_encoders['Soil Type'].keys())
            soil_type = st.selectbox("Soil Type", soil_options, index=soil_options.index(st.session_state.soil_type) if st.session_state.soil_type in soil_options else 0)
            st.session_state.soil_type = soil_type
            
            farm_size = st.number_input("Farm Size (acres)", min_value=0.1, max_value=1000.0, value=10.0, step=0.5)
            
        with col4:
            region = st.selectbox("Farming Region", ["North", "South", "East", "West", "Central"])
            farming_experience = st.slider("Farming Experience (years)", 0, 50, 5)
        
        generate_button = st.button("Generate Recommendations", type="primary")
        
        if generate_button:
            if not st.session_state.api_key_saved:
                st.warning("Please set your Gemini API key to get AI-powered insights.")
                
            # Make crop prediction
            crop_input = [nitrogen, phosphorus, potassium, temperature, humidity, ph_value, rainfall]
            crop_recommendations = predict_crop(crop_model, crop_scaler, crop_input)
            st.session_state.crop_predictions = crop_recommendations
            
            # Use the top recommended crop for fertilizer prediction
            recommended_crop = crop_recommendations[0][0]
            
            # Make fertilizer prediction
            fertilizer_input = {
                'soil_type': soil_type,
                'crop_type': recommended_crop if recommended_crop in label_encoders['Crop Type'].keys() else list(label_encoders['Crop Type'].keys())[0],
                'temperature': temperature,
                'humidity': humidity,
                'moisture': moisture,
                'nitrogen': nitrogen,
                'potassium': potassium,
                'phosphorous': phosphorus
            }
        
            
            fertilizer_recommendations = predict_fertilizer(
                fert_model, fert_scaler, label_encoders, fertilizer_input
            )
            st.session_state.fertilizer_predictions = fertilizer_recommendations
            
            # Only call Gemini API if API key is set
            if st.session_state.api_key_saved:
                with st.spinner("Generating AI insights with Gemini..."):
                    combined_data = {
                        'Temperature': temperature,
                        'Humidity': humidity,
                        'pH_Value': ph_value,
                        'Rainfall': rainfall,
                        'Nitrogen': nitrogen,
                        'Phosphorus': phosphorus,
                        'Potassium': potassium,
                        'Moisture': moisture
                    }
                    
                    llm_insights = get_llm_insights(
                        combined_data, 
                        {'Moisture': moisture, 'Soil Type': soil_type}, 
                        crop_recommendations, 
                        fertilizer_recommendations
                    )
                    st.session_state.llm_insights = llm_insights
                    st.success("AI insights generated successfully!")
            

    
    with tab2:
        if st.session_state.crop_predictions and st.session_state.fertilizer_predictions:
            st.markdown('<div class="section-header">AI-Powered Farming Recommendations</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Recommended Crops")
                for i, (crop, prob) in enumerate(st.session_state.crop_predictions):
                    if i == 0:
                        st.markdown(f"**🏆 {crop}** - {prob:.2%} confidence")
                    else:
                        st.markdown(f"**{i+1}. {crop}** - {prob:.2%} confidence")
                
            with col2:
                st.subheader("Recommended Fertilizers")
                for i, (fertilizer, prob) in enumerate(st.session_state.fertilizer_predictions):
                    if i == 0:
                        st.markdown(f"**🏆 {fertilizer}** - {prob:.2%} confidence")
                    else:
                        st.markdown(f"**{i+1}. {fertilizer}** - {prob:.2%} confidence")
                
            
            st.markdown('<div class="section-header">Intelligent Farming Insights from Gemini AI</div>', unsafe_allow_html=True)
            
            if st.session_state.llm_insights:
                st.markdown(st.session_state.llm_insights)
            else:
                if not st.session_state.api_key_saved:
                    st.info("Set your Gemini API key in the Field Inputs tab to get AI-powered insights.")
                else:
                    st.info("Generate recommendations to see AI-powered insights.")
            
            # Economic analysis section
            st.markdown('<div class="section-header">Economic Analysis</div>', unsafe_allow_html=True)
            
            # Mock data for economic analysis
            recommended_crop = st.session_state.crop_predictions[0][0]
            
            # Simplified economic calculation
            expected_yield = {"Rice": 4.5, "Wheat": 3.8, "Maize": 6.0, "Sugarcane": 70, "Cotton": 2.5}.get(recommended_crop, 4.0)
            market_price = {"Rice": 18, "Wheat": 20, "Maize": 15, "Sugarcane": 3, "Cotton": 60}.get(recommended_crop, 20)
            
            # Display economic analysis
            col_econ1, col_econ2, col_econ3, col_econ4 = st.columns(4)
            with col_econ1:
                st.metric("Expected Yield (tons/acre)", f"{expected_yield:.1f}")
            with col_econ2:
                st.metric("Market Price ($/kg)", f"{market_price:.2f}")
            with col_econ3:
                st.metric("Estimated Revenue ($/acre)", f"{expected_yield * 1000 * market_price:.2f}")
            with col_econ4:
                st.metric("ROI", f"{random.randint(115, 160)}%")
    
    with tab3:
        st.markdown('<div class="section-header">Agricultural Knowledge Base</div>', unsafe_allow_html=True)
        
        # Create expandable sections for different topics
        with st.expander("Crop Rotation Best Practices"):
            st.markdown("""
            Crop rotation is essential for maintaining soil health and reducing pest pressures. Here are some best practices:
            
            - Rotate between different plant families
            - Include cover crops in your rotation
            - Consider a minimum 3-year rotation for most crops
            - Alternate between deep and shallow rooted crops
            - Include nitrogen-fixing legumes in your rotation
            """)
            
        with st.expander("Sustainable Fertilizer Application"):
            st.markdown("""
            For sustainable fertilizer application:
            
            1. Test your soil before applying fertilizers
            2. Apply fertilizers based on specific crop needs
            3. Use split applications to reduce runoff
            4. Consider slow-release formulations
            5. Incorporate organic matter to improve nutrient retention
            """)
            
        with st.expander("Water Management Techniques"):
            st.markdown("""
            Effective water management is crucial for crop success:
            
            - Implement drip irrigation where possible
            - Schedule irrigation based on crop water needs and soil moisture
            - Consider deficit irrigation during non-critical growth stages
            - Use mulch to reduce evaporation
            - Harvest rainwater when possible
            """)
            
        with st.expander("Pest and Disease Management"):
            st.markdown("""
            Integrated Pest Management (IPM) principles:
            
            - Monitor fields regularly for early detection
            - Use resistant varieties when available
            - Maintain beneficial insect habitats
            - Apply targeted treatments only when necessary
            - Rotate pesticides to prevent resistance
            """)
                
        st.markdown('<div class="section-header">Model Information</div>', unsafe_allow_html=True)
        
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.subheader("Crop Prediction Model")
            try:
                st.image("crop_feature_importance.png", use_container_width=True)
                st.caption("Relative importance of different factors in crop prediction")
            except:
                st.info("Feature importance visualization not available. Run model training first.")
            
        with col_info2:
            st.subheader("Fertilizer Prediction Model")
            try:
                st.image("fertilizer_feature_importance.png", use_container_width=True)
                st.caption("Relative importance of different factors in fertilizer prediction")
            except:
                st.info("Feature importance visualization not available. Run model training first.")
                
        # Add information about the Gemini integration
        st.markdown('<div class="section-header">About Gemini AI Integration</div>', unsafe_allow_html=True)
        st.markdown("""
        This application integrates with Google's Gemini AI to provide advanced agricultural insights:
        
        - **Real-time Analysis**: Gemini analyzes your soil data and crop predictions to generate custom farming advice
        - **Expert Recommendations**: Get detailed guidance on farming practices tailored to your specific conditions
        - **Sustainable Practices**: Receive suggestions for environmentally-friendly approaches to maximize yield while preserving soil health
        
        To use these features, you need to provide a Google Gemini API key in the Field Inputs tab.
        """)

if __name__ == "__main__":
    import random  # For mock data in the Streamlit app
    
    # Uncomment to train models (only needed once)
    main()
    
    # Create and run the Streamlit app
    create_streamlit_app()