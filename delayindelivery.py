import streamlit as st
import joblib
import pandas as pd
import numpy as np

# --- Configuration ---
# Update these paths if your files are named differently or located elsewhere
MODEL_PATH = 'best_model (2).pkl'
SCALER_PATH = 'scaler (1).pkl'

# --- Load Model and Scaler ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        st.error(f"File not found. Please ensure '{MODEL_PATH}' and '{SCALER_PATH}' are in the same directory.")
        return None, None
    except Exception as e:
        st.error(f"An error occurred loading the model/scaler: {e}")
        return None, None

model, scaler = load_assets()

# --- Main App ---
def main():
    st.title("🚚 Delivery Delay Prediction App")
    st.markdown("Enter the delivery details below to predict if there will be a delay.")

    if model is not None and scaler is not None:
        
        # Create a form for user input
        with st.form("prediction_form"):
            st.subheader("Delivery Details")
            
            # Layout with columns for better presentation
            col1, col2 = st.columns(2)
            
            with col1:
                # Numerical Features
                delivery_distance = st.number_input("Delivery Distance (km)", min_value=0.0, value=25.0)
                driver_experience = st.number_input("Driver Experience (years)", min_value=0.0, value=10.0, step=1.0)
                num_stops = st.number_input("Number of Stops", min_value=0, value=5, step=1)
                vehicle_age = st.number_input("Vehicle Age (years)", min_value=0.0, value=5.0, step=1.0)
                package_weight = st.number_input("Package Weight (kg)", min_value=0.0, value=25.0)
                
            with col2:
                # More Numerical Features
                fuel_efficiency = st.number_input("Fuel Efficiency", min_value=0.0, value=12.0)
                warehouse_time = st.number_input("Warehouse Processing Time (mins)", min_value=0.0, value=60.0)
                
                # Features that were likely encoded (based on scaler inspection)
                # Note: Since we don't have the encoder, we accept numeric scores/codes.
                traffic_congestion = st.number_input("Traffic Congestion Score", min_value=0, value=3, help="Enter the numeric code for traffic congestion")
                weather_condition = st.number_input("Weather Condition Code", min_value=0, value=2, help="Enter the numeric code for weather")
                delivery_slot = st.number_input("Delivery Slot Code", min_value=0, value=2, help="Enter the numeric code for the time slot")
                road_condition = st.number_input("Road Condition Score", min_value=0, value=3, help="Enter the numeric score for road condition")

            # Submit button
            submit_button = st.form_submit_button("Predict Delay")

        if submit_button:
            # 1. Prepare input data in the exact order the scaler expects
            # The order from the scaler file is:
            # ['Delivery_Distance', 'Traffic_Congestion', 'Weather_Condition', 'Delivery_Slot', 
            #  'Driver_Experience', 'Num_Stops', 'Vehicle_Age', 'Road_Condition_Score', 
            #  'Package_Weight', 'Fuel_Efficiency', 'Warehouse_Processing_Time']
            
            input_data = pd.DataFrame([{
                'Delivery_Distance': delivery_distance,
                'Traffic_Congestion': traffic_congestion,
                'Weather_Condition': weather_condition,
                'Delivery_Slot': delivery_slot,
                'Driver_Experience': driver_experience,
                'Num_Stops': num_stops,
                'Vehicle_Age': vehicle_age,
                'Road_Condition_Score': road_condition,
                'Package_Weight': package_weight,
                'Fuel_Efficiency': fuel_efficiency,
                'Warehouse_Processing_Time': warehouse_time
            }])

            try:
                # 2. Scale the data
                scaled_input = scaler.transform(input_data)
                
                # 3. Make Prediction
                prediction = model.predict(scaled_input)[0]
                prediction_prob = model.predict_proba(scaled_input)[0]

                # 4. Display Result
                st.markdown("---")
                st.subheader("Prediction Result")
                
                if prediction == 1:
                    st.error(f"⚠️ **Delivery Delay Predicted** (Class 1)")
                    st.write(f"Confidence: {prediction_prob[1]*100:.2f}%")
                else:
                    st.success(f"✅ **No Delivery Delay** (Class 0)")
                    st.write(f"Confidence: {prediction_prob[0]*100:.2f}%")
            
            except Exception as e:
                st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()