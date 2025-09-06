import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Set page configuration
st.set_page_config(
    page_title="Kilifi Crop Yield Predictor",
    page_icon="🌴",
    layout="wide"
)

# App title and description
st.title("🌴 Kilifi County Crop Yield Prediction Model")
st.markdown("""
This application demonstrates a machine learning model that predicts crop yields for smallholder farmers in Kilifi County, Kenya.
The model uses simulated data representing local conditions including soil properties, rainfall, and vegetation indices.
""")

# Sidebar for user input
st.sidebar.header("Model Configuration")
st.sidebar.markdown("Adjust the parameters to configure the machine learning model.")

# Load simulated data
@st.cache_data
def load_data():
    # Create the simulated dataset (same as before)
    np.random.seed(42)
    num_farms = 200
    num_seasons = 5
    
    farm_ids = [f'farm_{i:03d}' for i in range(num_farms)]
    
    farms_data = []
    for fid in farm_ids:
        farms_data.append({
            'farm_id': fid,
            'soil_type': np.random.choice(['clay_loam', 'sandy_loam', 'loam'], p=[0.5, 0.3, 0.2]),
            'avg_soil_ph': np.random.normal(6.0, 0.4),
            'field_size_hectares': np.random.uniform(0.5, 3.0)
        })
    static_df = pd.DataFrame(farms_data)
    
    seasonal_data = []
    for season in range(1, num_seasons+1):
        for farm in static_df.to_dict('records'):
            base_yield = np.random.normal(20, 4)
            
            planting_date = f"202{season}-0{np.random.randint(1,4)}-{np.random.randint(10,28)}"
            total_rainfall_mm = np.random.normal(500, 100)
            avg_ndvi = np.random.normal(0.6, 0.1)
            
            rain_effect = (total_rainfall_mm - 500) / 500 * 5
            ndvi_effect = (avg_ndvi - 0.6) / 0.1 * 3
            
            soil_effect = 0
            if farm['soil_type'] == 'sandy_loam':
                soil_effect = (total_rainfall_mm - 550) / 550 * (-2)
            
            predicted_yield = base_yield + rain_effect + ndvi_effect + soil_effect + np.random.normal(0, 2)
            predicted_yield = max(5, predicted_yield)
            
            # Add traditional knowledge feature (simulated)
            bird_migration_obs = np.random.choice(['early', 'normal', 'late'], p=[0.2, 0.6, 0.2])
            
            seasonal_data.append({
                'farm_id': farm['farm_id'],
                'season': season,
                'planting_date': planting_date,
                'total_rainfall_mm': total_rainfall_mm,
                'avg_ndvi': avg_ndvi,
                'bird_migration': bird_migration_obs,
                'predicted_yield_bags_per_hectare': np.round(predicted_yield, 2)
            })
    
    seasonal_df = pd.DataFrame(seasonal_data)
    full_df = pd.merge(static_df, seasonal_df, on='farm_id')
    
    return full_df

data = load_data()

# Display the dataset
if st.checkbox("Show raw data"):
    st.subheader("Simulated Farm Data")
    st.dataframe(data)

# Data overview
st.subheader("Data Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Number of Farms", data['farm_id'].nunique())
col2.metric("Number of Seasons", data['season'].nunique())
col3.metric("Average Yield (bags/hectare)", round(data['predicted_yield_bags_per_hectare'].mean(), 2))

# Visualization
st.subheader("Data Distribution")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Yield distribution
axes[0, 0].hist(data['predicted_yield_bags_per_hectare'], bins=20, color='green', alpha=0.7)
axes[0, 0].set_xlabel('Yield (bags/hectare)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Yield Distribution')

# Soil type distribution
soil_counts = data['soil_type'].value_counts()
axes[0, 1].bar(soil_counts.index, soil_counts.values, color=['brown', 'tan', 'beige'])
axes[0, 1].set_xlabel('Soil Type')
axes[0, 1].set_ylabel('Count')
axes[0, 1].set_title('Soil Type Distribution')

# Rainfall vs Yield
axes[1, 0].scatter(data['total_rainfall_mm'], data['predicted_yield_bags_per_hectare'], alpha=0.5)
axes[1, 0].set_xlabel('Rainfall (mm)')
axes[1, 0].set_ylabel('Yield (bags/hectare)')
axes[1, 0].set_title('Rainfall vs Yield')

# NDVI vs Yield
axes[1, 1].scatter(data['avg_ndvi'], data['predicted_yield_bags_per_hectare'], alpha=0.5, color='green')
axes[1, 1].set_xlabel('NDVI')
axes[1, 1].set_ylabel('Yield (bags/hectare)')
axes[1, 1].set_title('NDVI vs Yield')

plt.tight_layout()
st.pyplot(fig)

# Model building
st.subheader("Machine Learning Model")

# Model parameters in sidebar
n_estimators = st.sidebar.slider("Number of trees", 10, 200, 100)
test_size = st.sidebar.slider("Test set size", 0.1, 0.5, 0.2)
random_state = st.sidebar.slider("Random state", 0, 100, 42)

# Prepare features and target
features = ['soil_type', 'avg_soil_ph', 'field_size_hectares', 
            'total_rainfall_mm', 'avg_ndvi', 'bird_migration']
X = data[features]
y = data['predicted_yield_bags_per_hectare']

# Preprocessing
categorical_features = ['soil_type', 'bird_migration']
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', categorical_transformer, categorical_features)
    ], 
    remainder='passthrough'
)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

# Create and train the model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=n_estimators, 
        random_state=random_state
    ))
])

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Model evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.markdown(f"""
**Model Performance:**
- Mean Absolute Error: **{mae:.2f}** bags/hectare
- R² Score: **{r2:.3f}**
""")

# Feature importance
feature_names = (list(model.named_steps['preprocessor']
                  .named_transformers_['cat']
                  .get_feature_names_out(categorical_features)) + 
                 [f for f in features if f not in categorical_features])

importances = model.named_steps['regressor'].feature_importances_
indices = np.argsort(importances)[::-1]

st.subheader("Feature Importance")
fig2, ax = plt.subplots(figsize=(10, 6))
ax.barh(range(len(indices)), importances[indices], align='center')
ax.set_yticks(range(len(indices)))
ax.set_yticklabels([feature_names[i] for i in indices])
ax.set_xlabel('Relative Importance')
ax.set_title('Feature Importance in Yield Prediction')
plt.tight_layout()
st.pyplot(fig2)

# Prediction interface
st.subheader("Yield Prediction")

with st.form("prediction_form"):
    st.markdown("Enter farm characteristics to predict yield:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        soil_type = st.selectbox("Soil Type", options=['clay_loam', 'sandy_loam', 'loam'])
        soil_ph = st.slider("Soil pH", min_value=4.0, max_value=8.0, value=6.0, step=0.1)
        field_size = st.slider("Field Size (hectares)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    
    with col2:
        rainfall = st.slider("Rainfall (mm)", min_value=300.0, max_value=800.0, value=500.0, step=10.0)
        ndvi = st.slider("NDVI", min_value=0.3, max_value=0.9, value=0.6, step=0.05)
        bird_migration = st.selectbox("Bird Migration Observation", 
                                     options=['early', 'normal', 'late'])
    
    submitted = st.form_submit_button("Predict Yield")
    
    if submitted:
        input_data = pd.DataFrame({
            'soil_type': [soil_type],
            'avg_soil_ph': [soil_ph],
            'field_size_hectares': [field_size],
            'total_rainfall_mm': [rainfall],
            'avg_ndvi': [ndvi],
            'bird_migration': [bird_migration]
        })
        
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Yield: {prediction:.2f} bags per hectare")

# Additional information
st.subheader("About This Model")
st.markdown("""
This model demonstrates how machine learning can be applied to agricultural challenges in Kilifi County:

1. **Simulated Data**: The dataset represents typical farming conditions in Kilifi, including soil types, rainfall patterns, and vegetation indices.

2. **Traditional Knowledge**: The model incorporates observations of bird migration patterns, which local farmers often use to predict seasonal conditions.

3. **Practical Application**: Farmers and agricultural officers could use such a model to:
   - Predict yields for better planning
   - Understand which factors most influence crop productivity
   - Make informed decisions about planting and resource allocation

*Note: This is a demonstration with simulated data. A production model would require real data collected from farms across Kilifi County.*
""")

# Footer
st.markdown("---")
st.markdown("*Developed for Kilifi County Agricultural Development*")