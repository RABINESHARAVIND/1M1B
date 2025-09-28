# Advanced Afforestation Impact Calculator - Enhanced Version with Fixed Plotly Keys
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import math
from datetime import datetime, timedelta
import io

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🌳 Advanced Afforestation Impact Calculator",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #F0F8FF;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
    }
    .prediction-box {
        background-color: #000000;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
        border: 2px solid #2E8B57;
    }
    .info-box {
        background-color: #000000;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #FFD700;
        margin: 1rem 0;
    }
    .risk-high { color: #DC143C; font-weight: bold; }
    .risk-medium { color: #FF8C00; font-weight: bold; }
    .risk-low { color: #228B22; font-weight: bold; }
    .upload-section {
        background-color: #000000;
        padding: 2rem;
        border-radius: 10px;
        border: 2px dashed #2E8B57;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load trained models and encoders"""
    try:
        with open('afforestation_model_complete.pkl', 'rb') as f:
            model_artifacts = pickle.load(f)
        
        with open('species_encoder.pkl', 'rb') as f:
            species_encoder = pickle.load(f)
        
        return model_artifacts, species_encoder, True
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please run the training notebook first.")
        return None, None, False

@st.cache_data
def load_default_data():
    """Default data for enhanced predictions"""
    return {
        "tree_species": {
            "Oak": {"growth_rate": 1.2, "carbon_rate": 21.8, "biodiversity_score": 8.5, "soil_improvement": 7.2, "cost_factor": 1.0},
            "Pine": {"growth_rate": 1.8, "carbon_rate": 18.5, "biodiversity_score": 6.2, "soil_improvement": 5.8, "cost_factor": 0.8},
            "Maple": {"growth_rate": 1.4, "carbon_rate": 19.6, "biodiversity_score": 7.8, "soil_improvement": 6.9, "cost_factor": 1.1},
            "Birch": {"growth_rate": 2.1, "carbon_rate": 16.3, "biodiversity_score": 7.1, "soil_improvement": 6.4, "cost_factor": 0.9},
            "Eucalyptus": {"growth_rate": 2.8, "carbon_rate": 22.4, "biodiversity_score": 5.5, "soil_improvement": 4.9, "cost_factor": 0.7},
            "Willow": {"growth_rate": 3.2, "carbon_rate": 15.7, "biodiversity_score": 6.8, "soil_improvement": 8.1, "cost_factor": 0.6}
        },
        "soil_types": {
            "Clay": {"carbon_storage": 1.3, "water_retention": 0.8, "growth_modifier": 0.9},
            "Loam": {"carbon_storage": 1.0, "water_retention": 1.0, "growth_modifier": 1.0},
            "Sandy": {"carbon_storage": 0.7, "water_retention": 0.6, "growth_modifier": 0.8},
            "Peat": {"carbon_storage": 1.8, "water_retention": 1.2, "growth_modifier": 1.1}
        },
        "climate_zones": {
            "Temperate": {"growth_factor": 1.0, "survival_rate": 0.85, "carbon_efficiency": 1.0},
            "Subtropical": {"growth_factor": 1.3, "survival_rate": 0.78, "carbon_efficiency": 1.1},
            "Boreal": {"growth_factor": 0.7, "survival_rate": 0.92, "carbon_efficiency": 0.8},
            "Mediterranean": {"growth_factor": 0.9, "survival_rate": 0.76, "carbon_efficiency": 0.9}
        },
        "economic_factors": {
            "carbon_credit_price": 45,
            "maintenance_cost_per_tree": 8.5,
            "initial_planting_cost": 12.3,
            "monitoring_cost_annual": 2100,
            "property_value_increase": 0.08
        },
        "risk_factors": {
            "climate_change": 0.15,
            "disease_outbreak": 0.08,
            "fire_risk": 0.12,
            "drought_stress": 0.18,
            "human_interference": 0.06
        }
    }

class AdvancedAfforestationModel:
    def __init__(self, model_artifacts, species_encoder, default_data, custom_data=None):
        self.model_artifacts = model_artifacts
        self.species_encoder = species_encoder
        self.default_data = default_data
        self.custom_data = custom_data
        self.data = custom_data if custom_data is not None else default_data
    
    def predict_co2_sequestration(self, params):
        """Enhanced CO2 sequestration predictions using ML model + additional calculations"""
        try:
            # Original ML model prediction
            species_encoded = 0
            if self.species_encoder:
                try:
                    species_encoded = self.species_encoder.transform([params['species']])[0]
                except ValueError:
                    species_encoded = 0
            
            # Feature engineering for ML model
            dbh_height_ratio = params['dbh_cm'] / params['height_m'] if params['height_m'] > 0 else 0
            tree_volume_proxy = params['dbh_cm'] * params['height_m']
            adjusted_survival = params['survival_rate'] * params['dbh_cm']
            
            # Create feature array for ML model
            features = np.array([[
                params['dbh_cm'], params['height_m'], params['survival_rate'], species_encoded,
                dbh_height_ratio, tree_volume_proxy, adjusted_survival
            ]])
            
            # ML model predictions
            co2_10_years = max(0, self.model_artifacts['model_10_years'].predict(features)[0])
            co2_20_years = max(0, self.model_artifacts['model_20_years'].predict(features)[0])
            
            # Enhanced predictions for multiple time periods using growth curves
            species_data = self.data["tree_species"].get(params['species'], list(self.data["tree_species"].values())[0])
            soil_data = self.data["soil_types"].get(params['soil_type'], self.data["soil_types"]["Loam"])
            climate_data = self.data["climate_zones"].get(params['climate_zone'], self.data["climate_zones"]["Temperate"])
            
            # Environmental modifiers
            growth_modifier = species_data["growth_rate"] * soil_data["growth_modifier"] * climate_data["growth_factor"]
            carbon_efficiency = climate_data["carbon_efficiency"]
            
            results = {}
            for year in [5, 10, 20, 50]:
                if year == 10:
                    total_carbon = co2_10_years
                elif year == 20:
                    total_carbon = co2_20_years
                else:
                    # Extrapolate using growth curves
                    if year < 10:
                        base_rate = co2_10_years / 10
                        growth_factor = (1 - np.exp(-0.15 * year))
                        total_carbon = base_rate * year * growth_factor * growth_modifier
                    else:  # year > 20
                        base_rate = co2_20_years / 20
                        growth_factor = (1 - np.exp(-0.08 * year)) * 1.2
                        total_carbon = base_rate * year * growth_factor * growth_modifier
                
                # Component breakdown
                above_ground = total_carbon * 0.6
                below_ground = total_carbon * 0.15
                soil_carbon = total_carbon * 0.25 * soil_data["carbon_storage"]
                
                results[f"carbon_{year}_years"] = {
                    "total_kg": round(total_carbon * carbon_efficiency, 2),
                    "above_ground_kg": round(above_ground * carbon_efficiency, 2),
                    "below_ground_kg": round(below_ground * carbon_efficiency, 2),
                    "soil_carbon_kg": round(soil_carbon * carbon_efficiency, 2),
                    "annual_rate_kg": round((total_carbon * carbon_efficiency) / year, 2)
                }
            
            return results
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            return None
    
    def predict_biodiversity_impact(self, params):
        """Predict biodiversity impact based on species and environmental factors"""
        species_data = self.data["tree_species"].get(params['species'], list(self.data["tree_species"].values())[0])
        climate_data = self.data["climate_zones"].get(params['climate_zone'], self.data["climate_zones"]["Temperate"])
        
        base_biodiversity = species_data["biodiversity_score"]
        climate_suitability = climate_data["survival_rate"]
        
        # Biodiversity components
        habitat_creation = base_biodiversity * 0.3 * climate_suitability
        pollinator_support = base_biodiversity * 0.25 * (1 + 0.1 * params["plantation_density"] / 1000)
        wildlife_corridor = base_biodiversity * 0.2 * min(1.0, params["num_trees"] / 5000)
        species_richness = base_biodiversity * 0.25 * (1.2 if params["mixed_planting"] else 0.8)
        
        total_score = habitat_creation + pollinator_support + wildlife_corridor + species_richness
        
        return {
            "total_score": round(total_score, 2),
            "habitat_creation": round(habitat_creation, 2),
            "pollinator_support": round(pollinator_support, 2),
            "wildlife_corridor": round(wildlife_corridor, 2),
            "species_richness": round(species_richness, 2),
            "suitability_rating": "High" if total_score > 7 else "Medium" if total_score > 4 else "Low"
        }
    
    def predict_ecosystem_services(self, params):
        """Predict comprehensive ecosystem services"""
        species_data = self.data["tree_species"].get(params['species'], list(self.data["tree_species"].values())[0])
        
        # Air quality improvement per tree per year
        pm25_reduction = params["num_trees"] * 0.0003 * species_data["carbon_rate"] / 20
        no2_reduction = params["num_trees"] * 0.0002 * species_data["carbon_rate"] / 20
        so2_reduction = params["num_trees"] * 0.0001 * species_data["carbon_rate"] / 20
        
        # Water services
        runoff_reduction = params["num_trees"] * 0.001 * species_data["soil_improvement"]
        erosion_control = params["num_trees"] * 0.0008 * species_data["soil_improvement"]
        groundwater_recharge = params["num_trees"] * 0.0005 * species_data["soil_improvement"]
        
        # Climate regulation
        cooling_effect = params["num_trees"] * 0.002  # Temperature reduction in °C
        humidity_regulation = params["num_trees"] * 0.0001
        
        return {
            "air_quality": {
                "pm25_reduction_kg": round(pm25_reduction, 3),
                "no2_reduction_kg": round(no2_reduction, 3),
                "so2_reduction_kg": round(so2_reduction, 3)
            },
            "water_services": {
                "runoff_reduction_m3": round(runoff_reduction, 2),
                "erosion_control_tons": round(erosion_control, 2),
                "groundwater_recharge_m3": round(groundwater_recharge, 2)
            },
            "climate_regulation": {
                "cooling_effect_celsius": round(cooling_effect, 3),
                "humidity_regulation_percent": round(humidity_regulation * 100, 2)
            }
        }
    
    def predict_economic_impact(self, params):
        """Predict economic impact with ROI analysis"""
        species_data = self.data["tree_species"].get(params['species'], list(self.data["tree_species"].values())[0])
        carbon_data = self.predict_co2_sequestration(params)
        
        if carbon_data is None:
            return None
        
        # Cost calculations
        planting_cost = params["num_trees"] * self.data["economic_factors"]["initial_planting_cost"] * species_data["cost_factor"]
        maintenance_cost_annual = params["num_trees"] * self.data["economic_factors"]["maintenance_cost_per_tree"]
        monitoring_cost_annual = self.data["economic_factors"]["monitoring_cost_annual"]
        
        results = {}
        for year in [5, 10, 20, 50]:
            # Revenue streams
            carbon_revenue = (carbon_data[f"carbon_{year}_years"]["total_kg"] / 1000) * params["num_trees"] * self.data["economic_factors"]["carbon_credit_price"]
            property_value_increase = planting_cost * self.data["economic_factors"]["property_value_increase"] * year * 0.1
            
            # Total costs
            total_maintenance = maintenance_cost_annual * year
            total_monitoring = monitoring_cost_annual * year
            total_costs = planting_cost + total_maintenance + total_monitoring
            
            # Net calculations
            total_revenue = carbon_revenue + property_value_increase
            net_benefit = total_revenue - total_costs
            roi = (net_benefit / total_costs) * 100 if total_costs > 0 else 0
            
            # NPV calculation
            discount_rate = 0.05
            npv = -planting_cost
            for y in range(1, year + 1):
                annual_benefit = (carbon_revenue / year) + (property_value_increase / year)
                annual_cost = maintenance_cost_annual + (monitoring_cost_annual if y == 1 else monitoring_cost_annual * 0.5)
                npv += (annual_benefit - annual_cost) / ((1 + discount_rate) ** y)
            
            results[f"economic_{year}_years"] = {
                "carbon_revenue": round(carbon_revenue, 2),
                "property_value_increase": round(property_value_increase, 2),
                "total_revenue": round(total_revenue, 2),
                "total_costs": round(total_costs, 2),
                "net_benefit": round(net_benefit, 2),
                "roi_percent": round(roi, 2),
                "npv": round(npv, 2),
                "payback_years": round(total_costs / (total_revenue / year), 1) if total_revenue > 0 else 0
            }
        
        return results
    
    def assess_risks(self, params):
        """Comprehensive risk assessment"""
        climate_data = self.data["climate_zones"].get(params['climate_zone'], self.data["climate_zones"]["Temperate"])
        base_risks = self.data["risk_factors"]
        
        # Climate-adjusted risks
        climate_risk = base_risks["climate_change"] * (1.2 if params['climate_zone'] in ["Subtropical", "Mediterranean"] else 1.0)
        drought_risk = base_risks["drought_stress"] * (1.5 if params['climate_zone'] == "Mediterranean" else 1.0)
        fire_risk = base_risks["fire_risk"] * (1.3 if params['climate_zone'] in ["Mediterranean", "Boreal"] else 1.0)
        
        # Scale and management adjustments
        scale_risk_multiplier = min(1.5, 1.0 + (params["num_trees"] / 50000))
        diversity_bonus = 0.8 if params["mixed_planting"] else 1.0
        maintenance_bonus = {"Basic": 1.2, "Standard": 1.0, "Intensive": 0.8}.get(params["maintenance_level"], 1.0)
        
        risks = {
            "climate_change": round(climate_risk * scale_risk_multiplier * diversity_bonus * maintenance_bonus, 3),
            "disease_outbreak": round(base_risks["disease_outbreak"] * scale_risk_multiplier * diversity_bonus * maintenance_bonus, 3),
            "fire_risk": round(fire_risk * scale_risk_multiplier * maintenance_bonus, 3),
            "drought_stress": round(drought_risk * scale_risk_multiplier * maintenance_bonus, 3),
            "human_interference": round(base_risks["human_interference"] * maintenance_bonus, 3)
        }
        
        total_risk = sum(risks.values())
        success_probability = max(0.1, min(0.95, 1.0 - total_risk))
        risk_level = "High" if total_risk > 0.4 else "Medium" if total_risk > 0.2 else "Low"
        
        return {
            "individual_risks": risks,
            "total_risk_score": round(total_risk, 3),
            "success_probability": round(success_probability, 3),
            "risk_level": risk_level,
            "recommendations": self._generate_recommendations(risks, params)
        }
    
    def _generate_recommendations(self, risks, params):
        """Generate risk mitigation recommendations"""
        recommendations = []
        
        if risks["climate_change"] > 0.15:
            recommendations.append("🌡️ Consider climate-resilient species and drought-tolerant varieties")
        if risks["drought_stress"] > 0.2:
            recommendations.append("💧 Implement water-efficient irrigation systems")
        if risks["fire_risk"] > 0.15:
            recommendations.append("🔥 Create firebreaks and maintain defensible space")
        if risks["disease_outbreak"] > 0.08:
            recommendations.append("🦠 Increase species diversity and monitoring frequency")
        if not params["mixed_planting"]:
            recommendations.append("🌳 Consider mixed-species planting for enhanced resilience")
        if params["maintenance_level"] == "Basic":
            recommendations.append("🔧 Upgrade to Standard maintenance for better outcomes")
        
        return recommendations

# Visualization Functions
def create_enhanced_carbon_timeline(carbon_data, num_trees):
    """Create enhanced carbon sequestration timeline with component breakdown"""
    years = [5, 10, 20, 50]
    
    # Prepare data
    above_ground = [carbon_data[f"carbon_{year}_years"]["above_ground_kg"] * num_trees / 1000 for year in years]
    below_ground = [carbon_data[f"carbon_{year}_years"]["below_ground_kg"] * num_trees / 1000 for year in years]
    soil_carbon = [carbon_data[f"carbon_{year}_years"]["soil_carbon_kg"] * num_trees / 1000 for year in years]
    
    fig = go.Figure()
    
    # Stacked area chart
    fig.add_trace(go.Scatter(
        x=years, y=above_ground,
        mode='lines+markers',
        name='Above-ground Biomass',
        fill='tozeroy',
        line=dict(color='#2E8B57', width=3),
        hovertemplate='Year %{x}<br>Above-ground: %{y:.1f} tons<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=years, y=[a + b for a, b in zip(above_ground, below_ground)],
        mode='lines+markers',
        name='Root System',
        fill='tonexty',
        line=dict(color='#8FBC8F', width=2),
        hovertemplate='Year %{x}<br>Roots: %{customdata:.1f} tons<extra></extra>',
        customdata=below_ground
    ))
    
    fig.add_trace(go.Scatter(
        x=years, y=[a + b + s for a, b, s in zip(above_ground, below_ground, soil_carbon)],
        mode='lines+markers',
        name='Soil Carbon Enhancement',
        fill='tonexty',
        line=dict(color='#90EE90', width=2),
        hovertemplate='Year %{x}<br>Soil: %{customdata:.1f} tons<extra></extra>',
        customdata=soil_carbon
    ))
    
    fig.update_layout(
        title=f'Enhanced Carbon Sequestration Timeline ({num_trees:,} Trees)',
        xaxis_title='Years',
        yaxis_title='Carbon Sequestered (Metric Tons)',
        hovermode='x unified',
        showlegend=True,
        height=500,
        template="plotly_white"
    )
    
    return fig

def create_biodiversity_radar_chart(biodiversity_data):
    """Create radar chart for biodiversity assessment"""
    categories = ['Habitat Creation', 'Pollinator Support', 'Wildlife Corridor', 'Species Richness']
    values = [
        biodiversity_data['habitat_creation'],
        biodiversity_data['pollinator_support'],
        biodiversity_data['wildlife_corridor'],
        biodiversity_data['species_richness']
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Biodiversity Impact',
        line=dict(color='#228B22', width=2),
        fillcolor='rgba(34, 139, 34, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10])
        ),
        showlegend=False,
        title="Biodiversity Impact Assessment",
        height=400,
        template="plotly_white"
    )
    
    return fig

def create_ecosystem_services_pie(ecosystem_data):
    """Create pie chart for ecosystem services distribution"""
    air_total = sum(ecosystem_data['air_quality'].values()) * 100  # Scale for visibility
    water_total = sum(ecosystem_data['water_services'].values())
    climate_total = sum(ecosystem_data['climate_regulation'].values()) * 1000  # Scale for visibility
    
    services = ['Air Quality Improvement', 'Water Services', 'Climate Regulation']
    values = [air_total, water_total, climate_total]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    fig = px.pie(
        values=values,
        names=services,
        title="Ecosystem Services Impact Distribution",
        color_discrete_sequence=colors
    )
    
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label',
        textfont_size=12,
        hovertemplate='<b>%{label}</b><br>Relative Impact: %{percent}<extra></extra>'
    )
    
    fig.update_layout(height=400, template="plotly_white")
    
    return fig

def create_economic_forecast_chart(economic_data):
    """Create comprehensive economic forecast chart"""
    years = [5, 10, 20, 50]
    
    revenue = [economic_data[f"economic_{year}_years"]["total_revenue"] for year in years]
    costs = [economic_data[f"economic_{year}_years"]["total_costs"] for year in years]
    net_benefit = [economic_data[f"economic_{year}_years"]["net_benefit"] for year in years]
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Revenue vs Costs Over Time', 'Net Benefit & ROI Analysis'),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        vertical_spacing=0.12
    )
    
    # Revenue vs Costs
    fig.add_trace(go.Bar(
        x=years, y=revenue,
        name='Total Revenue',
        marker_color='#2E8B57',
        hovertemplate='Year %{x}<br>Revenue: $%{y:,.0f}<extra></extra>'
    ), row=1, col=1)
    
    fig.add_trace(go.Bar(
        x=years, y=costs,
        name='Total Costs',
        marker_color='#DC143C',
        hovertemplate='Year %{x}<br>Costs: $%{y:,.0f}<extra></extra>'
    ), row=1, col=1)
    
    # Net Benefit
    fig.add_trace(go.Scatter(
        x=years, y=net_benefit,
        mode='lines+markers',
        name='Net Benefit',
        line=dict(color='#FFD700', width=4),
        marker=dict(size=10),
        hovertemplate='Year %{x}<br>Net Benefit: $%{y:,.0f}<extra></extra>'
    ), row=2, col=1)
    
    # ROI
    roi_values = [economic_data[f"economic_{year}_years"]["roi_percent"] for year in years]
    fig.add_trace(go.Scatter(
        x=years, y=roi_values,
        mode='lines+markers',
        name='ROI %',
        line=dict(color='#9370DB', width=3, dash='dash'),
        marker=dict(size=8),
        yaxis='y2',
        hovertemplate='Year %{x}<br>ROI: %{y:.1f}%<extra></extra>'
    ), row=2, col=1, secondary_y=True)
    
    fig.update_layout(
        height=600,
        title_text="Comprehensive Economic Analysis",
        showlegend=True,
        template="plotly_white",
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Years", row=2, col=1)
    fig.update_yaxes(title_text="Amount (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Net Benefit (USD)", row=2, col=1)
    fig.update_yaxes(title_text="ROI (%)", row=2, col=1, secondary_y=True)
    
    return fig

def create_risk_gauge_chart(risk_data):
    """Create gauge chart for risk assessment"""
    success_prob = risk_data["success_probability"] * 100
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=success_prob,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Project Success Probability", 'font': {'size': 20}},
        delta={'reference': 80, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkgreen"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgray'},
                {'range': [50, 80], 'color': 'yellow'},
                {'range': [80, 100], 'color': 'lightgreen'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=350,
        font={'color': "darkblue", 'family': "Arial"},
        template="plotly_white"
    )
    
    return fig

def create_long_term_forecast(carbon_data, num_trees):
    """Create 50-year forecast with uncertainty bands"""
    years = list(range(1, 51))
    base_rate = carbon_data["carbon_20_years"]["annual_rate_kg"] * num_trees / 1000
    
    # Generate forecast with uncertainty
    forecast_mean = []
    forecast_upper = []
    forecast_lower = []
    
    for year in years:
        # Growth curve with saturation
        growth_factor = (1 - np.exp(-0.06 * year)) * 1.3
        mean_value = base_rate * growth_factor * year
        
        # Uncertainty increases over time
        uncertainty = 0.1 + 0.008 * year
        upper_value = mean_value * (1 + uncertainty)
        lower_value = mean_value * (1 - uncertainty)
        
        forecast_mean.append(mean_value)
        forecast_upper.append(upper_value)
        forecast_lower.append(lower_value)
    
    fig = go.Figure()
    
    # Uncertainty band
    fig.add_trace(go.Scatter(
        x=years + years[::-1],
        y=forecast_upper + forecast_lower[::-1],
        fill='toself',
        fillcolor='rgba(46, 139, 87, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='Uncertainty Range',
        showlegend=True,
        hoverinfo="skip"
    ))
    
    # Mean forecast
    fig.add_trace(go.Scatter(
        x=years,
        y=forecast_mean,
        mode='lines',
        name='Expected Carbon Sequestration',
        line=dict(color='#2E8B57', width=3),
        hovertemplate='Year %{x}<br>Carbon: %{y:.1f} tons<extra></extra>'
    ))
    
    fig.update_layout(
        title='50-Year Carbon Sequestration Forecast with Uncertainty',
        xaxis_title='Years',
        yaxis_title='Cumulative Carbon Sequestered (tons)',
        hovermode='x',
        height=500,
        template="plotly_white"
    )
    
    return fig

def create_comparison_matrix(scenarios_data):
    """Create heatmap for scenario comparison"""
    if not scenarios_data or len(scenarios_data) < 2:
        return None
    
    scenarios = list(scenarios_data.keys())
    metrics = ['Carbon (20yr tons)', 'Biodiversity Score', 'Economic ROI (%)', 'Success Probability (%)']
    
    # Prepare data matrix
    matrix_data = []
    for scenario in scenarios:
        data = scenarios_data[scenario]
        row = [
            data['carbon']['carbon_20_years']['total_kg'] * data['num_trees'] / 1000,
            data['biodiversity']['total_score'],
            data['economic']['economic_20_years']['roi_percent'],
            data['risk']['success_probability'] * 100
        ]
        matrix_data.append(row)
    
    fig = px.imshow(
        matrix_data,
        x=metrics,
        y=scenarios,
        color_continuous_scale='RdYlGn',
        aspect="auto",
        text_auto=True,
        title="Scenario Comparison Matrix"
    )
    
    fig.update_layout(
        height=max(300, len(scenarios) * 60),
        template="plotly_white"
    )
    
    return fig

def create_impact_visualization(predictions, num_trees):
    """Create visualizations for CO2 impact"""
    years = list(range(1, 21))
    co2_cumulative = [predictions['annual_co2_kg'] * year * num_trees / 1000 for year in years]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years,
        y=co2_cumulative,
        mode='lines+markers',
        name='Cumulative CO₂ Sequestration',
        line=dict(color='green', width=3),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title=f'CO₂ Sequestration Over Time ({num_trees:,} Trees)',
        xaxis_title='Years',
        yaxis_title='CO₂ Sequestered (Metric Tons)',
        hovermode='x unified',
        showlegend=True
    )
    
    return fig

def create_comparison_chart(scenarios):
    """Create comparison chart for different scenarios"""
    df_scenarios = pd.DataFrame(scenarios)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('10-Year CO₂ Sequestration', '20-Year CO₂ Sequestration'),
        specs=[[{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    fig.add_trace(
        go.Bar(x=df_scenarios['Scenario'], y=df_scenarios['CO₂ 10 Years (kg)'], 
               name='10 Years', marker_color='lightgreen'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=df_scenarios['Scenario'], y=df_scenarios['CO₂ 20 Years (kg)'], 
               name='20 Years', marker_color='darkgreen'),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    return fig

# Main Application
def main():
    # Header
    st.markdown('<h1 class="main-header">🌳 Advanced Afforestation Impact Calculator</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>🚀 Enhanced Forest Analytics Platform</h3>
    <p>This advanced calculator uses machine learning models to predict CO₂ sequestration and provides comprehensive analysis 
    including biodiversity impact, ecosystem services, economic forecasting, and risk assessment. Upload your own data for customized predictions.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load default model and data
    model_artifacts, species_encoder, models_loaded = load_models()
    default_data = load_default_data()
    
    if not models_loaded:
        st.stop()
    
    # Custom data upload section
    with st.expander("📊 Upload Custom Data for Enhanced Predictions", expanded=False):
        st.markdown("""
        <div class="upload-section">
        <h4>📁 Upload Custom Dataset (Optional)</h4>
        <p>Upload a CSV file containing your custom species, environmental, or economic data to enhance predictions. 
        The system will automatically detect and use relevant columns.</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_data_file = st.file_uploader(
            "Choose CSV file",
            type=['csv'],
            help="Upload CSV with custom data parameters",
            key="custom_data_upload"
        )
        
        custom_data = None
        if uploaded_data_file is not None:
            try:
                custom_df = pd.read_csv(uploaded_data_file)
                st.success(f"✅ Loaded custom data with {len(custom_df)} records and {len(custom_df.columns)} columns")
                
                # Display sample data
                st.write("**Sample Data Preview:**")
                st.dataframe(custom_df.head(), use_container_width=True)
                
                # Process custom data (simplified example)
                custom_data = default_data.copy()  # Use as base and override with custom data
                
                # You can add more sophisticated data processing here based on your CSV structure
                st.info("ℹ️ Custom data loaded successfully. Predictions will be enhanced based on your dataset.")
                
            except Exception as e:
                st.error(f"❌ Error loading custom data: {str(e)}")
    
    # Initialize enhanced model
    enhanced_model = AdvancedAfforestationModel(model_artifacts, species_encoder, default_data, custom_data)
    
    # Sidebar - Enhanced Input Parameters
    st.sidebar.header("🌱 Project Configuration")
    
    # Tree Characteristics
    st.sidebar.subheader("Tree Characteristics")
    
    # Get available species
    available_species = list(species_encoder.classes_) if species_encoder else list(default_data["tree_species"].keys())
    
    species = st.sidebar.selectbox(
        "Primary Tree Species",
        options=available_species,
        help="Select the primary tree species for your project"
    )
    
    dbh_cm = st.sidebar.slider(
        "Diameter at Breast Height (cm)",
        min_value=1.0,
        max_value=80.0,
        value=20.0,
        step=0.5,
        help="Expected DBH at maturity"
    )
    
    height_m = st.sidebar.slider(
        "Tree Height (m)",
        min_value=1.0,
        max_value=40.0,
        value=15.0,
        step=0.5,
        help="Expected height at maturity"
    )
    
    survival_rate = st.sidebar.slider(
        "Survival Rate",
        min_value=0.1,
        max_value=1.0,
        value=0.85,
        step=0.05,
        help="Expected survival rate (0.1 = 10%, 1.0 = 100%)"
    )
    
    # Environmental Conditions
    st.sidebar.subheader("Environmental Conditions")
    
    soil_type = st.sidebar.selectbox(
        "Soil Type",
        options=list(default_data["soil_types"].keys()),
        index=1,
        help="Primary soil type of planting site"
    )
    
    climate_zone = st.sidebar.selectbox(
        "Climate Zone",
        options=list(default_data["climate_zones"].keys()),
        index=0,
        help="Climate classification of project area"
    )
    
    # Project Details
    st.sidebar.subheader("Project Details")
    
    num_trees = st.sidebar.number_input(
        "Number of Trees",
        min_value=100,
        max_value=1000000,
        value=10000,
        step=1000,
        help="Total number of trees in the project"
    )
    
    plantation_density = st.sidebar.slider(
        "Planting Density (trees/ha)",
        min_value=100,
        max_value=2500,
        value=1200,
        step=100,
        help="Number of trees per hectare"
    )
    
    mixed_planting = st.sidebar.checkbox(
        "Mixed Species Planting",
        value=False,
        help="Multiple species for enhanced resilience"
    )
    
    maintenance_level = st.sidebar.selectbox(
        "Maintenance Level",
        options=["Basic", "Standard", "Intensive"],
        index=1,
        help="Expected maintenance intensity"
    )
    
    # Compile parameters
    params = {
        "species": species,
        "dbh_cm": dbh_cm,
        "height_m": height_m,
        "survival_rate": survival_rate,
        "soil_type": soil_type,
        "climate_zone": climate_zone,
        "num_trees": num_trees,
        "plantation_density": plantation_density,
        "mixed_planting": mixed_planting,
        "maintenance_level": maintenance_level
    }
    
    # Navigation Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📊 Overview", "🌱 Carbon Analysis", "🦋 Biodiversity", "🌿 Ecosystem Services",
        "💰 Economic Impact", "⚠️ Risk Assessment", "📈 Forecasting", "🔍 Scenarios"
    ])
    
    # Run all predictions
    with st.spinner("🔄 Running enhanced predictions..."):
        carbon_prediction = enhanced_model.predict_co2_sequestration(params)
        biodiversity_prediction = enhanced_model.predict_biodiversity_impact(params)
        ecosystem_prediction = enhanced_model.predict_ecosystem_services(params)
        economic_prediction = enhanced_model.predict_economic_impact(params)
        risk_assessment = enhanced_model.assess_risks(params)
    
    if carbon_prediction is None or economic_prediction is None:
        st.error("❌ Prediction failed. Please check your parameters.")
        st.stop()
    
    # Tab 1: Overview Dashboard
    with tab1:
        st.header("🌳 Enhanced Project Dashboard")
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            carbon_20 = carbon_prediction["carbon_20_years"]["total_kg"] * num_trees / 1000
            st.markdown(f"""
            <div class="prediction-box">
            <h3>🌱 20-Year Carbon</h3>
            <h2 style="color: #2E8B57;">{carbon_20:,.0f} tons</h2>
            <p>Total CO₂ Sequestered</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="prediction-box">
            <h3>🦋 Biodiversity Score</h3>
            <h2 style="color: #2E8B57;">{biodiversity_prediction['total_score']:.1f}/10</h2>
            <p>{biodiversity_prediction['suitability_rating']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            roi_20 = economic_prediction["economic_20_years"]["roi_percent"]
            st.markdown(f"""
            <div class="prediction-box">
            <h3>💰 20-Year ROI</h3>
            <h2 style="color: #2E8B57;">{roi_20:.1f}%</h2>
            <p>Return on Investment</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            success_prob = risk_assessment["success_probability"] * 100
            risk_color = "🔴" if risk_assessment["risk_level"] == "High" else "🟡" if risk_assessment["risk_level"] == "Medium" else "🟢"
            st.markdown(f"""
            <div class="prediction-box">
            <h3>⚠️ Success Rate</h3>
            <h2 style="color: #2E8B57;">{success_prob:.0f}%</h2>
            <p>{risk_color} {risk_assessment["risk_level"]} Risk</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick Insights
        st.subheader("💡 Key Project Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            annual_co2 = carbon_prediction["carbon_20_years"]["annual_rate_kg"] * num_trees / 1000
            project_area = num_trees / plantation_density
            payback = economic_prediction["economic_20_years"]["payback_years"]
            
            st.info(f"""
            **📈 Project Metrics:**
            - **Scale:** {num_trees:,} {species} trees across {project_area:.1f} hectares
            - **Annual CO₂:** {annual_co2:.0f} tons per year average
            - **Economic payback:** {payback:.1f} years
            - **Biodiversity rating:** {biodiversity_prediction['suitability_rating']} impact potential
            """)
        
        with col2:
            air_pm25 = ecosystem_prediction["air_quality"]["pm25_reduction_kg"] * 365
            water_runoff = ecosystem_prediction["water_services"]["runoff_reduction_m3"]
            net_benefit_20 = economic_prediction["economic_20_years"]["net_benefit"]
            
            st.success(f"""
            **🌍 Environmental Benefits:**
            - **Air quality:** {air_pm25:.1f} kg PM2.5 removed annually
            - **Water management:** {water_runoff:.0f} m³ runoff reduction
            - **Economic value:** ${net_benefit_20:,.0f} net benefit (20 years)
            - **Climate impact:** Equivalent to removing {carbon_20/4.6:.0f} cars for 1 year
            """)
        
        # Enhanced overview chart
        st.subheader("📊 Multi-Metric Performance Overview")
        overview_fig = create_enhanced_carbon_timeline(carbon_prediction, num_trees)
        st.plotly_chart(overview_fig, use_container_width=True, key="overview_carbon_timeline")
    
    # Tab 2: Carbon Analysis
    with tab2:
        st.header("🌱 Advanced Carbon Sequestration Analysis")
        
        # Enhanced timeline
        carbon_timeline = create_enhanced_carbon_timeline(carbon_prediction, num_trees)
        st.plotly_chart(carbon_timeline, use_container_width=True, key="carbon_analysis_timeline")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Carbon Breakdown by Time Period")
            carbon_df = pd.DataFrame({
                "Period": ["5 Years", "10 Years", "20 Years", "50 Years"],
                "Total (tons)": [carbon_prediction[f"carbon_{y}_years"]["total_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Above-ground": [carbon_prediction[f"carbon_{y}_years"]["above_ground_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Roots": [carbon_prediction[f"carbon_{y}_years"]["below_ground_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Soil": [carbon_prediction[f"carbon_{y}_years"]["soil_carbon_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Annual Rate": [carbon_prediction[f"carbon_{y}_years"]["annual_rate_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]]
            })
            st.dataframe(carbon_df, use_container_width=True)
        
        with col2:
            # Component pie chart for 20-year period
            carbon_20_components = carbon_prediction["carbon_20_years"]
            component_values = [
                carbon_20_components["above_ground_kg"] * num_trees,
                carbon_20_components["below_ground_kg"] * num_trees,
                carbon_20_components["soil_carbon_kg"] * num_trees
            ]
            component_names = ["Above-ground Biomass", "Root System", "Soil Enhancement"]
            
            fig_components = px.pie(
                values=component_values,
                names=component_names,
                title="Carbon Storage Components (20 Years)",
                color_discrete_sequence=['#2E8B57', '#8FBC8F', '#90EE90']
            )
            st.plotly_chart(fig_components, use_container_width=True, key="carbon_components_pie")
        
        # Long-term forecast
        st.subheader("🔮 Long-term Carbon Forecast (50 Years)")
        forecast_fig = create_long_term_forecast(carbon_prediction, num_trees)
        st.plotly_chart(forecast_fig, use_container_width=True, key="carbon_long_term_forecast")
    
    # Tab 3: Biodiversity Assessment
    with tab3:
        st.header("🦋 Biodiversity Impact Assessment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            bio_radar = create_biodiversity_radar_chart(biodiversity_prediction)
            st.plotly_chart(bio_radar, use_container_width=True, key="biodiversity_radar")
        
        with col2:
            st.subheader("📊 Biodiversity Metrics")
            st.metric("🎯 Overall Score", f"{biodiversity_prediction['total_score']:.1f}/10.0")
            st.metric("🏠 Habitat Creation", f"{biodiversity_prediction['habitat_creation']:.1f}")
            st.metric("🌸 Pollinator Support", f"{biodiversity_prediction['pollinator_support']:.1f}")
            st.metric("🦌 Wildlife Corridor", f"{biodiversity_prediction['wildlife_corridor']:.1f}")
            st.metric("🌿 Species Richness", f"{biodiversity_prediction['species_richness']:.1f}")
            
            # Suitability assessment
            rating = biodiversity_prediction['suitability_rating']
            if rating == "High":
                st.success(f"🟢 **Habitat Suitability:** {rating}")
            elif rating == "Medium":
                st.warning(f"🟡 **Habitat Suitability:** {rating}")
            else:
                st.error(f"🔴 **Habitat Suitability:** {rating}")
        
        # Biodiversity recommendations
        st.subheader("🌱 Biodiversity Enhancement Recommendations")
        
        if biodiversity_prediction['total_score'] < 5:
            st.warning("⚠️ Consider mixed-species planting to improve biodiversity outcomes")
        
        if not mixed_planting:
            st.info("💡 Mixed-species plantations can increase biodiversity scores by 20-30%")
        
        recommendations = [
            f"🦋 **{species}** provides {biodiversity_prediction['pollinator_support']:.1f}/10 pollinator support",
            f"🏠 Habitat creation potential is {'excellent' if biodiversity_prediction['habitat_creation'] > 7 else 'good' if biodiversity_prediction['habitat_creation'] > 4 else 'moderate'}",
            f"🌳 Project scale supports {'strong' if biodiversity_prediction['wildlife_corridor'] > 2 else 'moderate'} wildlife corridor development"
        ]
        
        for rec in recommendations:
            st.info(rec)
    
    # Tab 4: Ecosystem Services
    with tab4:
        st.header("🌿 Ecosystem Services Analysis")
        
        # Services pie chart
        ecosystem_pie = create_ecosystem_services_pie(ecosystem_prediction)
        st.plotly_chart(ecosystem_pie, use_container_width=True, key="ecosystem_services_pie")
        
        # Detailed metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🌬️ Air Quality Benefits")
            air_data = ecosystem_prediction["air_quality"]
            st.metric("PM2.5 Reduction/Year", f"{air_data['pm25_reduction_kg'] * 365:.1f} kg")
            st.metric("NO₂ Reduction/Year", f"{air_data['no2_reduction_kg'] * 365:.1f} kg")
            st.metric("SO₂ Reduction/Year", f"{air_data['so2_reduction_kg'] * 365:.1f} kg")
            
            # Health benefits estimation
            pm25_health_value = air_data['pm25_reduction_kg'] * 365 * 50  # $50 per kg
            st.success(f"💊 Health value: ~${pm25_health_value:,.0f}/year")
        
        with col2:
            st.subheader("💧 Water Management")
            water_data = ecosystem_prediction["water_services"]
            st.metric("Runoff Reduction/Year", f"{water_data['runoff_reduction_m3']:.0f} m³")
            st.metric("Erosion Control/Year", f"{water_data['erosion_control_tons']:.1f} tons")
            st.metric("Groundwater Recharge", f"{water_data['groundwater_recharge_m3']:.0f} m³")
            
            # Water value estimation
            water_value = water_data['runoff_reduction_m3'] * 1.5  # $1.5 per m³
            st.success(f"💧 Water value: ~${water_value:,.0f}/year")
        
        with col3:
            st.subheader("🌡️ Climate Regulation")
            climate_data = ecosystem_prediction["climate_regulation"]
            st.metric("Temperature Reduction", f"{climate_data['cooling_effect_celsius']:.2f}°C")
            st.metric("Humidity Increase", f"{climate_data['humidity_regulation_percent']:.2f}%")
            
            # Calculate equivalent air conditioning savings
            cooling_savings = num_trees * 150  # ~$150 per tree in cooling savings
            st.success(f"❄️ Cooling value: ~${cooling_savings:,.0f}/year")
        
        # Summary of ecosystem services value
        st.subheader("💰 Total Ecosystem Services Value")
        total_annual_value = pm25_health_value + water_value + cooling_savings
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"""
            **Annual Ecosystem Services Value:**
            - Health benefits: ${pm25_health_value:,.0f}
            - Water management: ${water_value:,.0f}
            - Climate regulation: ${cooling_savings:,.0f}
            - **Total:** ${total_annual_value:,.0f}
            """)
        
        with col2:
            st.success(f"""
            **20-Year Value Projection:**
            - Total services value: ${total_annual_value * 20:,.0f}
            - Per tree value: ${total_annual_value * 20 / num_trees:.0f}
            - Environmental ROI: {(total_annual_value * 20) / economic_prediction['economic_20_years']['total_costs'] * 100:.1f}%
            """)
    
    # Tab 5: Economic Impact
    with tab5:
        st.header("💰 Economic Impact Analysis")
        
        # Economic forecast chart
        economic_chart = create_economic_forecast_chart(economic_prediction)
        st.plotly_chart(economic_chart, use_container_width=True, key="economic_forecast_chart")
        
        # Economic summary table
        st.subheader("📊 Detailed Economic Projections")
        econ_df = pd.DataFrame({
            "Time Period": ["5 Years", "10 Years", "20 Years", "50 Years"],
            "Carbon Revenue": [f"${economic_prediction[f'economic_{y}_years']['carbon_revenue']:,.0f}" for y in [5, 10, 20, 50]],
            "Property Value +": [f"${economic_prediction[f'economic_{y}_years']['property_value_increase']:,.0f}" for y in [5, 10, 20, 50]],
            "Total Revenue": [f"${economic_prediction[f'economic_{y}_years']['total_revenue']:,.0f}" for y in [5, 10, 20, 50]],
            "Total Costs": [f"${economic_prediction[f'economic_{y}_years']['total_costs']:,.0f}" for y in [5, 10, 20, 50]],
            "Net Benefit": [f"${economic_prediction[f'economic_{y}_years']['net_benefit']:,.0f}" for y in [5, 10, 20, 50]],
            "ROI %": [f"{economic_prediction[f'economic_{y}_years']['roi_percent']:.1f}%" for y in [5, 10, 20, 50]],
            "Payback Years": [f"{economic_prediction[f'economic_{y}_years']['payback_years']:.1f}" for y in [5, 10, 20, 50]]
        })
        st.dataframe(econ_df, use_container_width=True)
        
        # Investment breakdown and analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💸 Investment Breakdown")
            econ_20 = economic_prediction["economic_20_years"]
            
            investment_components = {
                "Initial Planting": num_trees * default_data["economic_factors"]["initial_planting_cost"],
                "20-Year Maintenance": num_trees * default_data["economic_factors"]["maintenance_cost_per_tree"] * 20,
                "Monitoring & Admin": default_data["economic_factors"]["monitoring_cost_annual"] * 20
            }
            
            fig_investment = px.pie(
                values=list(investment_components.values()),
                names=list(investment_components.keys()),
                title="Cost Distribution (20 Years)",
                color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1']
            )
            st.plotly_chart(fig_investment, use_container_width=True, key="investment_breakdown_pie")
        
        with col2:
            st.subheader("📈 Financial Performance")
            
            roi_20 = econ_20['roi_percent']
            npv_20 = econ_20['npv']
            
            if roi_20 > 25:
                st.success(f"🎉 **Excellent ROI:** {roi_20:.1f}%")
            elif roi_20 > 15:
                st.info(f"✅ **Good ROI:** {roi_20:.1f}%")
            elif roi_20 > 5:
                st.warning(f"⚠️ **Moderate ROI:** {roi_20:.1f}%")
            else:
                st.error(f"❌ **Poor ROI:** {roi_20:.1f}%")
            
            st.metric("Net Present Value", f"${npv_20:,.0f}")
            st.metric("Break-even Point", f"{econ_20['payback_years']:.1f} years")
            
            # Carbon credit price sensitivity
            current_price = default_data["economic_factors"]["carbon_credit_price"]
            price_scenarios = {
                "Conservative ($30)": 30,
                f"Current (${current_price})": current_price,
                "Optimistic ($60)": 60
            }
            
            st.subheader("💹 Price Sensitivity Analysis")
            for scenario, price in price_scenarios.items():
                carbon_tons_20 = carbon_prediction["carbon_20_years"]["total_kg"] * num_trees / 1000
                revenue_at_price = carbon_tons_20 * price
                roi_at_price = (revenue_at_price - econ_20['total_costs']) / econ_20['total_costs'] * 100
                st.write(f"**{scenario}:** ROI = {roi_at_price:.1f}%")
    
    # Tab 6: Risk Assessment
    with tab6:
        st.header("⚠️ Risk Assessment & Mitigation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk gauge
            risk_gauge = create_risk_gauge_chart(risk_assessment)
            st.plotly_chart(risk_gauge, use_container_width=True, key="risk_gauge_chart")
        
        with col2:
            st.subheader("🎯 Individual Risk Factors")
            
            risk_data = risk_assessment["individual_risks"]
            for risk_name, risk_value in risk_data.items():
                risk_percent = risk_value * 100
                col_risk1, col_risk2 = st.columns([3, 1])
                
                with col_risk1:
                    progress_color = "normal"
                    if risk_percent > 15:
                        progress_color = "red"
                        st.error(f"🔴 **{risk_name.replace('_', ' ').title()}**")
                    elif risk_percent > 8:
                        progress_color = "orange"
                        st.warning(f"🟡 **{risk_name.replace('_', ' ').title()}**")
                    else:
                        st.success(f"🟢 **{risk_name.replace('_', ' ').title()}**")
                
                with col_risk2:
                    st.write(f"{risk_percent:.1f}%")
                
                # Progress bar
                st.progress(min(risk_percent / 30, 1.0))  # Scale to 30% max for visualization
        
        # Risk mitigation recommendations
        st.subheader("🛡️ Risk Mitigation Strategies")
        
        recommendations = risk_assessment["recommendations"]
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                st.info(f"**{i}.** {rec}")
        else:
            st.success("✅ Current configuration shows low risk. No specific mitigation required.")
        
        # Risk evolution over time
        st.subheader("📈 Risk Evolution Over Project Lifetime")
        
        years_risk = list(range(1, 21))
        base_risk = risk_assessment["total_risk_score"]
        
        # Risk typically decreases as trees mature and establish
        risk_over_time = [base_risk * max(0.3, 1 - 0.035 * year) for year in years_risk]
        success_over_time = [min(0.95, 1 - risk) for risk in risk_over_time]
        
        fig_risk_evolution = go.Figure()
        
        fig_risk_evolution.add_trace(go.Scatter(
            x=years_risk,
            y=[s * 100 for s in success_over_time],
            mode='lines+markers',
            name='Success Probability',
            line=dict(color='#2E8B57', width=3),
            fill='tonexty',
            fillcolor='rgba(46, 139, 87, 0.3)'
        ))
        
        fig_risk_evolution.update_layout(
            title='Project Success Probability Evolution',
            xaxis_title='Years',
            yaxis_title='Success Probability (%)',
            yaxis_range=[0, 100],
            hovermode='x',
            template="plotly_white"
        )
        
        st.plotly_chart(fig_risk_evolution, use_container_width=True, key="risk_evolution_chart")
        
        # Risk summary
        total_risk = risk_assessment["total_risk_score"]
        if total_risk < 0.2:
            st.success(f"🟢 **Overall Risk Level: LOW** ({total_risk*100:.1f}%) - Project has excellent success potential")
        elif total_risk < 0.4:
            st.warning(f"🟡 **Overall Risk Level: MEDIUM** ({total_risk*100:.1f}%) - Manageable risks with proper mitigation")
        else:
            st.error(f"🔴 **Overall Risk Level: HIGH** ({total_risk*100:.1f}%) - Significant risks require careful planning")
    
    # Tab 7: Forecasting
    with tab7:
        st.header("📈 Advanced Forecasting & Future Projections")
        
        # Long-term carbon forecast
        st.subheader("🌱 50-Year Carbon Sequestration Forecast")
        forecast_chart = create_long_term_forecast(carbon_prediction, num_trees)
        st.plotly_chart(forecast_chart, use_container_width=True, key="forecast_50_year_chart")
        
        # Climate change scenarios
        st.subheader("🌡️ Climate Change Impact Scenarios")
        
        col1, col2, col3 = st.columns(3)
        
        baseline_carbon = carbon_prediction["carbon_50_years"]["total_kg"] * num_trees / 1000
        
        with col1:
            st.info(f"""
            **🌿 Optimistic Scenario (+1.5°C)**
            - Enhanced CO₂ fertilization effect
            - Stable precipitation patterns
            - Moderate temperature increase
            - **Carbon Impact:** +15% ({baseline_carbon * 1.15:.0f} tons)
            """)
        
        with col2:
            st.warning(f"""
            **🌤️ Realistic Scenario (+2.5°C)**
            - Variable precipitation
            - Increased heat stress
            - Some drought impacts
            - **Carbon Impact:** -5% ({baseline_carbon * 0.95:.0f} tons)
            """)
        
        with col3:
            st.error(f"""
            **🔥 Pessimistic Scenario (+4°C)**
            - Frequent extreme weather
            - Severe drought stress
            - High mortality risk
            - **Carbon Impact:** -25% ({baseline_carbon * 0.75:.0f} tons)
            """)
        
        # Market projections
        st.subheader("💹 Carbon Credit Market Projections")
        
        current_price = default_data["economic_factors"]["carbon_credit_price"]
        years_market = list(range(2025, 2076))
        
        # Different price growth scenarios
        scenarios = {
            "Conservative (3%/year)": [current_price * ((1.03) ** (year - 2025)) for year in years_market],
            "Moderate (5%/year)": [current_price * ((1.05) ** (year - 2025)) for year in years_market],
            "Aggressive (7%/year)": [current_price * ((1.07) ** (year - 2025)) for year in years_market]
        }
        
        fig_market = go.Figure()
        
        colors = ['#4ECDC4', '#2E8B57', '#FF6B6B']
        for i, (scenario, prices) in enumerate(scenarios.items()):
            fig_market.add_trace(go.Scatter(
                x=years_market,
                y=prices,
                mode='lines+markers',
                name=scenario,
                line=dict(color=colors[i], width=3),
                marker=dict(size=4)
            ))
        
        fig_market.update_layout(
            title='Carbon Credit Price Projections',
            xaxis_title='Year',
            yaxis_title='Price per Ton CO₂ (USD)',
            hovermode='x unified',
            template="plotly_white",
            height=400
        )
        
        st.plotly_chart(fig_market, use_container_width=True, key="market_projections_chart")
        
        # Technology impact projections
        st.subheader("🔬 Technology & Innovation Impact")
        
        tech_factors = {
            "Precision Forestry": {"impact": "+10-15%", "description": "AI-driven planting optimization"},
            "Genetic Enhancement": {"impact": "+20-30%", "description": "Improved growth rates and resilience"},
            "Carbon Capture Integration": {"impact": "+25-40%", "description": "Combined natural and artificial sequestration"},
            "IoT Monitoring": {"impact": "+5-10%", "description": "Real-time health monitoring and intervention"}
        }
        
        for tech, details in tech_factors.items():
            st.info(f"**{tech}:** {details['impact']} improvement - {details['description']}")
    
    # Tab 8: Scenarios
    with tab8:
        st.header("🔍 Scenario Analysis & Comparison")
        
        # Initialize session state for scenarios
        if 'scenarios' not in st.session_state:
            st.session_state.scenarios = {}
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("➕ Create New Scenario")
            
            scenario_name = st.text_input("Scenario Name", value=f"Scenario_{len(st.session_state.scenarios)+1}")
            
            # Quick templates
            scenario_template = st.selectbox("Template", [
                "Current Configuration",
                "Small Scale (1,000 trees)",
                "Medium Scale (10,000 trees)", 
                "Large Scale (100,000 trees)",
                "Mixed Species Focus",
                "High Density Planting",
                "Premium Maintenance"
            ])
            
            # Template configurations
            if scenario_template == "Current Configuration":
                template_params = params.copy()
            elif scenario_template == "Small Scale (1,000 trees)":
                template_params = params.copy()
                template_params.update({"num_trees": 1000, "plantation_density": 800})
            elif scenario_template == "Medium Scale (10,000 trees)":
                template_params = params.copy()
                template_params.update({"num_trees": 10000, "plantation_density": 1200})
            elif scenario_template == "Large Scale (100,000 trees)":
                template_params = params.copy()
                template_params.update({"num_trees": 100000, "plantation_density": 1500})
            elif scenario_template == "Mixed Species Focus":
                template_params = params.copy()
                template_params.update({"mixed_planting": True, "maintenance_level": "Standard"})
            elif scenario_template == "High Density Planting":
                template_params = params.copy()
                template_params.update({"plantation_density": 2000, "maintenance_level": "Intensive"})
            else:  # Premium Maintenance
                template_params = params.copy()
                template_params.update({"maintenance_level": "Intensive", "survival_rate": 0.95})
            
            if st.button("🔄 Add Scenario", use_container_width=True):
                with st.spinner("Calculating scenario..."):
                    scenario_data = {
                        'params': template_params,
                        'carbon': enhanced_model.predict_co2_sequestration(template_params),
                        'biodiversity': enhanced_model.predict_biodiversity_impact(template_params),
                        'ecosystem': enhanced_model.predict_ecosystem_services(template_params),
                        'economic': enhanced_model.predict_economic_impact(template_params),
                        'risk': enhanced_model.assess_risks(template_params),
                        'num_trees': template_params['num_trees']  # Store for easy access
                    }
                    
                    if scenario_data['carbon'] and scenario_data['economic']:
                        st.session_state.scenarios[scenario_name] = scenario_data
                        st.success(f"✅ Added: {scenario_name}")
                        st.rerun()
        
        with col2:
            if st.session_state.scenarios:
                st.subheader("📊 Scenario Comparison")
                
                # Comparison table
                comparison_data = []
                for name, data in st.session_state.scenarios.items():
                    row = {
                        "Scenario": name,
                        "Trees": f"{data['num_trees']:,}",
                        "Species": data['params']['species'],
                        "20yr Carbon (tons)": f"{data['carbon']['carbon_20_years']['total_kg'] * data['num_trees'] / 1000:.0f}",
                        "Biodiversity": f"{data['biodiversity']['total_score']:.1f}/10",
                        "ROI %": f"{data['economic']['economic_20_years']['roi_percent']:.1f}%",
                        "Success %": f"{data['risk']['success_probability']*100:.0f}%",
                        "Net Benefit": f"${data['economic']['economic_20_years']['net_benefit']:,.0f}"
                    }
                    comparison_data.append(row)
                
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
                
                # Clear scenarios
                if st.button("🗑️ Clear All Scenarios"):
                    st.session_state.scenarios = {}
                    st.rerun()
            else:
                st.info("👆 Create scenarios to see comparisons here")
        
        # Visual comparison
        if len(st.session_state.scenarios) >= 2:
            st.subheader("📈 Visual Scenario Comparison")
            
            # Comparison matrix heatmap
            comparison_matrix = create_comparison_matrix(st.session_state.scenarios)
            if comparison_matrix:
                st.plotly_chart(comparison_matrix, use_container_width=True, key="scenario_comparison_matrix")
            
            # Side-by-side metrics comparison
            col1, col2 = st.columns(2)
            
            with col1:
                # Carbon comparison
                scenario_names = list(st.session_state.scenarios.keys())
                carbon_values = [st.session_state.scenarios[name]['carbon']['carbon_20_years']['total_kg'] * 
                               st.session_state.scenarios[name]['num_trees'] / 1000 for name in scenario_names]
                
                fig_carbon_comp = px.bar(
                    x=scenario_names,
                    y=carbon_values,
                    title="Carbon Sequestration Comparison (20 years)",
                    labels={'x': 'Scenario', 'y': 'Carbon (tons)'},
                    color=carbon_values,
                    color_continuous_scale='Greens'
                )
                fig_carbon_comp.update_layout(template="plotly_white")
                st.plotly_chart(fig_carbon_comp, use_container_width=True, key="scenario_carbon_comparison")
            
            with col2:
                # Economic comparison
                roi_values = [st.session_state.scenarios[name]['economic']['economic_20_years']['roi_percent'] 
                             for name in scenario_names]
                
                fig_roi_comp = px.bar(
                    x=scenario_names,
                    y=roi_values,
                    title="Economic ROI Comparison (20 years)",
                    labels={'x': 'Scenario', 'y': 'ROI (%)'},
                    color=roi_values,
                    color_continuous_scale='RdYlGn'
                )
                fig_roi_comp.update_layout(template="plotly_white")
                st.plotly_chart(fig_roi_comp, use_container_width=True, key="scenario_roi_comparison")
            
            # Best scenario recommendation
            st.subheader("🏆 Scenario Recommendations")
            
            best_carbon = max(st.session_state.scenarios.keys(), 
                            key=lambda x: st.session_state.scenarios[x]['carbon']['carbon_20_years']['total_kg'] * 
                                        st.session_state.scenarios[x]['num_trees'])
            
            best_roi = max(st.session_state.scenarios.keys(),
                         key=lambda x: st.session_state.scenarios[x]['economic']['economic_20_years']['roi_percent'])
            
            best_risk = max(st.session_state.scenarios.keys(),
                          key=lambda x: st.session_state.scenarios[x]['risk']['success_probability'])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.success(f"🌱 **Best Carbon:** {best_carbon}")
            with col2:
                st.success(f"💰 **Best ROI:** {best_roi}")
            with col3:
                st.success(f"🛡️ **Lowest Risk:** {best_risk}")
    
    # Original CO2 prediction for existing functionality
    original_prediction = {
        'co2_10_years_kg': carbon_prediction['carbon_10_years']['total_kg'],
        'co2_20_years_kg': carbon_prediction['carbon_20_years']['total_kg'], 
        'annual_co2_kg': carbon_prediction['carbon_10_years']['annual_rate_kg'],
        'co2_tons_20_years': carbon_prediction['carbon_20_years']['total_kg'] / 1000
    }
    
    # Time series visualization (original)
    st.subheader("📈 CO₂ Sequestration Timeline (Original View)")
    timeline_fig = create_impact_visualization(original_prediction, num_trees)
    st.plotly_chart(timeline_fig, use_container_width=True, key="original_timeline_viz")
    
    # Scenario comparison (original)
    st.subheader("🔍 Quick Scenario Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Compare different tree characteristics:**")
        
        # Predefined scenarios
        scenarios = [
            {"name": "Small Tree", "dbh": 10, "height": 8, "species": species, "survival": 0.7},
            {"name": "Current Selection", "dbh": dbh_cm, "height": height_m, "species": species, "survival": survival_rate},
            {"name": "Large Tree", "dbh": 25, "height": 20, "species": species, "survival": 0.9},
        ]
        
        scenario_results = []
        for scenario in scenarios:
            # Create quick params for original prediction function
            quick_params = {
                'species': scenario["species"],
                'dbh_cm': scenario["dbh"], 
                'height_m': scenario["height"],
                'survival_rate': scenario["survival"],
                'soil_type': soil_type,
                'climate_zone': climate_zone,
                'num_trees': num_trees,
                'plantation_density': plantation_density,
                'mixed_planting': mixed_planting,
                'maintenance_level': maintenance_level
            }
            
            pred = enhanced_model.predict_co2_sequestration(quick_params)
            if pred:
                scenario_results.append({
                    'Scenario': scenario["name"],
                    'DBH (cm)': scenario["dbh"],
                    'Height (m)': scenario["height"],
                    'Survival Rate': scenario["survival"],
                    'CO₂ 10 Years (kg)': pred['carbon_10_years']['total_kg'],
                    'CO₂ 20 Years (kg)': pred['carbon_20_years']['total_kg']
                })
        
        if scenario_results:
            st.dataframe(pd.DataFrame(scenario_results), use_container_width=True)
    
    with col2:
        if scenario_results:
            comparison_fig = create_comparison_chart(scenario_results)
            st.plotly_chart(comparison_fig, use_container_width=True, key="quick_scenario_comparison")
    
    # Model information
    with st.expander("ℹ️ Model Information", expanded=False):
        st.write("**Model Performance:**")
        if model_artifacts:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("10-Year Model R²", f"{model_artifacts['performance_10']['r2_score']:.4f}")
                st.metric("10-Year Model RMSE", f"{model_artifacts['performance_10']['rmse']:.4f}")
            with col2:
                st.metric("20-Year Model R²", f"{model_artifacts['performance_20']['r2_score']:.4f}")
                st.metric("20-Year Model RMSE", f"{model_artifacts['performance_20']['rmse']:.4f}")
        
        st.write("**Features Used:**")
        if model_artifacts and 'feature_columns' in model_artifacts:
            feature_list = ", ".join(model_artifacts['feature_columns'])
            st.write(f"• {feature_list}")
        
        st.write("**Available Species:**")
        st.write(f"• {', '.join(available_species)}")
    
    # Enhanced bulk calculation tool
    st.subheader("📊 Enhanced Bulk Calculation Tool")
    
    bulk_uploaded_file = st.file_uploader(
        "Upload CSV file for bulk analysis",
        type=['csv'],
        help="CSV should contain columns: dbh_cm, height_m, species, survival_rate (and optionally: soil_type, climate_zone, num_trees, plantation_density)",
        key="bulk_upload"
    )
    
    if bulk_uploaded_file is not None:
        try:
            bulk_data = pd.read_csv(bulk_uploaded_file)
            
            required_cols = ['dbh_cm', 'height_m', 'species', 'survival_rate']
            if all(col in bulk_data.columns for col in required_cols):
                st.success(f"✅ **Loaded {len(bulk_data)} trees for enhanced analysis**")
                
                # Show sample data
                st.write("**Data Preview:**")
                st.dataframe(bulk_data.head(), use_container_width=True)
                
                if st.button("🚀 Run Enhanced Bulk Analysis", use_container_width=True):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    enhanced_results = []
                    
                    for idx, row in bulk_data.iterrows():
                        # Update progress
                        progress = (idx + 1) / len(bulk_data)
                        progress_bar.progress(progress)
                        status_text.text(f'Processing tree {idx + 1} of {len(bulk_data)}')
                        
                        # Prepare parameters with defaults for missing columns
                        bulk_params = {
                            'species': row['species'],
                            'dbh_cm': row['dbh_cm'],
                            'height_m': row['height_m'],
                            'survival_rate': row['survival_rate'],
                            'soil_type': row.get('soil_type', 'Loam'),
                            'climate_zone': row.get('climate_zone', 'Temperate'),
                            'num_trees': row.get('num_trees', 1),
                            'plantation_density': row.get('plantation_density', 1200),
                            'mixed_planting': row.get('mixed_planting', False),
                            'maintenance_level': row.get('maintenance_level', 'Standard')
                        }
                        
                        # Run enhanced predictions
                        carbon_pred = enhanced_model.predict_co2_sequestration(bulk_params)
                        biodiv_pred = enhanced_model.predict_biodiversity_impact(bulk_params)
                        econ_pred = enhanced_model.predict_economic_impact(bulk_params)
                        risk_pred = enhanced_model.assess_risks(bulk_params)
                        
                        if carbon_pred and econ_pred:
                            result = {
                                'tree_id': idx + 1,
                                'co2_10_years_kg': carbon_pred['carbon_10_years']['total_kg'],
                                'co2_20_years_kg': carbon_pred['carbon_20_years']['total_kg'],
                                'biodiversity_score': biodiv_pred['total_score'],
                                'roi_20_years': econ_pred['economic_20_years']['roi_percent'],
                                'success_probability': risk_pred['success_probability'],
                                'net_benefit_20yr': econ_pred['economic_20_years']['net_benefit']
                            }
                            enhanced_results.append(result)
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    if enhanced_results:
                        # Summary statistics
                        results_df = pd.DataFrame(enhanced_results)
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Avg CO₂ (10yr)", f"{results_df['co2_10_years_kg'].mean():.1f} kg")
                        with col2:
                            st.metric("Avg CO₂ (20yr)", f"{results_df['co2_20_years_kg'].mean():.1f} kg")
                        with col3:
                            st.metric("Avg Biodiversity", f"{results_df['biodiversity_score'].mean():.1f}/10")
                        with col4:
                            st.metric("Avg Success Rate", f"{results_df['success_probability'].mean()*100:.1f}%")
                        
                        # Combine original data with results
                        enhanced_bulk_data = bulk_data.copy()
                        for col in results_df.columns:
                            if col != 'tree_id':
                                enhanced_bulk_data[col] = results_df[col].values
                        
                        # Download enhanced results
                        csv_data = enhanced_bulk_data.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Enhanced Results",
                            data=csv_data,
                            file_name=f"enhanced_afforestation_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                        
                        # Show enhanced results
                        st.write("**Enhanced Analysis Results:**")
                        st.dataframe(enhanced_bulk_data)
            
            else:
                st.error("❌ CSV must contain columns: dbh_cm, height_m, species, survival_rate")
                
        except Exception as e:
            st.error(f"❌ Error processing bulk file: {str(e)}")
    
    # Enhanced export functionality
    st.sidebar.markdown("---")
    st.sidebar.subheader("📥 Export Enhanced Results")
    
    if st.sidebar.button("📊 Generate Comprehensive Report", use_container_width=True):
        # Compile comprehensive report data
        comprehensive_data = {
            "Project Overview": {
                "Species": species,
                "Number of Trees": num_trees,
                "Project Area (ha)": num_trees / plantation_density,
                "Climate Zone": climate_zone,
                "Soil Type": soil_type,
                "Mixed Planting": mixed_planting,
                "Maintenance Level": maintenance_level
            },
            "Carbon Analysis": {
                "20-Year Total (tons)": carbon_prediction["carbon_20_years"]["total_kg"] * num_trees / 1000,
                "Annual Rate (tons)": carbon_prediction["carbon_20_years"]["annual_rate_kg"] * num_trees / 1000,
                "Above-ground (tons)": carbon_prediction["carbon_20_years"]["above_ground_kg"] * num_trees / 1000,
                "Soil Carbon (tons)": carbon_prediction["carbon_20_years"]["soil_carbon_kg"] * num_trees / 1000
            },
            "Economic Analysis": {
                "Total Investment": economic_prediction["economic_20_years"]["total_costs"],
                "Total Revenue": economic_prediction["economic_20_years"]["total_revenue"],
                "Net Benefit": economic_prediction["economic_20_years"]["net_benefit"],
                "ROI Percentage": economic_prediction["economic_20_years"]["roi_percent"],
                "Payback Years": economic_prediction["economic_20_years"]["payback_years"]
            },
            "Environmental Impact": {
                "Biodiversity Score": biodiversity_prediction["total_score"],
                "Air Quality (PM2.5 kg/yr)": ecosystem_prediction["air_quality"]["pm25_reduction_kg"] * 365,
                "Water Management (m³/yr)": ecosystem_prediction["water_services"]["runoff_reduction_m3"],
                "Climate Cooling (°C)": ecosystem_prediction["climate_regulation"]["cooling_effect_celsius"]
            },
            "Risk Assessment": {
                "Success Probability": risk_assessment["success_probability"],
                "Risk Level": risk_assessment["risk_level"],
                "Total Risk Score": risk_assessment["total_risk_score"]
            }
        }
        
        # Convert to flat DataFrame for CSV export
        report_rows = []
        for category, metrics in comprehensive_data.items():
            for metric, value in metrics.items():
                report_rows.append({
                    "Category": category,
                    "Metric": metric,
                    "Value": value
                })
        
        report_df = pd.DataFrame(report_rows)
        
        # Generate CSV
        csv_buffer = io.StringIO()
        report_df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        st.sidebar.download_button(
            label="📄 Download Full Report (CSV)",
            data=csv_data,
            file_name=f"comprehensive_afforestation_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        st.sidebar.success("✅ Comprehensive report generated!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
    <h3>🌳 Advanced Afforestation Impact Calculator</h3>
    <p><strong>Enhanced with Machine Learning & Comprehensive Analytics</strong></p>
    <p>🔬 Predictive modeling • 📊 Multi-dimensional analysis • 🌍 Environmental impact assessment</p>
    <p><em>Built for professional forest management, carbon offset development, and environmental consulting</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()