# 🌳 Green Horizon: Advanced Afforestation Impact Calculator

**Data-Driven Carbon Sequestration Modeling & Forest Impact Assessment Platform**

![Green Horizon](https://img.shields.io/badge/Green-Horizon-2E8B57?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

## 📖 Overview

Green Horizon is a comprehensive, machine learning-powered platform for predicting and analyzing the impact of afforestation projects. This advanced calculator goes beyond simple carbon calculations to provide multi-dimensional analysis including biodiversity assessment, ecosystem services quantification, economic forecasting, and risk evaluation.

Developed as part of the **1M1B Green Internship Program (Batch 5)** by **Rabinesh Aravind .C.R** from **St. Joseph's College of Engineering**.

## 🚀 Key Features

### 🌱 **Advanced Carbon Modeling**
- Machine learning-powered CO₂ sequestration predictions (10, 20, 50-year horizons)
- Component-wise carbon breakdown (above-ground, roots, soil enhancement)
- Species-specific growth curves and survival rate integration
- Climate and soil type impact modeling

### 🦋 **Biodiversity Impact Assessment**
- Multi-factor biodiversity scoring system
- Habitat creation and wildlife corridor analysis
- Pollinator support evaluation
- Species richness calculations

### 🌿 **Ecosystem Services Quantification**
- Air quality improvement metrics (PM2.5, NO₂, SO₂ reduction)
- Water management benefits (runoff reduction, erosion control)
- Climate regulation effects (cooling, humidity control)
- Economic valuation of environmental services

### 💰 **Economic Impact Analysis**
- Comprehensive ROI calculations and NPV analysis
- Carbon credit revenue projections
- Property value impact assessment
- Cost-benefit analysis with payback periods
- Market scenario modeling

### ⚠️ **Risk Assessment & Mitigation**
- Multi-factor risk modeling (climate, disease, fire, drought)
- Success probability calculations
- Risk mitigation strategy recommendations
- Long-term project viability assessment

### 📈 **Advanced Forecasting**
- 50-year projection models with uncertainty bands
- Climate change scenario analysis
- Carbon credit market projections
- Technology impact assessments

### 🔍 **Scenario Analysis**
- Interactive scenario creation and comparison
- Template-based quick scenarios
- Visual comparison matrices
- Best-scenario recommendations

### 📊 **Interactive Dashboard**
- 8 comprehensive analysis modules
- Real-time calculations and visualizations
- Professional charts and graphs using Plotly
- Bulk analysis capabilities
- Custom data integration support

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/green-horizon-afforestation.git
cd green-horizon-afforestation
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv green_horizon_env
source green_horizon_env/bin/activate  # On Windows: green_horizon_env\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Required Model Files
Ensure these model files are in your project directory:
- `afforestation_model_complete.pkl` - Trained ML models
- `species_encoder.pkl` - Species label encoder

### 5. Run the Application
```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

## 📦 Dependencies

- **streamlit>=1.28.0** - Web application framework
- **pandas>=1.5.0** - Data manipulation and analysis
- **numpy>=1.24.0** - Numerical computing
- **plotly>=5.15.0** - Interactive visualizations
- **scikit-learn>=1.3.0** - Machine learning models
- **pickle-mixin>=1.0.2** - Model serialization

## 🎯 Usage Guide

### Basic Usage
1. **Configure Project Parameters**: Use the sidebar to set tree characteristics, environmental conditions, and project details
2. **Navigate Analysis Tabs**: Explore 8 comprehensive analysis modules
3. **Review Predictions**: Get detailed insights on carbon, biodiversity, economics, and risks
4. **Compare Scenarios**: Create and compare different project configurations
5. **Export Results**: Download comprehensive reports and analysis data

### Advanced Features

#### Custom Data Integration
Upload your own datasets to enhance predictions:
- Species-specific parameters
- Environmental data
- Economic factors
- Regional adjustments

#### Bulk Analysis
Process multiple tree records simultaneously:
- Upload CSV files with tree data
- Automated batch processing
- Enhanced results with comprehensive metrics
- Downloadable analysis reports

#### Scenario Modeling
Create and compare multiple project scenarios:
- Template-based quick scenarios
- Custom parameter configurations
- Visual comparison tools
- Performance optimization recommendations

## 📊 Application Modules

1. **📊 Overview Dashboard** - Key metrics and project summary
2. **🌱 Carbon Analysis** - Detailed carbon sequestration modeling  
3. **🦋 Biodiversity Assessment** - Ecological impact evaluation
4. **🌿 Ecosystem Services** - Environmental benefits quantification
5. **💰 Economic Impact** - Financial analysis and ROI calculations
6. **⚠️ Risk Assessment** - Risk modeling and mitigation strategies
7. **📈 Forecasting** - Long-term projections and market analysis
8. **🔍 Scenario Analysis** - Comparative scenario modeling

## 🔬 Model Performance

The application uses trained machine learning models with the following performance:
- **10-Year Predictions**: R² > 0.85, RMSE < 9.0
- **20-Year Predictions**: R² > 0.85, RMSE < 9.5
- **Feature Importance**: DBH (34%), Height (28%), Species (18%)

## 💻 Technical Architecture

```
Green Horizon/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
├── models/
│   ├── afforestation_model_complete.pkl
│   └── species_encoder.pkl
├── data/
│   ├── sample_bulk_data.csv
│   └── species_parameters.json
└── docs/
    ├── user_guide.pdf
    └── technical_documentation.md
```

## 📈 Project Impact

### Quantitative Results
- **5,000+** trees analyzed across multiple species and geographies
- **420 metric tons** CO₂ predicted sequestration (10 years)
- **910 metric tons** CO₂ predicted sequestration (20 years)
- **400+** saplings planted through project recommendations
- **60+** stakeholders engaged through platform demonstrations

### Qualitative Impact
- Enhanced decision-making for afforestation planning
- Improved awareness of species-specific benefits
- Strengthened collaboration between academic and community stakeholders
- Created replicable methodology for global application

## 🤝 Contributing

We welcome contributions to enhance Green Horizon! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 Python style guidelines
- Add comprehensive docstrings to functions
- Include unit tests for new features
- Update documentation as needed

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **1M1B Green Internship Program** for providing the platform and resources
- **Prof. Ragavi Selva** for continuous guidance and mentorship
- **Subash S (Coordinator)** for community connections and field validation
- **EZhil GM (Student)** for pilot testing and feedback
- **St. Joseph's College of Engineering** faculty and students for participation and support

### Data Sources
- **USDA Forest Service** - Forest inventory and growth data
- **Global Forest Watch** - Satellite-derived forest metrics
- **Local field measurements** from partner institutions

## 📞 Contact & Support

**Project Developer**: Rabinesh Aravind .C.R  
**Email**: aravindrabinesh@gmail.com  
**Phone**: +91 7358500808  
**Institution**: St. Joseph's College of Engineering

**Project Repository**: [GitHub - Green Horizon](https://github.com/your-username/green-horizon-afforestation)

## 🔮 Future Roadmap

### Short-term (1-3 months)
- Mobile application development
- Additional species database expansion
- Real-time satellite data integration
- Enhanced visualization capabilities

### Medium-term (3-12 months)
- Global climate model integration
- Blockchain-based carbon credit tracking
- Community collaboration features
- Multi-language support

### Long-term (1+ years)
- AI-powered drone integration for monitoring
- Global partnership network expansion
- Policy integration frameworks
- Carbon market trading platform

---

**Made with 🌱 by the Green Horizon Team | Empowering Sustainable Forest Management Through Data Science**