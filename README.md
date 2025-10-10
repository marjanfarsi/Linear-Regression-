# Principal Component Analysis - Interactive Demo

An interactive web application comparing **Principal Components Regression (PCR)** and **Partial Least Squares (PLS)** regression methods using synthetic data.

## Features

- **Interactive Data Generation**: Adjust sample size, number of predictors, correlation, and noise levels
- **Real-time Visualization**: See how PCR and PLS behave with different parameters
- **Comparative Analysis**: Side-by-side comparison of PCR vs PLS performance
- **Educational Write-ups**: Each section includes explanations of the methodology

## Technology Stack

- **Dash** (instead of Streamlit for better hosting capabilities)
- **Plotly** for interactive visualizations
- **scikit-learn** for PCA and PLS implementations
- **NumPy & Pandas** for data manipulation

## Installation

1. Clone this repository:
```bash
git clone https://github.com/alameenp/Principal_component_analysis.git
cd Principal_component_analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the App

Run the application with:
```bash
python pca_app.py
```

Then open your browser and navigate to:
```
http://localhost:8050
```

## Why Dash Instead of Streamlit?

- **Better for Production**: Dash is built on Flask and is more production-ready
- **No Timeout Issues**: Unlike Streamlit, Dash doesn't have hosting timeout problems
- **More Flexible**: Better control over layout and callbacks
- **Enterprise Support**: Widely used in production environments

## Deployment Options

Dash apps can be easily deployed to:
- **Heroku**
- **AWS Elastic Beanstalk**
- **Google Cloud Platform**
- **Azure App Service**
- **Dash Enterprise** (commercial solution)
- **PythonAnywhere**
- **Render**

## How to Use

1. **Adjust Data Parameters**: Use the sliders on the left sidebar to:
   - Change the number of samples (n)
   - Adjust the number of predictors (p)
   - Modify correlation between predictors
   - Set noise level

2. **Set Component Numbers**: 
   - PCR Components (m): Number of principal components to use
   - PLS Components (m): Number of PLS components to use

3. **Generate Data**: Click the "Generate New Data" button to create new synthetic dataset

4. **Analyze Results**:
   - View scree plots showing variance explained
   - Compare actual vs predicted scatter plots
   - Observe how different parameters affect model performance

## Understanding the Methods

### PCR (Principal Components Regression)
- First performs PCA on X (ignoring y)
- Finds directions of maximum variance
- Then regresses y on the principal components
- Good when predictors are highly correlated

### PLS (Partial Least Squares)
- Finds directions that maximize covariance with y
- Considers both X and y simultaneously
- Often performs better with fewer components
- Especially useful when signal in y lies in low-variance directions of X

## License

MIT License

## Author

Alameen Pandikasala

