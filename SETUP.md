# Setup Instructions for PCR Interactive App

This guide will help you set up and run the Principal Components Regression (PCR) interactive application on your local machine.

## Prerequisites

- Python 3.8 or higher
- Git (to clone the repository)
- pip (Python package installer)

## Quick Start

### Option 1: Automated Setup (Recommended)

For macOS/Linux:
```bash
# Clone the repository
git clone https://github.com/alameenpandikasala/Principal-component-regression.git
cd Principal-component-regression

# Run the setup script
chmod +x setup.sh
./setup.sh
```

For Windows:
```bash
# Clone the repository
git clone https://github.com/alameenpandikasala/Principal-component-regression.git
cd Principal-component-regression

# Run the setup script
setup.bat
```

### Option 2: Manual Setup

#### Step 1: Clone the Repository
```bash
git clone https://github.com/alameenpandikasala/Principal-component-regression.git
cd Principal-component-regression
```

#### Step 2: Create Virtual Environment

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

#### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Step 4: Run the Interactive App
```bash
python pca_interactive_app.py
```

#### Step 5: Access the App
Open your web browser and navigate to:
```
http://localhost:8050
```

## Application Features

The interactive app allows you to:
- Adjust data generation parameters (samples, predictors, correlation, noise)
- Compare PCR (Principal Components Regression) vs PLS (Partial Least Squares)
- Visualize variance explained by components
- See actual vs predicted plots
- Experiment with different numbers of components

## Deactivating the Virtual Environment

When you're done, you can deactivate the virtual environment:
```bash
deactivate
```

## Troubleshooting

### Port Already in Use
If port 8050 is already in use, you can modify the port in `pca_interactive_app.py`:
```python
# Change the last line from:
app.run(debug=True, host='0.0.0.0', port=8050)
# To:
app.run(debug=True, host='0.0.0.0', port=8051)  # or any other available port
```

### Module Not Found Error
If you get a "Module not found" error, ensure:
1. Your virtual environment is activated (you should see `(venv)` in your terminal)
2. You've installed all requirements: `pip install -r requirements.txt`

### Python Version Issues
Ensure you're using Python 3.8+:
```bash
python --version
```

If you have multiple Python versions, you may need to use `python3` instead of `python`.

## Generating Static Images

If you want to regenerate the static images for the README:
```bash
python image_generator.py
```

## Additional Help

For more information about the project, see the main [README.md](README.md).

For issues or questions, please open an issue on the GitHub repository.

