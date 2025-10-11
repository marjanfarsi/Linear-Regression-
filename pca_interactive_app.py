# pcr_pls_demo.py
# Interactive demo of Principal Components Regression (PCR) and Partial Least Squares (PLS)
# using Dash framework (better for hosting than Streamlit)

import dash
from dash import dcc, html, Input, Output, State
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
import plotly.express as px
import plotly.graph_objects as go

# Initialize the Dash app
app = dash.Dash(__name__)
app.title = "PCR vs PLS Interactive Demo"
# Define the layout
app.layout = html.Div([
    # Title bar
    html.Div([
        html.H1("PCR vs PLS Interactive Demonstration", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'margin': '0', 'padding': '20px'})
    ], style={'backgroundColor': '#ffffff', 'borderBottom': '2px solid #3498db'}),
    
    # Main container with sidebar and content
    html.Div([
        # Sidebar for controls
        html.Div([
            html.H3("Data Generation Controls", style={'marginBottom': 20}),
            html.P("Adjust the sliders below to generate a synthetic dataset:"),
            html.Ul([
                html.Li("Samples (n): number of observations"),
                html.Li("Predictors (p): dimensionality of X"),
                html.Li("Correlation factor: pairwise correlation among X columns"),
                html.Li("Noise level: standard deviation of added Gaussian noise"),
            ]),
            
            html.Div([
                html.Label("Samples (n):"),
                dcc.Slider(id='n-slider', min=50, max=500, step=10, value=200, 
                          marks={50: '50', 200: '200', 500: '500'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Div([
                html.Label("Predictors (p):"),
                dcc.Slider(id='p-slider', min=5, max=50, step=1, value=10,
                          marks={5: '5', 25: '25', 50: '50'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Div([
                html.Label("Correlation factor:"),
                dcc.Slider(id='corr-slider', min=0.0, max=0.9, step=0.1, value=0.5,
                          marks={0: '0', 0.5: '0.5', 0.9: '0.9'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Div([
                html.Label("Noise level:"),
                dcc.Slider(id='noise-slider', min=0.0, max=1.0, step=0.1, value=0.3,
                          marks={0: '0', 0.5: '0.5', 1.0: '1.0'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Div([
                html.Label("PCR Components (m):"),
                dcc.Slider(id='m-pcr-slider', min=1, max=10, step=1, value=2,
                          marks={1: '1', 5: '5', 10: '10'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Div([
                html.Label("PLS Components (m):"),
                dcc.Slider(id='m-pls-slider', min=1, max=10, step=1, value=2,
                          marks={1: '1', 5: '5', 10: '10'},
                          tooltip={"placement": "bottom", "always_visible": True}),
            ], style={'marginBottom': 20}),
            
            html.Button('Generate New Data', id='generate-button', n_clicks=0,
                       style={'width': '100%', 'padding': '10px', 'backgroundColor': '#3498db', 
                              'color': 'white', 'border': 'none', 'borderRadius': '5px',
                              'cursor': 'pointer', 'fontSize': '16px'}),
            
        ], style={
            'width': '25%', 
            'float': 'left', 
            'padding': '20px',
            'backgroundColor': '#ecf0f1',
            'minHeight': 'calc(100vh - 80px)',
            'overflowY': 'auto',
            'boxSizing': 'border-box'
        }),
        
        # Main content area
        html.Div([
            # Data table
            html.Div([
                html.H3("Sample of Generated Data"),
                html.Div(id='data-table')
            ], style={'marginBottom': 30}),
            
            # PCR Section
            html.Div([
                html.H2("Principal Components Regression (PCR)", 
                       style={'color': '#2980b9', 'borderBottom': '2px solid #2980b9'}),
                html.P([
                    html.Strong("Write-up: "),
                    "PCR first finds the directions in X that capture the most variance (PCA), ",
                    "ignoring y, then regresses y on those m principal components. ",
                    "Use the slider to choose how many components m to include."
                ]),
                
                html.H4("PCR Scree Plot"),
                html.P([
                    "This bar chart shows the proportion of total variance in X explained by each principal component. ",
                    "Higher bars mean that component captures more of X's variance."
                ]),
                dcc.Graph(id='pcr-scree-plot'),
                
                html.H4("PCR: Actual vs. Predicted"),
                html.P([
                    "Scatter plot comparing true y values (x-axis) to PCR's predictions (y-axis). ",
                    "The dashed line is y = ŷ; points close to it indicate good predictions."
                ]),
                dcc.Graph(id='pcr-pred-plot'),
            ], style={'marginBottom': 40}),
            
            # PLS Section
            html.Div([
                html.H2("Partial Least Squares (PLS)", 
                       style={'color': '#27ae60', 'borderBottom': '2px solid #27ae60'}),
                html.P([
                    html.Strong("Write-up: "),
                    "PLS finds directions in X that maximize covariance with y, then regresses simultaneously. ",
                    "This often leads to better prediction with fewer components when the signal in y lies in low-variance directions of X."
                ]),
                
                html.H4("PLS: Covariance² with y per Component"),
                html.P([
                    "For each PLS component, this bar plot shows the squared covariance between the component scores and y. ",
                    "Larger values indicate a stronger predictive relationship captured by that component."
                ]),
                dcc.Graph(id='pls-cov-plot'),
                
                html.H4("PLS: Actual vs. Predicted"),
                html.P([
                    "Scatter plot comparing true y values (x-axis) to PLS's predictions (y-axis). ",
                    "The dashed identity line highlights perfect prediction; points near it indicate good fit."
                ]),
                dcc.Graph(id='pls-pred-plot'),
            ], style={'marginBottom': 40}),
            
            # Summary
            html.Div([
                html.H3("Summary"),
                html.Ul([
                    html.Li("PCR emphasizes capturing maximum variance in X, then predicts y."),
                    html.Li("PLS emphasizes capturing maximum covariance with y directly."),
                ]),
                html.P("Use the controls on the left to see how predictions and component behavior change as you vary m, data correlation, and noise.")
            ], style={'backgroundColor': '#f8f9fa', 'padding': '20px', 'borderRadius': '5px'})
            
        ], style={
            'width': '70%', 
            'float': 'right', 
            'padding': '20px'
        })
    ], style={'width': '100%', 'display': 'inline-block', 'overflow': 'auto'})
])

# Store for generated data
@app.callback(
    [Output('data-table', 'children'),
     Output('pcr-scree-plot', 'figure'),
     Output('pcr-pred-plot', 'figure'),
     Output('pls-cov-plot', 'figure'),
     Output('pls-pred-plot', 'figure')],
    [Input('generate-button', 'n_clicks')],
    [State('n-slider', 'value'),
     State('p-slider', 'value'),
     State('corr-slider', 'value'),
     State('noise-slider', 'value'),
     State('m-pcr-slider', 'value'),
     State('m-pls-slider', 'value')]
)
def update_all(n_clicks, n, p, corr, noise, m_pcr, m_pls):
    # Ensure m values don't exceed limits
    m_pcr = min(m_pcr, min(n-1, p))
    m_pls = min(m_pls, min(n-1, p))
    
    # Generate synthetic data
    np.random.seed(n_clicks)  # For reproducibility per click
    mean = np.zeros(p)
    cov = corr * np.ones((p, p)) + (1 - corr) * np.eye(p)
    X = np.random.multivariate_normal(mean, cov, size=n)
    
    true_w = np.random.randn(p)
    y = X.dot(true_w) + noise * np.random.randn(n)
    
    # Create data table
    df = pd.DataFrame(X[:5], columns=[f'x{i+1}' for i in range(p)])
    df['y'] = y[:5]
    
    table = html.Table([
        html.Thead(html.Tr([html.Th(col) for col in df.columns])),
        html.Tbody([
            html.Tr([html.Td(f"{df.iloc[i][col]:.3f}") for col in df.columns])
            for i in range(len(df))
        ])
    ], style={'width': '100%', 'border': '1px solid #ddd', 'borderCollapse': 'collapse'})
    
    # PCR
    pca = PCA(n_components=m_pcr)
    T_pcr = pca.fit_transform(X)
    reg = LinearRegression()
    reg.fit(T_pcr, y)
    y_pred_pcr = reg.predict(T_pcr)
    
    # PCR Scree plot
    fig_pcr_scree = px.bar(
        x=list(range(1, m_pcr+1)),
        y=pca.explained_variance_ratio_,
        labels={'x': 'Component Index', 'y': 'Explained Variance Ratio'},
        title='PCR: Variance Explained by Each Principal Component'
    )
    fig_pcr_scree.update_traces(marker_color='#3498db')
    
    # PCR prediction plot
    fig_pcr_pred = px.scatter(
        x=y, y=y_pred_pcr,
        labels={'x': 'Actual y', 'y': 'Predicted y'},
        title='PCR: Actual vs Predicted'
    )
    fig_pcr_pred.add_shape(
        type='line', x0=min(y), y0=min(y), x1=max(y), y1=max(y),
        line=dict(dash='dash', color='gray')
    )
    fig_pcr_pred.update_traces(marker_color='#3498db')
    
    # PLS
    pls = PLSRegression(n_components=m_pls)
    pls.fit(X, y)
    y_pred_pls = pls.predict(X).ravel()
    
    # PLS covariance plot
    covs = [(pls.x_scores_[:, k].T @ y)**2 for k in range(m_pls)]
    fig_pls_cov = px.bar(
        x=list(range(1, m_pls+1)),
        y=covs,
        labels={'x': 'PLS Component', 'y': '(Covariance with y)²'},
        title='PLS: Squared Covariance of Each Component with y'
    )
    fig_pls_cov.update_traces(marker_color='#27ae60')
    
    # PLS prediction plot
    fig_pls_pred = px.scatter(
        x=y, y=y_pred_pls,
        labels={'x': 'Actual y', 'y': 'Predicted y'},
        title='PLS: Actual vs Predicted'
    )
    fig_pls_pred.add_shape(
        type='line', x0=min(y), y0=min(y), x1=max(y), y1=max(y),
        line=dict(dash='dash', color='gray')
    )
    fig_pls_pred.update_traces(marker_color='#27ae60')
    
    return table, fig_pcr_scree, fig_pcr_pred, fig_pls_cov, fig_pls_pred

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8050)