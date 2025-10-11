import plotly.express as px
import numpy as np
import pandas as pd

# Generate correlated sample data
np.random.seed(42)
n = 100
x1 = np.random.randn(n)
x2 = 2*x1 + np.random.randn(n)*0.5  # Highly correlated with x1
x3 = -1.5*x1 + np.random.randn(n)*0.8  # Negatively correlated

df = pd.DataFrame({
    'X1': x1,
    'X2': x2,
    'X3': x3
})

# Create scatter plot showing multicollinearity
fig = px.scatter(df, x='X1', y='X2', 
                 title='Example: Correlated Predictors (Multicollinearity)',
                 labels={'X1': 'Predictor 1', 'X2': 'Predictor 2'},
                 template='plotly_white')

fig.update_traces(marker=dict(size=8, opacity=0.6))
fig.update_layout(width=700, height=500)

# Save as HTML
fig.write_html('multicollinearity_example.html', include_plotlyjs='cdn')
# Save as PNG for README
fig.write_image('multicollinearity_example.png', width=700, height=500, scale=2)


from sklearn.decomposition import PCA
import plotly.graph_objects as go

# Perform PCA on the sample data
pca = PCA()
pca.fit(df[['X1', 'X2', 'X3']])

# Get explained variance
explained_var = pca.explained_variance_ratio_ * 100
cumulative_var = np.cumsum(explained_var)

# Create interactive scree plot
fig = go.Figure()

# Bar chart for individual explained variance
fig.add_trace(go.Bar(
    x=['PC1', 'PC2', 'PC3'],
    y=explained_var,
    name='Individual Variance',
    marker_color='steelblue',
    text=[f'{val:.1f}%' for val in explained_var],
    textposition='outside'
))

# Line plot for cumulative variance
fig.add_trace(go.Scatter(
    x=['PC1', 'PC2', 'PC3'],
    y=cumulative_var,
    name='Cumulative Variance',
    mode='lines+markers',
    line=dict(color='red', width=2),
    marker=dict(size=10),
    yaxis='y2'
))

fig.update_layout(
    title='Scree Plot: Explained Variance by Principal Components',
    xaxis_title='Principal Component',
    yaxis_title='Explained Variance (%)',
    yaxis2=dict(
        title='Cumulative Variance (%)',
        overlaying='y',
        side='right'
    ),
    template='plotly_white',
    width=750,
    height=500,
    hovermode='x unified'
)

fig.write_html('scree_plot.html', include_plotlyjs='cdn')
fig.write_image('scree_plot.png', width=750, height=500, scale=2)

from sklearn.preprocessing import StandardScaler

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Perform PCA with 2 components for visualization
pca_2d = PCA(n_components=2)
components_2d = pca_2d.fit_transform(X_scaled)

# Create DataFrame for plotting
pca_df = pd.DataFrame(
    data=components_2d,
    columns=['PC1', 'PC2']
)

# Create interactive scatter plot
fig = px.scatter(
    pca_df, 
    x='PC1', 
    y='PC2',
    title=f'Data Projected onto First Two Principal Components<br>' + 
          f'(Explains {pca_2d.explained_variance_ratio_.sum()*100:.1f}% of variance)',
    labels={'PC1': f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)',
            'PC2': f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)'},
    template='plotly_white'
)

# Add arrows showing eigenvector directions
for i, (comp, var) in enumerate(zip(pca_2d.components_, pca_2d.explained_variance_)):
    fig.add_annotation(
        ax=0, ay=0,
        axref='x', ayref='y',
        x=comp[0]*var*3, y=comp[1]*var*3,
        xref='x', yref='y',
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor='red',
        text=f'v{i+1}'
    )

fig.update_traces(marker=dict(size=8, opacity=0.7))
fig.update_layout(width=750, height=600)

fig.write_html('pca_projection.html', include_plotlyjs='cdn')
fig.write_image('pca_projection.png', width=750, height=600, scale=2)

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# Generate response variable
y = 3*df['X1'] + 2*df['X2'] - 1.5*df['X3'] + np.random.randn(n)*2

# Compare different numbers of components
n_components_list = range(1, 4)
cv_scores = []

for n_comp in n_components_list:
    pca_temp = PCA(n_components=n_comp)
    X_pca = pca_temp.fit_transform(X_scaled)
    
    lr = LinearRegression()
    scores = cross_val_score(lr, X_pca, y, cv=5, scoring='r2')
    cv_scores.append(scores.mean())

# Create interactive line plot
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=list(n_components_list),
    y=cv_scores,
    mode='lines+markers',
    marker=dict(size=12, color='steelblue'),
    line=dict(width=3),
    hovertemplate='Components: %{x}<br>R² Score: %{y:.4f}<extra></extra>'
))

fig.update_layout(
    title='Cross-Validation Performance vs Number of Principal Components',
    xaxis_title='Number of Principal Components (k)',
    yaxis_title='Cross-Validated R² Score',
    template='plotly_white',
    width=750,
    height=500,
    xaxis=dict(tickmode='linear', tick0=1, dtick=1)
)

fig.add_annotation(
    x=cv_scores.index(max(cv_scores)) + 1,
    y=max(cv_scores),
    text=f'Optimal k={cv_scores.index(max(cv_scores)) + 1}',
    showarrow=True,
    arrowhead=2,
    bgcolor='yellow',
    opacity=0.7
)

fig.write_html('pcr_performance.html', include_plotlyjs='cdn')
fig.write_image('pcr_performance.png', width=750, height=500, scale=2)
