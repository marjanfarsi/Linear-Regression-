
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    st.set_page_config(
        page_title="Interactive PCA Visualization",
        page_icon="📊",
        layout="wide"
    )

    st.title("🔍 Interactive Principal Component Analysis")
    st.markdown("""
    Upload your dataset or use sample data to explore Principal Component Analysis (PCA).
    This tool will help you understand how PCA reduces dimensionality while preserving variance.
    """)

    # Sidebar for data input
    st.sidebar.header("Data Input")
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Upload CSV File", "Use Sample Dataset"]
    )

    df = None
    target_col = None

    if data_source == "Upload CSV File":
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file", 
            type=['csv'],
            help="Upload a CSV file with numerical features"
        )

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.sidebar.success(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")

                # Let user select target column (optional)
                columns = list(df.columns)
                target_col = st.sidebar.selectbox(
                    "Select target/label column (optional):",
                    ["None"] + columns,
                    help="Select a column for coloring points in visualizations"
                )
                if target_col == "None":
                    target_col = None

            except Exception as e:
                st.sidebar.error(f"Error loading file: {e}")
                return

    else:  # Sample datasets
        dataset_choice = st.sidebar.selectbox(
            "Choose sample dataset:",
            ["Iris", "Wine", "Breast Cancer"]
        )

        if dataset_choice == "Iris":
            data = load_iris()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            target_col = 'target'
        elif dataset_choice == "Wine":
            data = load_wine()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            target_col = 'target'
        else:  # Breast Cancer
            data = load_breast_cancer()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            target_col = 'target'

    if df is None:
        st.info("Please upload a CSV file or select a sample dataset to begin.")
        return

    # Display basic info about the dataset
    st.header("📋 Dataset Overview")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        numerical_cols = df.select_dtypes(include=[np.number]).shape[1]
        st.metric("Numerical Columns", numerical_cols)

    # Show first few rows
    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    # Select features for PCA
    st.header("⚙️ PCA Configuration")

    # Get numerical columns only
    numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col and target_col in numerical_columns:
        numerical_columns.remove(target_col)

    if len(numerical_columns) < 2:
        st.error("Need at least 2 numerical features to perform PCA")
        return

    col1, col2 = st.columns(2)

    with col1:
        selected_features = st.multiselect(
            "Select features for PCA:",
            numerical_columns,
            default=numerical_columns[:min(10, len(numerical_columns))],
            help="Select numerical features to include in PCA analysis"
        )

    with col2:
        n_components = st.slider(
            "Number of components:",
            min_value=2,
            max_value=min(len(selected_features), df.shape[0]) if selected_features else 2,
            value=min(3, len(selected_features)) if selected_features else 2,
            help="Number of principal components to compute"
        )

    standardize = st.checkbox(
        "Standardize features", 
        value=True,
        help="Recommended when features have different scales"
    )

    if not selected_features:
        st.warning("Please select at least 2 features to perform PCA")
        return

    if len(selected_features) < 2:
        st.error("Please select at least 2 features for PCA")
        return

    # Perform PCA
    try:
        # Prepare data
        X = df[selected_features].copy()

        # Handle missing values
        if X.isnull().sum().sum() > 0:
            st.warning("Found missing values. Filling with column means.")
            X = X.fillna(X.mean())

        # Standardize if requested
        if standardize:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=selected_features)
        else:
            X_scaled = X

        # Fit PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)

        # Create PCA dataframe
        pca_columns = [f'PC{i+1}' for i in range(n_components)]
        df_pca = pd.DataFrame(X_pca, columns=pca_columns)

        # Add target if available
        if target_col and target_col in df.columns:
            df_pca[target_col] = df[target_col].values

        # Display PCA results
        st.header("📊 PCA Results")

        # Explained variance
        explained_var = pca.explained_variance_ratio_
        cumulative_var = np.cumsum(explained_var)

        col1, col2 = st.columns(2)

        with col1:
            # Explained variance plot
            fig_var = go.Figure()

            fig_var.add_trace(go.Bar(
                x=pca_columns,
                y=explained_var * 100,
                name='Individual',
                marker_color='lightblue'
            ))

            fig_var.add_trace(go.Scatter(
                x=pca_columns,
                y=cumulative_var * 100,
                mode='lines+markers',
                name='Cumulative',
                line=dict(color='red', width=3),
                marker=dict(size=8)
            ))

            fig_var.update_layout(
                title="Explained Variance by Principal Component",
                xaxis_title="Principal Component",
                yaxis_title="Explained Variance (%)",
                showlegend=True
            )

            st.plotly_chart(fig_var, use_container_width=True)

        with col2:
            # Display variance metrics
            st.subheader("Variance Explained")
            for i, (var, cum_var) in enumerate(zip(explained_var, cumulative_var)):
                st.write(f"**PC{i+1}:** {var:.1%} (Cumulative: {cum_var:.1%})")

            st.write(f"**Total variance explained by {n_components} components:** {cumulative_var[-1]:.1%}")

        # PCA Scatter Plot
        st.subheader("Principal Components Visualization")

        if n_components >= 2:
            # 2D scatter plot
            if target_col and target_col in df_pca.columns:
                fig_scatter = px.scatter(
                    df_pca, 
                    x='PC1', 
                    y='PC2',
                    color=target_col,
                    title="PC1 vs PC2",
                    labels={'PC1': f'PC1 ({explained_var[0]:.1%})', 
                           'PC2': f'PC2 ({explained_var[1]:.1%})'}
                )
            else:
                fig_scatter = px.scatter(
                    df_pca, 
                    x='PC1', 
                    y='PC2',
                    title="PC1 vs PC2",
                    labels={'PC1': f'PC1 ({explained_var[0]:.1%})', 
                           'PC2': f'PC2 ({explained_var[1]:.1%})'}
                )

            st.plotly_chart(fig_scatter, use_container_width=True)

        if n_components >= 3:
            # 3D scatter plot
            if target_col and target_col in df_pca.columns:
                fig_3d = px.scatter_3d(
                    df_pca,
                    x='PC1', 
                    y='PC2', 
                    z='PC3',
                    color=target_col,
                    title="3D PCA Visualization",
                    labels={'PC1': f'PC1 ({explained_var[0]:.1%})', 
                           'PC2': f'PC2 ({explained_var[1]:.1%})',
                           'PC3': f'PC3 ({explained_var[2]:.1%})'}
                )
            else:
                fig_3d = px.scatter_3d(
                    df_pca,
                    x='PC1', 
                    y='PC2', 
                    z='PC3',
                    title="3D PCA Visualization",
                    labels={'PC1': f'PC1 ({explained_var[0]:.1%})', 
                           'PC2': f'PC2 ({explained_var[1]:.1%})',
                           'PC3': f'PC3 ({explained_var[2]:.1%})'}
                )

            st.plotly_chart(fig_3d, use_container_width=True)

        # Component loadings
        st.subheader("Principal Component Loadings")

        # Create loadings dataframe
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=pca_columns,
            index=selected_features
        )

        # Display loadings as heatmap
        fig_loadings = px.imshow(
            loadings.T,
            labels=dict(x="Original Features", y="Principal Components", color="Loading"),
            title="Feature Loadings for Each Principal Component",
            aspect="auto"
        )
        fig_loadings.update_xaxis(side="bottom")

        st.plotly_chart(fig_loadings, use_container_width=True)

        # Show loadings table
        st.write("**Loadings Table:**")
        st.dataframe(loadings.round(3))

        # Biplot (for 2D case)
        if n_components >= 2:
            st.subheader("PCA Biplot")

            # Create biplot
            fig_biplot = go.Figure()

            # Add data points
            if target_col and target_col in df_pca.columns:
                unique_targets = df_pca[target_col].unique()
                colors = px.colors.qualitative.Set1[:len(unique_targets)]

                for i, target_val in enumerate(unique_targets):
                    mask = df_pca[target_col] == target_val
                    fig_biplot.add_trace(go.Scatter(
                        x=df_pca.loc[mask, 'PC1'],
                        y=df_pca.loc[mask, 'PC2'],
                        mode='markers',
                        name=f'{target_col}={target_val}',
                        marker=dict(color=colors[i % len(colors)])
                    ))
            else:
                fig_biplot.add_trace(go.Scatter(
                    x=df_pca['PC1'],
                    y=df_pca['PC2'],
                    mode='markers',
                    name='Data points',
                    marker=dict(color='lightblue')
                ))

            # Add feature vectors
            scale_factor = 3  # Scale factor for visibility
            for i, feature in enumerate(selected_features):
                fig_biplot.add_trace(go.Scatter(
                    x=[0, loadings.loc[feature, 'PC1'] * scale_factor],
                    y=[0, loadings.loc[feature, 'PC2'] * scale_factor],
                    mode='lines+text',
                    name=feature,
                    text=['', feature],
                    textposition='top center',
                    line=dict(color='red', width=2),
                    showlegend=False
                ))

            fig_biplot.update_layout(
                title="PCA Biplot (Data Points + Feature Vectors)",
                xaxis_title=f'PC1 ({explained_var[0]:.1%})',
                yaxis_title=f'PC2 ({explained_var[1]:.1%})',
                showlegend=True
            )

            st.plotly_chart(fig_biplot, use_container_width=True)

        # Download transformed data
        st.header("💾 Download Results")

        col1, col2 = st.columns(2)

        with col1:
            # Download PCA transformed data
            csv_pca = df_pca.to_csv(index=False)
            st.download_button(
                label="Download PCA Transformed Data",
                data=csv_pca,
                file_name="pca_transformed_data.csv",
                mime="text/csv"
            )

        with col2:
            # Download loadings
            csv_loadings = loadings.to_csv()
            st.download_button(
                label="Download Component Loadings",
                data=csv_loadings,
                file_name="pca_loadings.csv",
                mime="text/csv"
            )

        # Technical details
        with st.expander("🔧 Technical Details"):
            st.write("**PCA Parameters:**")
            st.write(f"- Features used: {len(selected_features)}")
            st.write(f"- Components computed: {n_components}")
            st.write(f"- Standardization: {'Yes' if standardize else 'No'}")
            st.write(f"- Total samples: {X.shape[0]}")

            st.write("**Singular Values:**")
            st.write(pca.singular_values_)

            st.write("**Explained Variance:**")
            st.write(pca.explained_variance_)

            if hasattr(pca, 'noise_variance_'):
                st.write(f"**Noise Variance:** {pca.noise_variance_}")

    except Exception as e:
        st.error(f"Error performing PCA: {e}")
        st.write("Please check your data and try again.")

if __name__ == "__main__":
    main()
