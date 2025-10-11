# Principal Component Regression and Partial Least Squares
###### Written by: Andrew Lim, Marjan Farsi, Al Ameen Pandikasala 

We have created an accompanying interactive dashboard to explore PCR and PLS in depth.

[PCR vs PLS Dashboard](https://pcr-interactive-app-626042071082.us-central1.run.app/)

---

## Introduction
In an ideal world, as data scientists creating regression models, we would be able to plug in predictors into our model and obtain stable and reliable estimates as a result. However, in practice, real data tends to be messy and predictors often overlap in the information they carry which can lead to multicollinearity that destabilizes our model's estimates leading to unreliable results. When predictors are highly correlated, Principal Components Regression (PCR) and Partial Least Squares (PLS) helps us stabilize these models by transforming multicolinear predictors into uncorrelated components before fitting. 

<div align="center">
  <a href="https://alameenpandikasala.github.io/Principal-component-regression/multicollinearity_example.html">
    <img src="multicollinearity_example.png" alt="Multicollinearity Example" width="500"/>
  </a>
  <br>
  <em>Fig 1. Illustration of strong correlation between predictors</em>
</div>

## PCA Process
How does PCR actually work? The first step of PCR starts by applying Principal Component Analysis (PCA) to the predictor matrix (also known as the design matrix) called $$X$$, the goal here is to find new uncorrelated variables which we call principal components. In other words, we can think of PCA as a linear transformation applied to our $$X$$ matrix which gives us our new principal components. 

The idea is to find directions in the vector space where the data varies the most, these directions represent the strongest patterns almost like the "axes" of variation. 
To apply PCA, we start with a centered predictor matrix $$X$$, where each of the column means are equal to zero. Then we compute the sample covariance matrix of $$X$$ called $$S$$, which is similar to calculating variance($$X$$). This can be computed by using the formula:

$$
S = \frac{1}{n-1} X^{\top} X
$$

Which yields a matrix such as: 

$$
S =
\begin{bmatrix}
\mathrm{Var}(X_1) & \mathrm{Cov}(X_1, X_2) & \mathrm{Cov}(X_1, X_3) \\
\mathrm{Cov}(X_2, X_1) & \mathrm{Var}(X_2) & \mathrm{Cov}(X_2, X_3) \\
\mathrm{Cov}(X_3, X_1) & \mathrm{Cov}(X_3, X_2) & \mathrm{Var}(X_3)
\end{bmatrix}
$$

We compute the covariance matrix to understand how our predictors move together, $$S$$ contains all the pairwise relationships between predictors, and as we will see next, it's eigenvectors will reveal how those relationships combine to form independent, uncorrelated "main" directions of variation known as principal components!  

Now that we have the coviance matrix $$S$$, we can start analyzing how our predictors vary together across all possible direction in the data. Mathematically, we find these directions by performing an eigen-decomposition of $$S$$:

$$
S v_j = \lambda_j v_j
$$

Here each eigenvector $$v_j$$ defines a new direction which is a weighted combination of the original predictors, and it's corresponding eigenvalue $$\lambda_j$$ tells us how much variance the data has along that direction. 

The eigenvector with the largest eigenvalue points to the first principal component, which is the direction where the data varies the most! After decomposing the covariance matrix, we sort the eigenvalues from largest to smallest. The eigenvector with the largest eigenvalue becomes aligned with the first principal component $$(PC_1)$$, the next largest becomes $$(PC_2)$$, and so on.

After identifying the eigenvectors and sorting them by descending eigenvalues 
with the largest eigenvalues first, we stack them together to form a new matrix of directions called $$V$$:

$$
V = [v_1, v_2, \dots, v_p]
$$

Again each eigenvector $$vj$$ represents a new axis in our predictor space aligned with a principal component direction. Then we can project our original predictor matrix $$X$$ onto these new axes to obtain the principal components. We can think of $$v_j$$'s as the arrows showing the new axis directions and $$Z_j$$ as the shadows or projections of our data onto that arrow. In matrix multiplication, the projection occurs as:

$$
Z = XV
$$

The resulting $$Z$$ matrix looks like:

$$
Z = \begin{bmatrix}
\vert & \vert & & \vert \\
Z_1 & Z_2 & \cdots & Z_p \\
\vert & \vert & & \vert
\end{bmatrix} = XV
$$


After projecting onto our new axes, each column of $$Z$$ corresponds to one principal component! For example $$Z_1$$ is our first principal component, $$Z_2$$ the second, and so on. These new principal components that we have created are uncorrelated with each other, since their directions (from the eigenvectors) are orthogonal. Additionally, since we have ordered these by their eigenvalues (how much variance they explain) we know that the first few components (such as $$PC_1$$, $$PC_2$$, $$PC_3$$) usually capture most of the variance in the original predictors, while later components often represent noise or redundant information. So in practice, we often only keep the first k-components which explain a high proportion of total variance which reduces the dimensions of our predictor space.

## Principal Components Regression (PCR)
Whew! After all that work, through PCA we have transformed our original predictors intro principal components and we can now use these variables as inputs in our new regression model. Recall that our matrix $$Z = XV$$ contains all the principal components, ordered by how much variance the explain. Now instead of regressing the response $$Y$$ on our original predictors $$(X_1, X_2, …, X_p)$$, we regress Y on the first few principal components $$(Z_1, Z_2, …, Z_k)$$

Now our new model can be written as 

$$
Y = \beta_0 + \beta_1 Z_1 + \beta_2 Z_2 + \cdots + \beta_k Z_k + \varepsilon
$$

Importantly, these top k-components summarize most of the useful variation in predictors while eliminating multicolinearity. By regressing onto $$Z_1, Z_2, …, Z_k$$, PCR focuses only on the directions in the predictor space that carry the majority of the information, which improves our model stability and reduces overfitting. 

<div align="center">
  <a href="https://alameenpandikasala.github.io/Principal-component-regression/scree_plot.html">
    <img src="scree_plot.png" alt="Scree Plot" width="750"/>
  </a>
  <br>
  <em>Fig 2. PC1 captures most of the variance (~90%), followed by PC2 (~9%) and minimal contributions for later components.</em>
</div>


## PCR Drawbacks and Considerations
However there are drawbacks that you should be aware of when applying PCR in your regression model. Because PCA is unsupervised (it doesn't use Y when forming the components), the components with the most variance in $$X$$ aren't always the best for predicting Y.

Choosing the right number of components k is also very important, if we choose too few components we risk underfitting the data, on the otherhand if we choose too many components we might reintroduce noise or instability in the model. To find the best k-components we use a method called cross-validation where the data is repeatedly split into training and testing sets. The model is then fit on the training data and evaluated on the test data (minimize MSE) to determine the optimal number of components k.

## Partial Least Squares (PLS)
Although PCR focuses on explaining variance in the predictors $$X$$, it does not guarantee these components are useful for predicting our response $$Y$$. Partial Least Squares (PLS) addresses this problem by constructing components that maximize the relationship between $$X$$ and $$Y$$ directly.

Like PCR, PLS creates new components that are linear combinations of the original predictors in $$X$$. However, unlike PCA, these components are built with both $$X$$ and $$Y$$, this makes PLS a supervised method that reduces dimensions. So in PLS, our goal is to find new directions called latent variables that capture as much covariance between $$X$$ and $$Y$$ as possible. 

Mathematically, PLS tries to find the weight vectors $$w_j$$ that solve:

$$
\max_{w_j} \, \mathrm{Cov}(X w_j, Y)^2
$$

Now instead of principal components, we have latent components $$t_j$$, where $$t_j = Xw_j$$ and each component explains parts of $$X$$ that are the most relevant for predicting $$Y$$. The latent components $$t_1, t_2, …, t_k$$ summarize both variation in $$X$$ and predictive power of $$Y$$. After getting these components, we regress $$Y$$ onto the latent components (just like PCR) and so the new PLS model can be written as 

$$
Y = \beta_0 + \beta_1 t_1 + \beta_2 t_2 + \cdots + \beta_k t_k + \varepsilon
$$

Since these components are choosen with $$Y$$ in mind, PLS generally outperforms PCR when only a few components are used or when the variable directions in $$X$$ are not very predictive.

## PLS Drawbacks and Considerations
However, like PCR, there are drawbacks that you should be aware of when applying PLS in your regression model. PLS can be more computationally expensive than PCR, since latent variables mix information from both $$X$$ and $$Y$$. Number of components $$k$$ need to be determined carefully, usually through cross validation. PLS can overfit if too many components are retained, just like PCR.

The key differences between PCR and PLS are summarized in this table:

$$
\begin{array}{lcc}
\hline
\textbf{Aspect} & \textbf{PCR} & \textbf{PLS} \\
\hline
\text{Type} & \text{Unsupervised} & \text{Supervised} \\
\text{Focuses on} & \text{Variance in } X & \text{Covariance between } X \text{ and } Y \\
\text{Component Name} & \text{Principal Components} & \text{Latent Variables} \\
\text{Better for prediction} & \text{Sometimes} & \text{Often (esp. when predictors are noisy or correlated)} \\
\hline
\end{array}
$$


## References
* Lecture notes from MSDS 601 (Linear Regression Analysis), University of San Francisco — Instructor: Cody Carroll  
* [GraphPad Prism: PCA & PCR Results](https://www.graphpad.com/guides/prism/latest/statistics/stat_pca_pcr_results.htm)  
* [StatQuest with Josh Starmer – PCA Clearly Explained](https://www.youtube.com/watch?v=FgakZw6K1QQ)  
* [Wikipedia – Partial Least Squares Regression](https://en.wikipedia.org/wiki/Partial_least_squares_regression)


