<h1 id="cdt">cdt</h1>


The Causal Discovery Toolbox contains various methods for graph structure recovery and causal inference.
Additionally, it offers many utilities for graphs types.
It is CUDA-compatible for the most computationally expensive algorithms.

<h1 id="cdt.causality">cdt.causality</h1>


<h1 id="cdt.causality.graph">cdt.causality.graph</h1>

 From an undirected Graph to an directed Graph,
Or Optimization of graphs with pre-oriented graphs
<h1 id="cdt.causality.graph.CGNN">CGNN</h1>

```python
CGNN(self, backend='TensorFlow')
```

CGNN Model ; Using generative models, generate the whole causal graph and improve causal
direction predictions in the graph.

<h2 id="cdt.causality.graph.CGNN.orient_undirected_graph">orient_undirected_graph</h2>

```python
CGNN.orient_undirected_graph(self, data, umg, **kwargs)
```
Orient the undirected graph using GNN and apply CGNN to improve the graph

       :param data: data
       :param umg: undirected acyclic graph
       :return: directed acyclic graph

<h2 id="cdt.causality.graph.CGNN.orient_directed_graph">orient_directed_graph</h2>

```python
CGNN.orient_directed_graph(self, data, dag, alg='HC', **kwargs)
```
Improve a directed acyclic graph using CGNN

       :param data: data
       :param dag: directed acyclic graph to optimize
       :param alg: type of algorithm
       :param log: Save logs of the execution
       :return: improved directed acyclic graph

<h1 id="cdt.causality.graph.PC">PC</h1>

```python
PC(self)
```

<h2 id="cdt.causality.graph.PC.create_graph_from_data">create_graph_from_data</h2>

```python
PC.create_graph_from_data(self, data, **kwargs)
```
Run the PC algorithm
       from the pcalg manual:
       :param data: DataFrame containing the data
       :param kwargs:indepMethod: Method used to test conditional independence.
       :param kwargs:indepTest: Predefined function for testing conditional independence. The function is internally
       called as indepTest(x,y,S,suffStat) and tests conditional independence of x and y given S. Here, x and y are
        variables, and S is a (possibly empty) vector of variables (all variables are denoted by their column numbers
       in the adjacency matrix). suffStat is a list containing all relevant elements for the conditional independence
        decisions. The return value of indepTest is the p-value of the test for conditional independence.
       :param kwargs:alpha: significance level (number in (0, 1) for the individual conditional independence tests.
       :param kwargs:labels: (optional) character vector of variable (or “node”) names. Typically preferred to
       specifying p.
       :param kwargs:p: (optional) number of variables (or nodes). May be specified if labels are not,
       in which case labels is set to 1:p.
       :param kwargs:numCores: number of processor cores to use for parallel computation. Only available for
       method = "stable.fast".
       :param kwargs:verbose: if TRUE, detailed output is provided.
       :param kwargs:fixedGaps: A logical matrix of dimension p*p. If entry [i,j] or [j,i] (or both) are TRUE,
       the edge i-j is removed before starting the algorithm. Therefore, this edge is
       guaranteed to be absent in the resulting graph.
       :param kwargs:fixedEdges: A logical matrix of dimension p*p. If entry [i,j] or [j,i] (or both) are TRUE,
       the edge i-j is never considered for removal. Therefore, this edge is guaranteed
       to be present in the resulting graph.
       :param kwargs:NAdelete: If indepTest returns NA and this option is TRUE, the corresponding edge is deleted.
       If this option is FALSE, the edge is not deleted.
       :param kwargs:m.max: Maximal size of the conditioning sets that are considered in the conditional independence
       tests.
       :param kwargs:u2pd: String specifying the method for dealing with conflicting information when trying
       to orient edges (see details below).
       :param kwargs:skel.method: Character string specifying method; the default, "stable" provides an orderindependent
       skeleton, see skeleton.
       conservative Logical indicating if the conservative PC is used. In this case, only option
       :param kwargs:u2pd: = "relaxed" is supported. Note that therefore the resulting object might
       not be extendable to a DAG.
       :param kwargs:maj.rule: Logical indicating that the triples shall be checked for ambiguity using a majority
       rule idea, which is less strict than the conservative PC algorithm. For more
       information, see details.
       :param kwargs:solve.confl: If TRUE, the orientation of the v-structures and the orientation rules work with
       lists for candidate sets and allow bi-directed edges to resolve conflicting edge
       orientations. In this case, only option u2pd = relaxed is supported. Note, that
       therefore the resulting object might not be a CPDAG because bi-directed edges
       might be present.

<h1 id="cdt.causality.pairwise">cdt.causality.pairwise</h1>


<h1 id="cdt.causality.pairwise.ANM">ANM</h1>

```python
ANM(self)
```
Additive Noise model to infer causal relationships.

   Assuming that x->y then if the data follows an additive noise model, there is y=f(x)+e
   e being a noise variable and f a deterministic function. The causal inference bases itself on the independence
   between x and e.
   It is proven that in such case if the data is generated using an additive noise model, the model would only be able
   to fit in the true causal direction.
   Ref:


<h2 id="cdt.causality.pairwise.ANM.anm_score">anm_score</h2>

```python
ANM.anm_score(self, x, y)
```
Computes the fitness score of the ANM model in the x->y direction

       :param x: Input, seen as cause
       :param y: Input, seen as effect
       :return: CDS statistic between x_te and y_te

<h2 id="cdt.causality.pairwise.ANM.predict_proba">predict_proba</h2>

```python
ANM.predict_proba(self, a, b)
```
Prediction method for pairwise causal inference using the ANM model.

       :param a: Variable 1
       :param b: Variable 2
       :return: (Value : 1 if a->b and -1 if b->a)
       :rtype: float

<h1 id="cdt.causality.pairwise.IGCI">IGCI</h1>

```python
IGCI(self)
```
Information Geometric Causal Inference (IGCI) model from
   P. Daniušis, D. Janzing, J. Mooij, J. Zscheischler, B. Steudel,
   K. Zhang, B. Schölkopf:  Inferring deterministic causal relations.
   Proceedings of the 26th Annual Conference on Uncertainty in Artificial  Intelligence (UAI-2010).
   http://event.cwi.nl/uai2010/papers/UAI2010_0121.pdf


<h2 id="cdt.causality.pairwise.IGCI.predict_proba">predict_proba</h2>

```python
IGCI.predict_proba(self, a, b, **kwargs)
```
Evaluate a pair using the IGCI model

       :param a: Input variable 1D
       :param b: Input variable 1D
       :param kwargs: {refMeasure: Scaling method (gaussian, integral or None),
                       estimator: method used to evaluate the pairs (entropy or integral)}
       :return: Return value of the IGCI model >0 if a->b otherwise if return <0

<h1 id="cdt.causality.pairwise.RCC">RCC</h1>

```python
RCC(self, **kwargs)
```
Randomized Causation Coefficient model

   Ref : Lopez-Paz, David and Muandet, Krikamol and Schölkopf, Bernhard and Tolstikhin, Ilya O,
    "Towards a Learning Theory of Cause-Effect Inference", ICML 2015.

<h2 id="cdt.causality.pairwise.RCC.predict_proba">predict_proba</h2>

```python
RCC.predict_proba(self, a, b)
```
Infer causal directions using the trained RCC model

       :param a: Variable 1
       :param b: Variable 2
       :return: probability (Value : 1 if a->b and -1 if b->a)
       :rtype: float

<h2 id="cdt.causality.pairwise.RCC.fit">fit</h2>

```python
RCC.fit(self, x_tr, y_tr)
```
Fit the model on pairwise data

       :param x_tr: Input data - CEPC-format DataFrame containing pairs of variables
       :param y_tr: Targets
       :type x_tr: pandas.DataFrame
       :type y_tr: pandas.DataFrame

<h2 id="cdt.causality.pairwise.RCC.transform">transform</h2>

```python
RCC.transform(self, x_tr, y_tr=None)
```
Featurize the data with the randomized coefficients

       :param x_tr: Inputdata - CEPC-format DataFrame containing pairs of variables
       :param y_tr: Targets
       :type x_tr: pandas.DataFrame
       :type y_tr: pandas.DataFrame or array
       :return: Featurized data

<h2 id="cdt.causality.pairwise.RCC.fit_ftdata">fit_ftdata</h2>

```python
RCC.fit_ftdata(self, x_ft, y_ft, x_ab, y_ab)
```
Fit the model with featurized data as input

       :param x_ft: x_featurized
       :param y_ft: y_featurized
       :param x_ab: x_inverse_featurized
       :param y_ab: y_inverse_featurized

<h2 id="cdt.causality.pairwise.RCC.predict_dataset">predict_dataset</h2>

```python
RCC.predict_dataset(self, x_te)
```
Predict causal directions of a dataset. With input data as (X,Y):
           -1 is Y->X
            1 is X->Y
__0 is independent/confounding__


       :param x_te: Inputdata - CEPC-format DataFrame containing pairs of variables
       :type x_te: pandas.DataFrame
       :return: Array containing probabilities of predictions
       :rtype: numpy.ndarray

<h1 id="cdt.causality.pairwise.NCC">NCC</h1>

```python
NCC(self)
```
Neural Causation Coefficient

    Infer causal relationships between pairs of variables
    Ref :  Lopez-Paz, D. and Nishihara, R. and Chintala, S. and Schölkopf, B. and Bottou, L.,
    "Discovering Causal Signals in Images", CVPR 2017.


<h2 id="cdt.causality.pairwise.NCC.fit">fit</h2>

```python
NCC.fit(self, x_tr, y_tr)
```
Fit the NCC model

       :param x_tr: CEPC-format DataFrame containing pairs of variables
       :param y_tr: array containing targets

<h2 id="cdt.causality.pairwise.NCC.predict_proba">predict_proba</h2>

```python
NCC.predict_proba(self, a, b)
```
Infer causal directions using the trained NCC pairwise model

       :param a: Variable 1
       :param b: Variable 2
       :return: probability (Value : 1 if a->b and -1 if b->a)
       :rtype: float

<h1 id="cdt.causality.pairwise.CDS">CDS</h1>

```python
CDS(self, ffactor=2, maxdev=3, minc=12)
```

Conditional Distribution Similarity Statistic

Measuring the std. of the rescaled values of y (resp. x) after binning in the x (resp. y) direction.
The lower the std. the more likely the pair to be x->y (resp. y->x).
Ref : Fonollosa, José AR, "Conditional distribution variability measures for causality detection", 2016.

<h2 id="cdt.causality.pairwise.CDS.cds_score">cds_score</h2>

```python
CDS.cds_score(self, x_te, y_te)
```
Computes the cds statistic from variable 1 to variable 2

       :param x_te: Input, seen as cause
       :param y_te: Input, seen as effect
       :return: CDS statistic between x_te and y_te

<h2 id="cdt.causality.pairwise.CDS.predict_proba">predict_proba</h2>

```python
CDS.predict_proba(self, a, b)
```
Infer causal relationships between 2 variables x_te and y_te using the CDS statistic

       :param a: Input variable 1
       :param b: Input variable 2
       :return: (Value : 1 if a->b and -1 if b->a)
       :rtype: float

<h1 id="cdt.causality.pairwise.BivariateFit">BivariateFit</h1>

```python
BivariateFit(self, ffactor=2, maxdev=3, minc=12)
```

Bivariate Fit model.
Based itself on a best-fit criterion based on a regressor.

<h2 id="cdt.causality.pairwise.BivariateFit.predict_proba">predict_proba</h2>

```python
BivariateFit.predict_proba(self, a, b)
```
Infer causal relationships between 2 variables x_te and y_te using the CDS statistic

       :param a: Input variable 1
       :param b: Input variable 2
       :return: (Value : 1 if a->b and -1 if b->a)
       :rtype: float

<h2 id="cdt.causality.pairwise.BivariateFit.b_fit_score">b_fit_score</h2>

```python
BivariateFit.b_fit_score(self, x, y)
```
Computes the cds statistic from variable 1 to variable 2

       :param x: Input, seen as cause
       :param y: Input, seen as effect
       :return: CDS statistic between x_te and y_te

<h1 id="cdt.causality.pairwise.GNN">GNN</h1>

```python
GNN(self, backend='TensorFlow')
```

Shallow Generative Neural networks, models the causal directions x->y and y->x with a 1-hidden layer neural network
and a MMD loss. The causal direction is considered as the "best-fit" between the two directions

<h2 id="cdt.causality.pairwise.GNN.predict_dataset">predict_dataset</h2>

```python
GNN.predict_dataset(self, x, **kwargs)
```
Causal prediction of a pairwise dataset (x,y)

       :param x: Pairwise dataset
       :param printout: print regularly predictions
       :type x: cepc_df format
       :return: predictions probabilities
       :rtype: list

<h2 id="cdt.causality.pairwise.GNN.orient_graph">orient_graph</h2>

```python
GNN.orient_graph(self, df_data, umg, **kwargs)
```
Orient an undirected graph using the pairwise method defined by the subclass
       Requirement : Name of the nodes in the graph correspond to name of the variables in df_data

       :param df_data: dataset
       :param umg: UndirectedGraph
       :param printout: print regularly predictions
       :return: Directed graph w/ weights
       :rtype: DirectedGraph

<h1 id="cdt.independence">cdt.independence</h1>


<h1 id="cdt.independence.graph">cdt.independence.graph</h1>


<h1 id="cdt.independence.graph.FSGNN">FSGNN</h1>

```python
FSGNN(self)
```

<h1 id="cdt.independence.graph.Lasso">cdt.independence.graph.Lasso</h1>


Build undirected graph out of raw data
Author: Diviyan Kalainathan
Date: 1/06/17


<h2 id="cdt.independence.graph.Lasso.RandomizedLasso_model">RandomizedLasso_model</h2>

```python
RandomizedLasso_model(self)
```
RandomizedLasso from scikit-learn

<h2 id="cdt.independence.graph.Lasso.Glasso">Glasso</h2>

```python
Glasso(self)
```
Apply Glasso to find an adjacency matrix

    Ref : ToDo - P.Buhlmann

<h1 id="cdt.independence.graph.ND">cdt.independence.graph.ND</h1>


Network Deconvolution
Feizi et Al., Nature

<h1 id="cdt.independence.graph.FSRegression">cdt.independence.graph.FSRegression</h1>


<h2 id="cdt.independence.graph.FSRegression.RFECV_linearSVR">RFECV_linearSVR</h2>

```python
RFECV_linearSVR(self)
```
RandomizedLasso from scikit-learn

<h2 id="cdt.independence.graph.FSRegression.LinearSVR_L2">LinearSVR_L2</h2>

```python
LinearSVR_L2(self)
```
RandomizedLasso from scikit-learn

<h2 id="cdt.independence.graph.FSRegression.DecisionTree_regressor">DecisionTree_regressor</h2>

```python
DecisionTree_regressor(self)
```
RandomizedLasso from scikit-learn

<h1 id="cdt.independence.stats">__init__</h1>

```python
__init__(*args, **kwargs)
```
Initialize self.  See help(type(self)) for accurate signature.
<h1 id="cdt.independence.stats.all_types">cdt.independence.stats.all_types</h1>


Dependency criteria covering all types (Numerical, Categorical, Binary)
Author: Diviyan Kalainathan
Date: 1/06/2017


<h2 id="cdt.independence.stats.all_types.AdjMI">AdjMI</h2>

```python
AdjMI(self)
```
Dependency criterion made of binning and mutual information

   The dependency metric relies on using the clustering metric adjusted mutual information applied
   to binned variables using the Freedman Diaconis Estimator.
   Ref: Vinh, Nguyen Xuan and Epps, Julien and Bailey, James, "Information theoretic measures for clusterings
       comparison: Variants, properties, normalization and correction for chance", Journal of Machine Learning
       Research, Volume 11, Oct 2010.
   Ref: Freedman, David and Diaconis, Persi, "On the histogram as a density estimator:L2 theory",
       "Zeitschrift für Wahrscheinlichkeitstheorie und Verwandte Gebiete", 1981, issn=1432-2064,
       doi=10.1007/BF01025868.

<h2 id="cdt.independence.stats.all_types.NormMI">NormMI</h2>

```python
NormMI(self)
```
Dependency criterion made of binning and mutual information

   The dependency metric relies on using the clustering metric adjusted mutual information applied
   to binned variables using the Freedman Diaconis Estimator.
   Ref: Vinh, Nguyen Xuan and Epps, Julien and Bailey, James, "Information theoretic measures for clusterings
       comparison: Variants, properties, normalization and correction for chance", Journal of Machine Learning
       Research, Volume 11, Oct 2010.
   Ref: Freedman, David and Diaconis, Persi, "On the histogram as a density estimator:L2 theory",
       "Zeitschrift für Wahrscheinlichkeitstheorie und Verwandte Gebiete", 1981, issn=1432-2064,
       doi=10.1007/BF01025868.

<h1 id="cdt.independence.stats.numerical">cdt.independence.stats.numerical</h1>


Dependency criteria for Numerical data
Author: Diviyan Kalainathan
Date: 1/06/2017


<h2 id="cdt.independence.stats.numerical.FastHsicTestGamma">FastHsicTestGamma</h2>

```python
FastHsicTestGamma(X, Y, sig=[-1, -1], maxpnt=200)
```
This function implements the HSIC independence test using a Gamma approximation
     to the test threshold. Use at most maxpnt points to save time.

    :param X: contains dx columns, m rows. Each row is an i.i.d sample
    :param Y: contains dy columns, m rows. Each row is an i.i.d sample
    :param sig: [0] (resp [1]) is kernel size for x(resp y) (set to median distance if -1)
    :return: test statistic


<h1 id="cdt.utils">cdt.utils</h1>


<h1 id="cdt.utils.Graph">cdt.utils.Graph</h1>


Graph utilities : Definition of classes
Cycles detection & removal
Author : Diviyan Kalainathan & Olivier Goudet
Date : 21/04/2017

<h2 id="cdt.utils.Graph.DirectedGraph">DirectedGraph</h2>

```python
DirectedGraph(self, df=None, adjacency_matrix=False, skeleton=False)
```
Graph data structure, directed. 
<h2 id="cdt.utils.Graph.UndirectedGraph">UndirectedGraph</h2>

```python
UndirectedGraph(self, df=None, adjacency_matrix=False)
```
Graph data structure, undirected. 
<h2 id="cdt.utils.Graph.Graph">Graph</h2>

```python
Graph(self, df=None, adjacency_matrix=False)
```
Base class for Graph structure
<h1 id="cdt.utils.Formats">cdt.utils.Formats</h1>


Formatting functions
Author: Diviyan Kalainathan
Date : 2/06/17


<h2 id="cdt.utils.Formats.CCEPC_PairsFileReader">CCEPC_PairsFileReader</h2>

```python
CCEPC_PairsFileReader(filename, scale=True)
```
Converts a ChaLearn Cause effect pairs challenge format into numpy.ndarray

   :param filename:
   :type filename: str
   :return: Dataframe composed of (SampleID, a (numpy.ndarray) , b (numpy.ndarray))
   :rtype: pandas.DataFrame

<h1 id="cdt.utils.Settings">cdt.utils.Settings</h1>


Settings file for CGNN algorithm
Defining all global variables
Authors : Anonymous Author
Date : 8/05/2017

<h2 id="cdt.utils.Settings.autoset_settings">autoset_settings</h2>

```python
autoset_settings(set_var)
```

Autoset GPU parameters using CUDA_VISIBLE_DEVICES variables.
Return default config if variable not set.
:param set_var: Variable to set. Must be of type ConfigSettings

<h1 id="cdt.utils.Loss">cdt.utils.Loss</h1>


Implementation of Losses
Author : Diviyan Kalainathan & Olivier Goudet
Date : 09/03/2017

<h2 id="cdt.utils.Loss.MomentMatchingLoss_tf">MomentMatchingLoss_tf</h2>

```python
MomentMatchingLoss_tf(xy_true, xy_pred, nb_moment=1)
```
k-moments loss, k being a parameter. These moments are raw moments and not normalized


<h2 id="cdt.utils.Loss.MomentMatchingLoss_th">MomentMatchingLoss_th</h2>

```python
MomentMatchingLoss_th(self, n_moments=1)
```
k-moments loss, k being a parameter. These moments are raw moments and not normalized


<h1 id="cdt.generators">cdt.generators</h1>

