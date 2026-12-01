--[[
"Related in other books" (growth experiment E9): for each page of this book,
at most three chapters of the author's other books that a reader of that page
would want next. Used by book-extras.lua.

Matches were found with the Research Methods Library index
(research-methods-mcp data/index.json.gz: TF-IDF similarity between chapters,
then the MCP `search` tool) and kept only where the other chapter covers the
same method or question. Pages with no strong match are left out.

Plain URLs on purpose: no UTM tags on links between the book sites, so the
visit counts as a referral from this host.
]]

local DA = "A Guide on Data Analysis"
local ADA = "Advanced Data Analysis"
local AIA = "AI in Action"
local MR = "Marketing Research"
local TFVN = "Applying Tidy Finance with Python to Vietnam"

local DA_URL = "https://mike-data-analysis.share.connect.posit.cloud/"
local ADA_URL = "https://advanced-data-analysis.netlify.app/"
local AIA_URL = "https://mikenguyen13.github.io/ai_in_action/"
local MR_URL = "https://mike-marketing-research.share.connect.posit.cloud/"
local TFVN_URL = "https://mikenguyen13.github.io/tidy_finance_vn/"

return {
  ["chapters/03-data.qmd"] = {
    { title = "Imputation (Missing Data)", book = DA, url = DA_URL .. "imputation-missing-data.html" },
    { title = "Missing Data", book = AIA, url = AIA_URL .. "missing_data.html" },
    { title = "Feature Engineering", book = ADA, url = ADA_URL .. "081-feature-engineering.html" },
  },
  ["chapters/04-metrics.qmd"] = {
    { title = "ROC Curves and AUC", book = AIA, url = AIA_URL .. "154-classification-metrics-roc-auc.html" },
    { title = "Calibration Metrics", book = AIA, url = AIA_URL .. "161-calibration-metrics.html" },
    { title = "Probability Calibration", book = ADA, url = ADA_URL .. "084-probability-calibration.html" },
  },
  ["chapters/05-regulation.qmd"] = {
    { title = "Data Ethics and Governance", book = AIA, url = AIA_URL .. "075-data-ethics-governance.html" },
  },
  ["chapters/06-discriminant-analysis.qmd"] = {
    { title = "Discriminant Analysis", book = AIA, url = AIA_URL .. "093-discriminant-analysis.html" },
    { title = "Discriminant Analysis", book = ADA, url = ADA_URL .. "026-discriminant-analysis.html" },
    { title = "Firm Valuation, Financial Distress, and Company Maturity", book = TFVN, url = TFVN_URL .. "36_valuation.html" },
  },
  ["chapters/07-logistic-scorecard.qmd"] = {
    { title = "Binary Logistic Regression", book = AIA, url = AIA_URL .. "087-logistic-regression-binary.html" },
    { title = "Generalized Linear Models", book = DA, url = DA_URL .. "generalized-linear-models.html" },
    { title = "Probability Calibration", book = ADA, url = ADA_URL .. "084-probability-calibration.html" },
  },
  ["chapters/10-reject-inference.qmd"] = {
    { title = "Endogeneity (endogenous sample selection, Heckman)", book = DA, url = DA_URL .. "sec-endogeneity.html" },
    { title = "Structural Models of Selection and Unobserved Heterogeneity", book = DA, url = DA_URL .. "sec-structural-selection.html" },
    { title = "Missing Data", book = AIA, url = AIA_URL .. "missing_data.html" },
  },
  ["chapters/11-trees-rules.qmd"] = {
    { title = "Classification and Regression Trees", book = ADA, url = ADA_URL .. "012-regression-trees.html" },
    { title = "Decision Trees Fundamentals", book = AIA, url = AIA_URL .. "096-decision-trees-fundamentals.html" },
    { title = "Decision Tree Pruning and Regularization", book = AIA, url = AIA_URL .. "098-decision-trees-pruning-regularization.html" },
  },
  ["chapters/12-ensembles.qmd"] = {
    { title = "Gradient Boosting in Practice", book = ADA, url = ADA_URL .. "016-gradient-boosting.html" },
    { title = "XGBoost Theory and Practice", book = AIA, url = AIA_URL .. "107-xgboost-theory-practice.html" },
    { title = "LightGBM: Fast Gradient Boosting at Scale", book = AIA, url = AIA_URL .. "108-lightgbm.html" },
  },
  ["chapters/13-svm.qmd"] = {
    { title = "Support Vector Machines", book = ADA, url = ADA_URL .. "025-svm.html" },
    { title = "Linear Support Vector Machines", book = AIA, url = AIA_URL .. "111-svm-linear.html" },
    { title = "Kernel SVMs and Kernel Methods", book = AIA, url = AIA_URL .. "112-svm-kernel-methods.html" },
  },
  ["chapters/14-neural-networks.qmd"] = {
    { title = "Neural Networks", book = ADA, url = ADA_URL .. "020-neural-networks.html" },
    { title = "Recurrent Neural Networks: LSTMs and GRUs", book = ADA, url = ADA_URL .. "035b-rnn.html" },
  },
  ["chapters/15-imbalanced.qmd"] = {
    { title = "Handling Imbalanced Data", book = AIA, url = AIA_URL .. "118-handling-imbalanced-data.html" },
    { title = "Class Imbalance", book = ADA, url = ADA_URL .. "078-class-imbalance.html" },
    { title = "Cost-Sensitive Learning", book = AIA, url = AIA_URL .. "119-cost-sensitive-learning.html" },
  },
  ["chapters/16-benchmarking.qmd"] = {
    { title = "Statistical Significance in Machine Learning", book = AIA, url = AIA_URL .. "165-statistical-significance-ml.html" },
  },
  ["chapters/21-xai.qmd"] = {
    { title = "Interpretable Machine Learning", book = ADA, url = ADA_URL .. "033-interpretable-machine-learning.html" },
  },
  ["chapters/22-shap-practice.qmd"] = {
    { title = "Interpretable Machine Learning: Shapley values and SHAP", book = ADA, url = ADA_URL .. "033-interpretable-machine-learning.html#shapley-values-and-shap" },
  },
  ["chapters/22d-conformal-uncertainty.qmd"] = {
    { title = "Conformal Prediction and Uncertainty Quantification", book = ADA, url = ADA_URL .. "083-conformal-prediction.html" },
  },
  ["chapters/23-fairness-theory.qmd"] = {
    { title = "Data Ethics and Governance: Defining Fairness", book = AIA, url = AIA_URL .. "075-data-ethics-governance.html#defining-fairness" },
  },
  ["chapters/24-fairness-empirical.qmd"] = {
    { title = "Decomposition Methods (Oaxaca-Blinder)", book = DA, url = DA_URL .. "sec-decomposition.html" },
  },
  ["chapters/25-nlp-text.qmd"] = {
    { title = "Feature Engineering for Text", book = AIA, url = AIA_URL .. "063-feature-engineering-text.html" },
    { title = "Text as Data", book = MR, url = MR_URL .. "49-text-as-data.html" },
    { title = "Textual Analysis", book = TFVN, url = TFVN_URL .. "70_textual.html" },
  },
  ["chapters/26-llm-credit.qmd"] = {
    { title = "Large Language Models and Foundation Models", book = ADA, url = ADA_URL .. "038-llms.html" },
    { title = "Retrieval-Augmented Generation (RAG)", book = ADA, url = ADA_URL .. "113-retrieval-augmented-generation.html" },
    { title = "Parameter-Efficient Fine-Tuning: LoRA and QLoRA", book = AIA, url = AIA_URL .. "703-parameter-efficient-finetuning-lora.html" },
  },
  ["chapters/27-gnn-credit.qmd"] = {
    { title = "Graph Neural Networks", book = ADA, url = ADA_URL .. "041-graph-neural-networks.html" },
    { title = "Networks and Graphs in Finance", book = TFVN, url = TFVN_URL .. "73_networks_graphs.html" },
    { title = "Networks and Graph Data", book = MR, url = MR_URL .. "54-network-graph.html" },
  },
  ["chapters/28-causal-credit.qmd"] = {
    { title = "Instrumental Variables", book = DA, url = DA_URL .. "sec-instrumental-variables.html" },
    { title = "Difference-in-Differences", book = DA, url = DA_URL .. "sec-difference-in-differences.html" },
    { title = "Regression Discontinuity", book = DA, url = DA_URL .. "sec-regression-discontinuity.html" },
  },
  ["chapters/29-corporate-sme.qmd"] = {
    { title = "Financial Statement Analysis", book = TFVN, url = TFVN_URL .. "30_financial_statement_analysis.html" },
    { title = "Firm Valuation, Financial Distress, and Company Maturity", book = TFVN, url = TFVN_URL .. "36_valuation.html" },
  },
  ["chapters/32-dynamic-behavioral.qmd"] = {
    { title = "Hidden Markov Models", book = ADA, url = ADA_URL .. "071b-hmm.html" },
    { title = "Recurrent Neural Networks: LSTMs and GRUs", book = ADA, url = ADA_URL .. "035b-rnn.html" },
  },
  ["chapters/33-future.qmd"] = {
    { title = "Federated Learning", book = ADA, url = ADA_URL .. "053-federated-learning.html" },
    { title = "Differential Privacy", book = DA, url = DA_URL .. "sec-differential-privacy.html" },
    { title = "Synthetic Data Generation", book = AIA, url = AIA_URL .. "072-synthetic-data-generation.html" },
  },
  ["chapters/34-mlops-deployment.qmd"] = {
    { title = "Model Deployment and Serving", book = ADA, url = ADA_URL .. "119-model-deployment.html" },
    { title = "Model Monitoring and Drift Detection", book = ADA, url = ADA_URL .. "120-model-monitoring.html" },
    { title = "Feature Stores and Feature Pipelines", book = ADA, url = ADA_URL .. "122-feature-stores.html" },
  },
  ["appendices/A-math-prereqs.qmd"] = {
    { title = "Prerequisites", book = DA, url = DA_URL .. "prerequisites.html" },
    { title = "Linear Algebra: Vectors and Spaces", book = AIA, url = AIA_URL .. "018-linear-algebra-vectors-spaces.html" },
    { title = "Convex Optimization", book = AIA, url = AIA_URL .. "041-optimization-convex.html" },
  },
  ["appendices/B-env-setup.qmd"] = {
    { title = "Project Management (Python environments with uv)", book = AIA, url = AIA_URL .. "007-project-management.html" },
  },
}
