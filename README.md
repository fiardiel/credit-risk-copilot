# Credit Risk Copilot

Predicts loan default with XGBoost, explains each prediction with SHAP, and uses Claude to
read borrowers' free-text loan descriptions and explain an applicant's risk through a tool-calling loop.

**Data note:** there is no public Indonesian loan dataset with borrower text, so US Lending Club
data (2007–2013) stands in. The data is not stored in this repo.

**Status:** work in progress.
