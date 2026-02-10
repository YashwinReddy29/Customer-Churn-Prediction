import shap

def generate_shap_values(model, X):
    explainer = shap.Explainer(model, X)
    return explainer(X)
