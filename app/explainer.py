"""Top-k feature contribution explanations."""

from app.model import get_feature_cols, get_feature_importances


def explain(features: dict[str, float], top_k: int = 5) -> list[dict]:
    """Return top-k contributing features for a prediction."""
    importances = get_feature_importances()
    cols = get_feature_cols()

    contributions = []
    for col in cols:
        imp = importances.get(col, 0.0)
        val = features.get(col, 0.0)
        # Contribution = importance * normalized feature value (simple heuristic)
        contributions.append({
            "feature": col,
            "value": val,
            "importance": round(imp, 6),
        })

    contributions.sort(key=lambda x: x["importance"], reverse=True)
    return contributions[:top_k]
