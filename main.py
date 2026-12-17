"""Run the whole project:  python main.py"""
import matplotlib
matplotlib.use("Agg")
from data_loader import load_data, explore
from preprocessing import split_data
from models import (
    build_candidates,
    evaluate_candidates_cv,
    tune_best_model,
    find_best_threshold,
    build_inference_pipeline,
)
from evaluate import (
    report,
    plot_confusion_matrices,
    plot_curves,
    plot_threshold_curve,
    compare_models,
)
from explain import feature_importance, shap_summary
from predict import save_artifacts, load_bundle, predict_fraud


def main():
    # 1. data
    df = load_data()
    explore(df)

    # 2. split only (scaling is now fit INSIDE each CV pipeline)
    X_train, X_test, y_train, y_test = split_data(df)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"Training class ratio (scale_pos_weight): {scale_pos_weight:.2f}")

    # 3. compare 4 model families x (class weights vs SMOTE) via Stratified K-Fold CV
    print("\n--- Cross-validation: Weighted vs. SMOTE ---")
    candidates = build_candidates(scale_pos_weight)
    _, best_name = evaluate_candidates_cv(candidates, X_train, y_train)

    # Fit all candidates on full training split for side-by-side test-set comparison
    test_probs = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        test_probs[name] = pipe.predict_proba(X_test)[:, 1]

    print("\n--- Test-set comparison (default 0.50 threshold) ---")
    compare_models(y_test, test_probs, threshold=0.5)
    plot_curves(y_test, test_probs)

    # 4. tune the winning candidate pipeline
    print(f"\n--- Tuning winning pipeline: {best_name} ---")
    best_pipeline = tune_best_model(best_name, candidates[best_name], X_train, y_train)

    # 5. tune decision threshold on out-of-fold validation predictions
    best_threshold, oof_probs = find_best_threshold(best_pipeline, X_train, y_train)
    plot_threshold_curve(y_train, oof_probs, best_threshold)

    # Evaluate winner at default 0.50 vs tuned threshold on held-out test set
    best_probs = best_pipeline.predict_proba(X_test)[:, 1]
    default_preds = (best_probs >= 0.5).astype(int)
    tuned_preds = (best_probs >= best_threshold).astype(int)

    report(f"{best_name} (tuned, default cutoff)", y_test, default_preds, best_probs, threshold=0.5)
    report(f"{best_name} (tuned, optimal cutoff)", y_test, tuned_preds, best_probs, threshold=best_threshold)

    plot_confusion_matrices(y_test, {
        f"{best_name}\n(t=0.50)": default_preds,
        f"{best_name}\n(t={best_threshold:.3f})": tuned_preds,
    })

    # 6. explainability (skip TreeExplainer if Logistic Regression wins)
    feature_importance(best_pipeline, X_train.columns)
    if not best_name.startswith("Logistic Regression"):
        shap_summary(best_pipeline, X_test, y_test)

    # 7. save ONE inference-only bundle (no SMOTE inside) + test predictions
    inference_pipeline = build_inference_pipeline(best_pipeline)
    save_artifacts(inference_pipeline, best_threshold, X_train.columns)

    bundle = load_bundle()
    predict_fraud(X_test[y_test == 0].iloc[0].to_dict(), bundle=bundle)
    predict_fraud(X_test[y_test == 1].iloc[0].to_dict(), bundle=bundle)


if __name__ == "__main__":
    main()
