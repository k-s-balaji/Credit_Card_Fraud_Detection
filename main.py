"""Run the whole project:  python main.py"""
from data_loader import load_data, explore
from preprocessing import split_and_scale, apply_smote
from models import train_baselines, tune_random_forest
from evaluate import report, plot_confusion_matrices, plot_curves, compare_models
from explain import feature_importance, shap_summary
from predict import save_artifacts, predict_fraud


def main():
    # 1. data
    df = load_data()
    explore(df)

    # 2. preprocessing
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, scaler = split_and_scale(df)
    X_res, y_res = apply_smote(X_train_s, y_train)

    # 3. models
    lr_model, rf_model = train_baselines(X_res, y_res)
    best_rf = tune_random_forest(X_train_s, y_train)

    # 4. evaluation
    lr_preds, lr_probs = lr_model.predict(X_test_s), lr_model.predict_proba(X_test_s)[:, 1]
    rf_preds, rf_probs = rf_model.predict(X_test_s), rf_model.predict_proba(X_test_s)[:, 1]
    best_preds, best_probs = best_rf.predict(X_test_s), best_rf.predict_proba(X_test_s)[:, 1]

    report("Logistic Regression", y_test, lr_preds, lr_probs)
    report("Random Forest (baseline)", y_test, rf_preds, rf_probs)
    report("Optimized Random Forest", y_test, best_preds, best_probs)

    plot_confusion_matrices(y_test, {"Logistic Regression": lr_preds,
                                     "Random Forest (baseline)": rf_preds,
                                     "Optimized Random Forest": best_preds})
    all_probs = {"Logistic Regression": lr_probs,
                 "Random Forest (baseline)": rf_probs,
                 "Optimized Random Forest": best_probs}
    compare_models(y_test, all_probs)
    plot_curves(y_test, all_probs)

    # 5. explainability
    forest = best_rf.named_steps["model"]   # the Random Forest inside the pipeline
    feature_importance(forest, X_train.columns)
    shap_summary(forest, X_test_s, y_test)

    # 6. save + try a prediction
    save_artifacts(best_rf, scaler, X_train.columns)
    predict_fraud(X_test[y_test == 0].iloc[0].to_dict())
    predict_fraud(X_test[y_test == 1].iloc[0].to_dict())


if __name__ == "__main__":
    main()
