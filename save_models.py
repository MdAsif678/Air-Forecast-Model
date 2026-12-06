# ==============================================================================
# SAVING FINAL MODELS (loaded by the cross-dataset validation below)
# ==============================================================================

print("\n" + "="*25, "Saving Models", "="*25)

joblib.dump(rf_reg, "best_regressor_rf.pkl")
joblib.dump(final_clf, "best_classifier.pkl")
joblib.dump(scaler,"feature_Scaler.pkl")

# Needed by the testing file to prepare new data exactly like the training data
joblib.dump(features, "features.pkl")
joblib.dump(train_medians, "train_medians.pkl")
joblib.dump({"rows": df.shape[0], "unhealthy_pct": round(y_clf.mean()*100,2)}, "city_day_info.pkl")

print("Models Saved successfully to disk.")
