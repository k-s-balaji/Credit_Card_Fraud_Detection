"""Settings used by every other file. Change values here, not inside the code."""

DATA_PATH = "creditcard.csv"                  # put the Kaggle csv in this folder
MODEL_DIR = "fraud_detection_model"           # trained model bundle is saved here
MODEL_BUNDLE_PATH = f"{MODEL_DIR}/fraud_pipeline.joblib"  # single inference artifact

RANDOM_STATE = 42
TEST_SIZE = 0.2
SCALE_COLS = ["Amount", "Time"]               # only these two need scaling (V1-V28 are already scaled)

CV_SPLITS = 5                                 # stratified k-fold splits for CV and threshold tuning
N_ITER = 15                                   # RandomizedSearchCV trials for the winning model

PLOTS_DIR = "plots"                           # every graph is saved here as a PNG
