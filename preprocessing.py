"""Step 2: split the data and define the leak-free preprocessing step."""
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, TEST_SIZE, SCALE_COLS


def split_data(df):
    """Stratified train/test split only. Scaling happens INSIDE each CV pipeline."""
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Training data:", X_train.shape, "| Testing data:", X_test.shape)
    print("Frauds in train:", int(y_train.sum()), "| Frauds in test:", int(y_test.sum()))
    return X_train, X_test, y_train, y_test


def build_preprocessor():
    """Scale Amount and Time inside the CV pipeline so no fold statistics leak."""
    return ColumnTransformer(
        transformers=[("scale", StandardScaler(), SCALE_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
