"""Step 2: split the data, scale it, and balance the classes with SMOTE."""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from config import RANDOM_STATE, TEST_SIZE, SCALE_COLS


def split_and_scale(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # stratify keeps the same fraud % in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    # fit the scaler on TRAIN only, then apply to test (avoids data leakage)
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test_scaled[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

    print("Training data:", X_train.shape, "| Testing data:", X_test.shape)
    print("Frauds in train:", int(y_train.sum()), "| Frauds in test:", int(y_test.sum()))
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


def apply_smote(X_train_scaled, y_train):
    """Create synthetic fraud examples so the model sees both classes equally.
    Only done on training data, never on test data."""
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    print("Before SMOTE:", y_train.value_counts().to_dict())
    print("After SMOTE: ", y_res.value_counts().to_dict())
    return X_res, y_res
