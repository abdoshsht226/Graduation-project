from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_random_forest(seed=0, class_weight=None):
    return make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=seed, class_weight=class_weight))


def make_svm(seed=0):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed))


def make_lda():
    """Linear discriminant analysis: a classic, fast baseline for EMG features."""
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())


def make_hgb(seed=0):
    """Gradient boosting (histogram based): often the strongest classical model on tabular features."""
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
