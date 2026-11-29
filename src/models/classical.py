from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_random_forest(seed=0):
    return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed))


def make_svm(seed=0):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed))
