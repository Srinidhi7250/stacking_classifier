from sklearn.ensemble import StackingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


def build_stacking_classifier():

    # Base Learners
    base_learners = [

        ("random_forest", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )),

        ("knn", KNeighborsClassifier(
            n_neighbors=5
        )),

        ("svm", SVC(
            probability=True,
            random_state=42
        ))
    ]

    # Meta Learner
    meta_learner = LogisticRegression()

    # Stacking Classifier
    stacking_model = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5
    )

    return stacking_model