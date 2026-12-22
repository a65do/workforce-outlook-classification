# preprocessing, tuning, test results and saved models, run from the project folder: python src/train.py
import json
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings('ignore')  # penalty gives a deprecation warning in new scikit-learn
SEED = 42
classes = ['High Demand', 'Transforming', 'Stable', 'At Risk / Declining']

train = pd.read_csv('data/workforce_train_data.csv')
test = pd.read_csv('data/workforce_test_data.csv')

# imputation: median for numbers, most common value for text (nothing is missing in this data)
medians = train.median(numeric_only=True)
modes = train.mode().iloc[0]
train = train.fillna(medians).fillna(modes)
test = test.fillna(medians).fillna(modes)

# ordinal encoding
education = {'High School': 0, 'Associate': 1, "Bachelor's": 2, "Master's": 3}
adoption = {'Moderate': 0, 'High': 1, 'Transformative': 2}
for df in [train, test]:
    df['required_education'] = df['required_education'].map(education)
    df['ai_adoption_level'] = df['ai_adoption_level'].map(adoption)

# automation_risk_pct and projected_growth_2030 are not used because the label is a rule on them (leakage)
num_features = ['required_education', 'ai_adoption_level', 'median_salary_usd',
                'estimated_openings_2030', 'skill_transferability',
                'repetitive_task_score', 'retraining_feasibility_score']
features = ['job_title'] + num_features
X_train, y_train = train[features], train['future_outlook']
X_test, y_test = test[features], test['future_outlook']

preprocess = ColumnTransformer([
    ('onehot', OneHotEncoder(sparse_output=False), ['job_title']),
    ('scale', StandardScaler(), num_features)
])
cv = KFold(n_splits=3, shuffle=True, random_state=SEED)


def save(name):
    plt.savefig('figures/' + name + '.png', dpi=130, bbox_inches='tight')
    plt.close()


def tune(model, param1, values1, param2, values2, figure):
    pipe = Pipeline([('prep', preprocess), ('model', model)])
    params = {'model__' + param1: values1, 'model__' + param2: values2}
    grid = GridSearchCV(pipe, params, cv=cv, scoring='f1_macro')
    grid.fit(X_train, y_train)

    # rows = first hyperparameter, columns = second one
    scores = pd.DataFrame(grid.cv_results_).pivot(
        index='param_model__' + param1, columns='param_model__' + param2, values='mean_test_score')
    scores.index.name = param1
    scores.columns.name = param2
    print(scores.round(4))
    print('best:', grid.best_params_, round(grid.best_score_, 4))
    scores.plot(marker='o', figsize=(7, 4), ylabel='macro-F1 (cross-validation)',
                logx=param1 in ['n_neighbors', 'C'], title=type(model).__name__)
    save(figure)
    return grid


knn = tune(KNeighborsClassifier(),
           'n_neighbors', [1, 3, 5, 11, 21, 51, 101],
           'weights', ['uniform', 'distance'], '06_knn')

lr = tune(LogisticRegression(solver='saga', max_iter=300, tol=0.001, random_state=SEED),
          'C', [0.001, 0.01, 0.1, 1, 10, 100],
          'penalty', ['l1', 'l2'], '07_logistic_regression')

dt = tune(DecisionTreeClassifier(random_state=SEED),
          'max_depth', [1, 2, 3, 4, 6, 8],
          'min_samples_leaf', [1, 20, 100], '08_decision_tree')

rf = tune(RandomForestClassifier(random_state=SEED, n_jobs=-1),
          'n_estimators', [10, 50, 100],
          'max_depth', [3, 6, 10, 15], '09_random_forest')

# l1 removes features, l2 only makes the coefficients smaller
for penalty in ['l1', 'l2']:
    model = LogisticRegression(C=0.01, penalty=penalty, solver='saga', max_iter=300, tol=0.001, random_state=SEED)
    model.fit(preprocess.fit_transform(X_train), y_train)
    print(penalty, 'zero coefficients:', (model.coef_ == 0).sum(), 'of', model.coef_.size)

# do balanced class weights help?
balanced = LogisticRegression(C=1, penalty='l2', solver='saga', max_iter=300, tol=0.001,
                              class_weight='balanced', random_state=SEED)
pipe = Pipeline([('prep', preprocess), ('model', balanced)])
print('balanced weights:', cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1_macro').mean())

# test results
grids = {'knn': knn, 'logistic_regression': lr, 'decision_tree': dt, 'random_forest': rf}
metrics = {'seed': SEED, 'train_size': len(train), 'test_size': len(test), 'models': {}}

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for (name, grid), ax in zip(grids.items(), axes.flatten()):
    model = grid.best_estimator_  # already fitted on the full training set
    pred = model.predict(X_test)
    print(name)
    print(classification_report(y_test, pred, digits=3))

    metrics['models'][name] = {
        'best_params': grid.best_params_,
        'cv_macro_f1': grid.best_score_,
        'train_accuracy': model.score(X_train, y_train),
        'test': classification_report(y_test, pred, output_dict=True),
        'confusion_matrix_labels': classes,
        'confusion_matrix': confusion_matrix(y_test, pred, labels=classes).tolist()
    }
    joblib.dump(model, 'models/' + name + '.joblib')

    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=classes, ax=ax, cmap='Blues', colorbar=False,
                                            display_labels=['High', 'Transf.', 'Stable', 'At Risk'])
    ax.set_title(name)
plt.tight_layout()
save('10_confusion_matrices')

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

# what does the tree use?
best_tree = dt.best_estimator_
tree = best_tree.named_steps['model']
names = [n.split('__')[1] for n in best_tree.named_steps['prep'].get_feature_names_out()]
print(pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False).head())
plt.figure(figsize=(18, 8))
plot_tree(tree, max_depth=2, feature_names=names, class_names=tree.classes_, filled=True, fontsize=10)
save('11_tree')
