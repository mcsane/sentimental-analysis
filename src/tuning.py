import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

def tune_models(x_train, y_train,x_val, y_val):
    c_values = [0.01, 0.1, 1, 10, 100]

    results = []
    for c in c_values:
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        val_predictions = model.predict(x_val)
        train_f1 = f1_score(y_train, train_predictions, average='macro')
        val_f1 = f1_score(y_val, val_predictions, average='macro')
        results.append({
            'model': 'Logistic Regression',
            'C': c,
            'train_macro_f1': train_f1,
            'validation_macro_f1': val_f1
        })
    for c in c_values:
        model = LinearSVC(C=c)
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        val_predictions = model.predict(x_val)
        train_f1 = f1_score(y_train, train_predictions, average='macro')
        val_f1 = f1_score(y_val, val_predictions, average='macro')
        results.append({
            'model': 'Linear SVC',
            'C': c,
            'train_macro_f1': train_f1,
            'validation_macro_f1': val_f1
        })

    results_df = pd.DataFrame(results)
    return results_df