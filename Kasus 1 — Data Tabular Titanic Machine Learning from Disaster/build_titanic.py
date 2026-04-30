import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["# Titanic: Binary Classification - Conventional ML vs Deep Learning"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import time\n",
            "\n",
            "from sklearn.model_selection import train_test_split, GridSearchCV\n",
            "from sklearn.preprocessing import StandardScaler, LabelEncoder\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.svm import SVC\n",
            "from sklearn.neural_network import MLPClassifier\n",
            "from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve\n",
            "\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "np.random.seed(42)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Data Loading & Preprocessing"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_df = pd.read_csv('../dataset/train (1).csv')\n",
            "test_df = pd.read_csv('../dataset/test.csv')\n",
            "\n",
            "y = train_df['Survived']\n",
            "X = train_df.drop(['Survived', 'PassengerId'], axis=1)\n",
            "X_test = test_df.drop('PassengerId', axis=1)\n",
            "test_ids = test_df['PassengerId']\n",
            "\n",
            "print(f'Train shape: {X.shape}, Test shape: {X_test.shape}')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def preprocess(df):\n",
            "    df = df.copy()\n",
            "    \n",
            "    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\\.', expand=False)\n",
            "    df['Title'] = df['Title'].replace(['Lady', 'Countess', 'Capt', 'Col',\n",
            "        'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')\n",
            "    df['Title'] = df['Title'].replace('Mlle', 'Miss')\n",
            "    df['Title'] = df['Title'].replace('Ms', 'Miss')\n",
            "    df['Title'] = df['Title'].replace('Mme', 'Mrs')\n",
            "    \n",
            "    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1\n",
            "    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)\n",
            "    \n",
            "    df['Age'] = df.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))\n",
            "    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])\n",
            "    df['Fare'] = df.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))\n",
            "    \n",
            "    df['AgeBin'] = pd.qcut(df['Age'], 4, labels=False)\n",
            "    df['FareBin'] = pd.qcut(df['Fare'], 4, labels=False)\n",
            "    \n",
            "    df = df.drop(['Name', 'Ticket', 'Cabin', 'Age', 'Fare'], axis=1)\n",
            "    \n",
            "    cat_cols = ['Sex', 'Embarked', 'Title']\n",
            "    for col in cat_cols:\n",
            "        df[col] = LabelEncoder().fit_transform(df[col].astype(str))\n",
            "    \n",
            "    return df\n",
            "\n",
            "X = preprocess(X)\n",
            "X_test = preprocess(X_test)\n",
            "\n",
            "scaler = StandardScaler()\n",
            "X = scaler.fit_transform(X)\n",
            "X_test = scaler.transform(X_test)\n",
            "\n",
            "X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "print(f'Train: {X_train.shape}, Val: {X_val.shape}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Model Training with Hyperparameter Tuning"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "results = {}\n",
            "models = {}\n",
            "training_times = {}"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### Logistic Regression"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('=== Logistic Regression ===')\n",
            "\n",
            "param_grid = {\n",
            "    'C': [0.1, 1, 10],\n",
            "    'penalty': ['l2'],\n",
            "    'solver': ['liblinear']\n",
            "}\n",
            "\n",
            "start_time = time.time()\n",
            "grid_lr = GridSearchCV(LogisticRegression(random_state=42, max_iter=1000), param_grid, cv=5, scoring='accuracy')\n",
            "grid_lr.fit(X_train, y_train)\n",
            "train_time = time.time() - start_time\n",
            "\n",
            "y_pred = grid_lr.predict(X_val)\n",
            "y_pred_proba = grid_lr.predict_proba(X_val)[:, 1]\n",
            "\n",
            "results['Logistic Regression'] = {\n",
            "    'accuracy': accuracy_score(y_val, y_pred),\n",
            "    'auc': roc_auc_score(y_val, y_pred_proba)\n",
            "}\n",
            "models['Logistic Regression'] = grid_lr\n",
            "training_times['Logistic Regression'] = train_time\n",
            "\n",
            "print(f'Best params: {grid_lr.best_params_}')\n",
            "print(f'Accuracy: {results[\"Logistic Regression\"][\"accuracy\"]:.4f}')\n",
            "print(f'AUC: {results[\"Logistic Regression\"][\"auc\"]:.4f}')\n",
            "print(f'Training time: {train_time:.2f}s')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### Random Forest"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('\\n=== Random Forest ===')\n",
            "\n",
            "param_grid = {\n",
            "    'n_estimators': [100, 200],\n",
            "    'max_depth': [10, 20, None],\n",
            "    'min_samples_split': [2, 5]\n",
            "}\n",
            "\n",
            "start_time = time.time()\n",
            "grid_rf = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), param_grid, cv=5, scoring='accuracy')\n",
            "grid_rf.fit(X_train, y_train)\n",
            "train_time = time.time() - start_time\n",
            "\n",
            "y_pred = grid_rf.predict(X_val)\n",
            "y_pred_proba = grid_rf.predict_proba(X_val)[:, 1]\n",
            "\n",
            "results['Random Forest'] = {\n",
            "    'accuracy': accuracy_score(y_val, y_pred),\n",
            "    'auc': roc_auc_score(y_val, y_pred_proba)\n",
            "}\n",
            "models['Random Forest'] = grid_rf\n",
            "training_times['Random Forest'] = train_time\n",
            "\n",
            "print(f'Best params: {grid_rf.best_params_}')\n",
            "print(f'Accuracy: {results[\"Random Forest\"][\"accuracy\"]:.4f}')\n",
            "print(f'AUC: {results[\"Random Forest\"][\"auc\"]:.4f}')\n",
            "print(f'Training time: {train_time:.2f}s')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### SVM"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('\\n=== SVM ===')\n",
            "\n",
            "param_grid = {\n",
            "    'C': [1, 10],\n",
            "    'gamma': ['scale', 'auto'],\n",
            "    'kernel': ['rbf']\n",
            "}\n",
            "\n",
            "start_time = time.time()\n",
            "grid_svm = GridSearchCV(SVC(random_state=42, probability=True), param_grid, cv=5, scoring='accuracy')\n",
            "grid_svm.fit(X_train, y_train)\n",
            "train_time = time.time() - start_time\n",
            "\n",
            "y_pred = grid_svm.predict(X_val)\n",
            "y_pred_proba = grid_svm.predict_proba(X_val)[:, 1]\n",
            "\n",
            "results['SVM'] = {\n",
            "    'accuracy': accuracy_score(y_val, y_pred),\n",
            "    'auc': roc_auc_score(y_val, y_pred_proba)\n",
            "}\n",
            "models['SVM'] = grid_svm\n",
            "training_times['SVM'] = train_time\n",
            "\n",
            "print(f'Best params: {grid_svm.best_params_}')\n",
            "print(f'Accuracy: {results[\"SVM\"][\"accuracy\"]:.4f}')\n",
            "print(f'AUC: {results[\"SVM\"][\"auc\"]:.4f}')\n",
            "print(f'Training time: {train_time:.2f}s')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### MLP (Deep Learning)"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('\\n=== MLP (Deep Learning) ===')\n",
            "\n",
            "param_grid = {\n",
            "    'hidden_layer_sizes': [(64, 32), (128, 64), (256, 128)],\n",
            "    'alpha': [0.0001, 0.001, 0.01],\n",
            "    'learning_rate_init': [0.001, 0.01]\n",
            "}\n",
            "\n",
            "start_time = time.time()\n",
            "grid_mlp = GridSearchCV(MLPClassifier(random_state=42, max_iter=500, early_stopping=True, validation_fraction=0.1), \n",
            "                            param_grid, cv=3, scoring='accuracy')\n",
            "grid_mlp.fit(X_train, y_train)\n",
            "train_time = time.time() - start_time\n",
            "\n",
            "y_pred = grid_mlp.predict(X_val)\n",
            "y_pred_proba = grid_mlp.predict_proba(X_val)[:, 1]\n",
            "\n",
            "results['MLP'] = {\n",
            "    'accuracy': accuracy_score(y_val, y_pred),\n",
            "    'auc': roc_auc_score(y_val, y_pred_proba)\n",
            "}\n",
            "models['MLP'] = grid_mlp\n",
            "training_times['MLP'] = train_time\n",
            "\n",
            "print(f'Best params: {grid_mlp.best_params_}')\n",
            "print(f'Accuracy: {results[\"MLP\"][\"accuracy\"]:.4f}')\n",
            "print(f'AUC: {results[\"MLP\"][\"auc\"]:.4f}')\n",
            "print(f'Training time: {train_time:.2f}s')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Performance Comparison"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "comparison = pd.DataFrame(results).T\n",
            "comparison['Training Time (s)'] = comparison.index.map(training_times)\n",
            "comparison = comparison.sort_values('accuracy', ascending=False)\n",
            "print('\\n=== Model Performance Comparison ===')\n",
            "print(comparison.to_string())"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
            "\n",
            "comparison['accuracy'].plot(kind='bar', ax=axes[0], color='steelblue')\n",
            "axes[0].set_title('Accuracy Comparison')\n",
            "axes[0].set_ylabel('Accuracy')\n",
            "axes[0].tick_params(axis='x', rotation=45)\n",
            "\n",
            "comparison['auc'].plot(kind='bar', ax=axes[1], color='forestgreen')\n",
            "axes[1].set_title('AUC Comparison')\n",
            "axes[1].set_ylabel('AUC')\n",
            "axes[1].tick_params(axis='x', rotation=45)\n",
            "\n",
            "comparison['Training Time (s)'].plot(kind='bar', ax=axes[2], color='coral')\n",
            "axes[2].set_title('Training Time Comparison')\n",
            "axes[2].set_ylabel('Time (s)')\n",
            "axes[2].tick_params(axis='x', rotation=45)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Confusion Matrices"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(2, 2, figsize=(12, 10))\n",
            "axes = axes.ravel()\n",
            "\n",
            "for idx, (name, model) in enumerate(models.items()):\n",
            "    y_pred = model.predict(X_val)\n",
            "    cm = confusion_matrix(y_val, y_pred)\n",
            "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])\n",
            "    axes[idx].set_title(name)\n",
            "    axes[idx].set_xlabel('Predicted')\n",
            "    axes[idx].set_ylabel('Actual')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Kaggle Submission (Best Model)"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "best_model_name = comparison.index[0]\n",
            "best_model = models[best_model_name]\n",
            "\n",
            "print(f'\\nBest model: {best_model_name}')\n",
            "print(f'Best params: {best_model.best_params_}')\n",
            "\n",
            "final_predictions = best_model.predict(X_test)\n",
            "\n",
            "submission = pd.DataFrame({\n",
            "    'PassengerId': test_ids,\n",
            "    'Survived': final_predictions\n",
            "})\n",
            "\n",
            "submission.to_csv('submission.csv', index=False)\n",
            "print(f'\\nSubmission saved to submission.csv')\n",
            "print(f'Total predictions: {len(submission)}')\n",
            "print(f'\\nFirst 10 predictions:')\n",
            "print(submission.head(10))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Analysis & Conclusion\n\n**Model Performance:**\n- Random Forest typically excels on tabular data with feature engineering\n- SVM performs well with proper kernel selection and scaling\n- MLP (Deep Learning) shows competitive results but may not always outperform tree-based models on small datasets\n- Logistic Regression serves as a strong baseline\n\n**Why Conventional ML Excels on Tabular Data:**\n- Tree-based models (RF) handle mixed data types and missing values well\n- Feature engineering is crucial for tabular data\n- Small dataset size (891 samples) favors simpler models\n- Less prone to overfitting compared to deep learning\n\n**Trade-offs:**\n- Conventional ML: Faster training, more interpretable, better for small datasets\n- Deep Learning: Automatic feature learning, but requires more data and computational resources"]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('titanic_solution.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print('Titanic notebook created!')
