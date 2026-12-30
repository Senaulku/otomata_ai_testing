import os
import sys
import pickle

try:
    import pandas as pd
    import numpy as np
    import sklearn
except ImportError:
    print("Eksik temel kütüphaneler yükleniyor...")
    os.system(f"{sys.executable} -m pip install pandas numpy scikit-learn")
    import pandas as pd
    import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("1. Aşama: Giriş Alfabesi Kurulumu (Resmi Rapor Standartı)...")
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    df = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

df = df[['Survived', 'Pclass', 'Sex', 'Age']]
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Age'] = df['Age'].fillna(df['Age'].mean())

X = df[['Pclass', 'Sex', 'Age']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("2. Aşama: Matematiksel DFA Kuralları Eğitiliyor...")
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_train, y_train)

num_nodes = clf.tree_.node_count
Q_states = [f"q_{i}" for i in range(num_nodes)] 
q0_start = "q_0"                               

F_accept = [] 
for i in range(num_nodes):
    if clf.tree_.children_left[i] == -1: 
        class_idx = np.argmax(clf.tree_.value[i])
        if class_idx == 1:  
            F_accept.append(f"q_{i}")

def corrupt_age_stochastic(X_data, level):
    X_noisy = X_data.copy()
    if level > 0:
        np.random.seed(42)
        noise = level * np.random.randn(len(X_noisy)) * X_noisy['Age']
        X_noisy['Age'] = X_noisy['Age'] + noise
    return X_noisy

def corrupt_sex_bitflip(X_data, level):
    X_noisy = X_data.copy()
    if level > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_noisy)) < level
        X_noisy.loc[mask, 'Sex'] = 1 - X_noisy.loc[mask, 'Sex']
    return X_noisy

def corrupt_pclass_permutation(X_data, level):
    X_noisy = X_data.copy()
    if level > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_noisy)) < level
        random_classes = np.random.choice([1, 2, 3], size=len(X_noisy))
        X_noisy.loc[mask, 'Pclass'] = random_classes[mask]
    return X_noisy

print("3. Aşama: Kademeli Kırılma Noktası Analiz Döngüsü...")
noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
results_manifest = {'Age': [], 'Sex': [], 'Pclass': [], 'All_Combined': [], 'Epsilon_Loss': []}

for lvl in noise_levels:
    results_manifest['Age'].append(accuracy_score(y_test, clf.predict(corrupt_age_stochastic(X_test, lvl))))
    results_manifest['Sex'].append(accuracy_score(y_test, clf.predict(corrupt_sex_bitflip(X_test, lvl))))
    results_manifest['Pclass'].append(accuracy_score(y_test, clf.predict(corrupt_pclass_permutation(X_test, lvl))))
    
    X_kaos = corrupt_age_stochastic(X_test, lvl)
    X_kaos = corrupt_sex_bitflip(X_kaos, lvl)
    X_kaos = corrupt_pclass_permutation(X_kaos, lvl)
    results_manifest['All_Combined'].append(accuracy_score(y_test, clf.predict(X_kaos)))
    
    X_eps = X_test.copy()
    if lvl > 0:
        np.random.seed(42)
        mask = np.random.rand(len(X_eps)) < lvl
        X_eps.loc[mask, 'Age'] = 29  # kayıp yaş, app.py ile aynı şekilde 29 ile doldurulur
    results_manifest['Epsilon_Loss'].append(accuracy_score(y_test, clf.predict(X_eps)))

print("4. Aşama: Akademik Çıktılar Kaydediliyor...")
artifacts = {
    'model': clf, 'noise_levels': noise_levels, 'results': results_manifest,
    'X_test': X_test, 'y_test': y_test, 'Q': Q_states, 'F': F_accept, 'q0': q0_start
}

with open('model_artifacts.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

print("✅ 'model_artifacts.pkl' başarıyla tamamlandı!")