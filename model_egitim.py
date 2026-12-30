"""Karar ağacını eğitir, otomat durumlarını çıkarır ve gürültü testlerini kaydeder."""

import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from gurultu import SENARYOLAR, boz, model_girdisi

print("1. Veri hazırlanıyor...")
df = pd.read_csv('train.csv')[['Survived', 'Pclass', 'Sex', 'Age']]
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Age'] = df['Age'].fillna(df['Age'].mean())

X = df[['Pclass', 'Sex', 'Age']]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("2. Karar ağacı eğitiliyor...")
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# Her düğüm bir durum; "hayatta kaldı" diyen yapraklar kabul durumu
agac = clf.tree_
Q = [f"q_{i}" for i in range(agac.node_count)]
F = [f"q_{i}" for i in range(agac.node_count)
     if agac.children_left[i] == -1 and np.argmax(agac.value[i]) == 1]

print("3. Gürültü testleri yapılıyor...")
noise_levels = [round(0.1 * i, 1) for i in range(11)]
results = {
    s: [accuracy_score(y_test, clf.predict(model_girdisi(boz(X_test, s, o)))) for o in noise_levels]
    for s in SENARYOLAR
}

with open('model_artifacts.pkl', 'wb') as f:
    pickle.dump({
        'model': clf, 'noise_levels': noise_levels, 'results': results,
        'X_test': X_test, 'y_test': y_test, 'Q': Q, 'F': F, 'q0': 'q_0',
    }, f)
print("Tamam: model_artifacts.pkl kaydedildi.")
