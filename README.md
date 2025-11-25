# 📊 Projet de Prédiction de Churn Client

## 📋 Description du Projet

Ce projet vise à prédire le **churn** (désabonnement) des clients d'une entreprise de télécommunications en utilisant des techniques de Machine Learning. Deux implémentations sont fournies :
- **Version Pandas/Scikit-learn** : Pour l'analyse exploratoire et le prototypage
- **Version PySpark** : Pour le traitement à grande échelle et la production

## 🎯 Objectif

Identifier les clients susceptibles de quitter l'entreprise afin de mettre en place des stratégies de rétention ciblées et réduire le taux d'attrition.

## 📁 Structure du Projet

```
projet-churn/
│
├── data/
│   └── Data4.csv                    # Dataset source
│
├── notebooks/
│   └── projet_final.ipynb           # Analyse exploratoire (Pandas)
│
├── src/
│   └── pyspark_churn_prediction.py  # Pipeline PySpark
│
├── README.md                         # Documentation
└── requirements.txt                  # Dépendances Python
```

## 📊 Dataset

Le dataset contient **7 043 observations** (après nettoyage) avec les caractéristiques suivantes :

### Variables Démographiques
- **gender** : Genre du client (Male/Female)
- **Partner** : Le client a-t-il un partenaire ? (Yes/No)
- **Dependents** : Le client a-t-il des personnes à charge ? (Yes/No)

### Services de Télécommunication
- **PhoneService** : Service téléphonique (Yes/No)
- **MultipleLines** : Lignes multiples (Yes/No)
- **InternetService** : Type de service Internet (DSL/Fiber optic/No)

### Services Additionnels
- **OnlineSecurity** : Sécurité en ligne (Yes/No)
- **OnlineBackup** : Sauvegarde en ligne (Yes/No)
- **DeviceProtection** : Protection des appareils (Yes/No)
- **TechSupport** : Support technique (Yes/No)
- **StreamingTV** : Streaming TV (Yes/No)
- **StreamingMovies** : Streaming de films (Yes/No)

### Informations Contractuelles
- **Contract** : Type de contrat (Month-to-month/One year/Two year)
- **PaperlessBilling** : Facturation sans papier (Yes/No)
- **PaymentMethod** : Méthode de paiement

### Métriques Financières
- **tenure** : Nombre de mois d'ancienneté
- **MonthlyCharges** : Frais mensuels
- **TotalCharges** : Frais totaux cumulés

### Variable Cible
- **Churn** : Le client a-t-il quitté l'entreprise ? (Yes/No)

## 🔧 Preprocessing & Feature Engineering

### 1. Nettoyage des Données
- Suppression de la colonne `customerID` (non pertinente)
- Gestion des valeurs manquantes dans `TotalCharges` (11 lignes supprimées)
- Harmonisation des réponses "No internet service" → "No"
- Harmonisation des réponses "No phone service" → "No"

### 2. Encodage des Variables

#### Variables Binaires
One-Hot Encoding appliqué avec `drop_first=True` pour éviter la multicolinéarité :
- gender, Partner, Dependents, PhoneService, MultipleLines
- OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport
- StreamingTV, StreamingMovies, PaperlessBilling

#### Variables Catégorielles Ordinales
Encodage manuel par ordre de valeur :

**InternetService** :
- 0 : No
- 1 : Fiber optic
- 2 : DSL

**Contract** :
- 0 : Month-to-month
- 1 : One year
- 2 : Two year

**PaymentMethod** :
- 0 : Electronic check
- 1 : Mailed check
- 2 : Bank transfer (automatic)
- 3 : Credit card (automatic)

### 3. Discrétisation des Variables Continues

#### MonthlyCharges (6 catégories)
- 0 : < 20$ (very low)
- 1 : 20-40$ (low)
- 2 : 40-60$ (medium-low)
- 3 : 60-80$ (medium-high)
- 4 : 80-100$ (high)
- 5 : ≥ 100$ (very high)

#### TotalCharges (6 catégories)
- 0 : < 1000$ (very low)
- 1 : 1000-2000$ (low)
- 2 : 2000-3000$ (medium-low)
- 3 : 3000-5000$ (medium-high)
- 4 : 5000-7000$ (high)
- 5 : ≥ 7000$ (very high)

#### Tenure (7 catégories)
- 0 : < 12 mois (very low)
- 1 : 12-24 mois (low)
- 2 : 24-36 mois (medium-low)
- 3 : 36-48 mois (medium)
- 4 : 48-60 mois (medium-high)
- 5 : 60-72 mois (high)
- 6 : ≥ 72 mois (very high)

### 4. Gestion du Déséquilibre des Classes

**Problème** : Le dataset est déséquilibré (73% No Churn vs 27% Churn)

**Solution** : Application de **SMOTE** (Synthetic Minority Over-sampling Technique)
- Génération de nouveaux exemples synthétiques de la classe minoritaire
- Équilibrage à 50%-50% après SMOTE
- Amélioration des performances sur la classe minoritaire

## 🤖 Modèles Implémentés

### Version Pandas/Scikit-learn

#### 1. Random Forest Classifier
```python
RandomForestClassifier(max_depth=15, random_state=42)
```
- **Accuracy** : ~80%
- **F1-score** : Élevé
- Optimisation par GridSearchCV sur `max_depth`

#### 2. Support Vector Machine (SVM)
```python
SVC(kernel='rbf', random_state=42)
```
- **Kernel** : RBF (Radial Basis Function)
- Efficace pour les données non-linéaires

#### 3. Logistic Regression
```python
LogisticRegression(max_iter=1000, random_state=42)
```
- Modèle de baseline simple et interprétable

### Version PySpark

#### Random Forest (Production)
```python
RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    maxDepth=15,
    numTrees=100
)
```
- **Pipeline complet** avec StringIndexer + VectorAssembler
- **Split** : 80% train / 20% test
- Scalable pour de grands volumes de données

## 📈 Résultats & Métriques

### Métriques d'Évaluation
- **Accuracy** : Proportion de prédictions correctes
- **F1-Score** : Moyenne harmonique entre précision et rappel
- **Matrice de Confusion** : Visualisation des vrais/faux positifs et négatifs
- **Classification Report** : Précision, rappel et F1 par classe

### Analyse de Corrélation

Les variables les plus corrélées avec le Churn :
1. **Contract** (type de contrat)
2. **TotalCharges** (frais totaux)
3. **Tenure** (ancienneté)
4. **InternetService** (type de connexion)
5. **OnlineSecurity** et **TechSupport**

### Feature Selection
Suppression des variables faiblement corrélées :
- `gender_Male`
- `PhoneService_Yes`

## 🚀 Installation & Exécution

### Prérequis
```bash
Python 3.8+
pip install -r requirements.txt
```

### Dependencies (requirements.txt)
```
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
seaborn==0.12.2
matplotlib==3.7.2
imbalanced-learn==0.11.0
pyspark==3.5.0
```

### Exécution - Version Pandas
```bash
jupyter notebook notebooks/projet_final.ipynb
```

### Exécution - Version PySpark
```bash
spark-submit src/pyspark_churn_prediction.py
```

Ou avec Docker :
```bash
docker run -v $(pwd)/data:/app/data -it pyspark-image python pyspark_churn_prediction.py
```

## 📊 Visualisations

Le notebook contient plusieurs visualisations :
- **Heatmap de corrélation** : Relations entre variables
- **Matrice de confusion** : Performance du modèle
- **Distribution des valeurs uniques** : Exploration des données
- **Barplot des corrélations** : Variables impactant le churn

## 💡 Insights Clés

1. **Les contrats à court terme** (month-to-month) ont un taux de churn significativement plus élevé
2. **Les services additionnels** (OnlineSecurity, TechSupport) réduisent le churn
3. **Les nouveaux clients** (tenure faible) sont plus susceptibles de partir
4. **Fiber optic** montre une corrélation avec un churn plus élevé
5. **Electronic check** comme méthode de paiement est associé à plus de churn

## 🎯 Recommandations Business

1. **Encourager les contrats long-terme** : Offrir des promotions pour les contrats annuels
2. **Proposer des services de sécurité** : Inclure OnlineSecurity dans les offres de base
3. **Programme de fidélisation** : Cibler les clients avec tenure < 12 mois
4. **Améliorer l'expérience Fiber optic** : Investiguer les problèmes de satisfaction
5. **Diversifier les moyens de paiement** : Encourager les paiements automatiques

## 🔮 Améliorations Futures

- [ ] Tester d'autres algorithmes (XGBoost, LightGBM, Neural Networks)
- [ ] Effectuer un feature engineering plus poussé
- [ ] Implémenter une validation croisée stratifiée
- [ ] Créer une API REST pour les prédictions en temps réel
- [ ] Développer un dashboard interactif (Streamlit/Dash)
- [ ] Ajouter l'analyse SHAP pour l'interprétabilité
- [ ] Optimisation des hyperparamètres avec Optuna

## 👥 Auteurs

Doula salma - Projet de Machine Learning


