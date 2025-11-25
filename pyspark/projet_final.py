from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col, count, isnan, udf
from pyspark.sql.types import IntegerType, FloatType
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import matplotlib.pyplot as plt
import seaborn as sns

# 🔸 Création d'une session Spark
spark = SparkSession.builder \
    .appName("ChurnPrediction") \
    .getOrCreate()


df = spark.read.csv("/app/data/Data4.csv", header=True, inferSchema=True)


df = df.drop("customerID")


cols_no_internet = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
for colname in cols_no_internet:
    df = df.withColumn(colname, when(col(colname) == "No internet service", "No").otherwise(col(colname)))


df = df.withColumn("MultipleLines", when(col("MultipleLines") == "No phone service", "No").otherwise(col("MultipleLines")))


df = df.withColumn("TotalCharges", when(col("TotalCharges") == " ", None).otherwise(col("TotalCharges").cast("float")))


df = df.na.drop()


binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'OnlineSecurity',
               'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling']


indexers = [StringIndexer(inputCol=col, outputCol=col+"_index", handleInvalid='keep') for col in binary_cols]


cat_map_udfs = {
    "InternetService": udf(lambda s: 0 if s == "No" else (1 if s == "Fiber optic" else 2), IntegerType()),
    "Contract": udf(lambda s: 0 if s == "Month-to-month" else (1 if s == "One year" else 2), IntegerType()),
    "PaymentMethod": udf(lambda s: 0 if s == "Electronic check" else (1 if s == "Mailed check" else (2 if s == "Bank transfer (automatic)" else 3)), IntegerType())
}


for colname, func in cat_map_udfs.items():
    df = df.withColumn(colname + "_cat", func(col(colname)))

# 🔸 Fonction de catégorisation de valeurs numériques continues
def categorize(value, bounds):
    for i, bound in enumerate(bounds):
        if value < bound:
            return i
    return len(bounds)

# 🔸 Création des colonnes catégorisées à partir de valeurs numériques continues
monthly_udf = udf(lambda x: categorize(x, [20, 40, 60, 80, 100]), IntegerType())
total_udf = udf(lambda x: categorize(x, [1000, 2000, 3000, 5000, 7000]), IntegerType())
tenure_udf = udf(lambda x: categorize(x, [12, 24, 36, 48, 60, 72]), IntegerType())

# 🔸 Application des UDF pour créer des catégories
df = df.withColumn("MonthlyCharges_cat", monthly_udf(col("MonthlyCharges")))
df = df.withColumn("TotalCharges_cat", total_udf(col("TotalCharges")))
df = df.withColumn("tenure_cat", tenure_udf(col("tenure")))

# 🔸 Création de la colonne cible 'label' : 1 si Churn = Yes, sinon 0
df = df.withColumn("label", when(col("Churn") == "Yes", 1).otherwise(0))

# 🔸 Définition des colonnes de caractéristiques à utiliser
feature_cols = [col + "_index" for col in binary_cols] + \
               ["InternetService_cat", "Contract_cat", "PaymentMethod_cat",
                "MonthlyCharges_cat", "TotalCharges_cat", "tenure_cat"]

# 🔸 Assemblage des caractéristiques dans une seule colonne 'features'
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# 🔸 Création du modèle Random Forest (100 arbres, profondeur max de 15)
rf = RandomForestClassifier(featuresCol="features", labelCol="label", maxDepth=15, numTrees=100)

# 🔸 Création du pipeline de transformation + modèle
pipeline = Pipeline(stages=indexers + [assembler, rf])

# 🔸 Séparation des données en jeu d'entraînement (80%) et de test (20%)
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)

# 🔸 Entraînement du modèle sur les données d'entraînement
model = pipeline.fit(train_data)

# 🔸 Prédiction sur les données de test
predictions = model.transform(test_data)

# 🔸 Évaluation du modèle avec précision (accuracy)
evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator.evaluate(predictions)
print(f"Accuracy: {accuracy:.4f}")

# 🔸 Évaluation avec le score F1 (équilibre entre précision et rappel)
evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
f1 = evaluator_f1.evaluate(predictions)
print(f"F1 Score: {f1:.4f}")
