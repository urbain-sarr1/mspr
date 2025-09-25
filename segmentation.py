from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, avg, countDistinct, to_date, sha2
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import vector_to_array
import matplotlib.pyplot as plt
import os
import shutil

print("\n>> PIPELINE DE SEGMENTATION CLIENT LANCÉ <<\n")

# 1. Initialisation Spark
spark = SparkSession.builder.appName("SegmentationClientsAmazing") \
    .config("spark.driver.memory", "3g") \
    .config("spark.executor.cores", "4") \
    .getOrCreate()


# 2. Chargement et netoyage
def load_and_clean_data(paths):
    print(" Chargement et netoyage des données")
    df = None
    for path in paths:
        temp_df = spark.read.csv(path, header=True, inferSchema=True)
        df = temp_df if df is None else df.union(temp_df)

    df = df.dropDuplicates()
    df = df.fillna({"brand": "unknown", "category_code": "unknown"})
    df = df.filter(col("user_session").isNotNull())
    df = df.withColumn("user_id", sha2(col("user_id").cast("string"), 256))
    df = df.withColumn("event_date", to_date("event_time"))

    # Sauvegarde temporaire
    os.makedirs("clean_data", exist_ok=True)
    df = df.repartition(5)  # Divise le DataFrame en 5 partitions
    df.write.mode("overwrite").option("header", True).csv("/clean_data/cleaned_tmp")

    # Renommage propre
    tmp_path = "/clean_data/cleaned_tmp"
    final_path = "/clean_data/cleaned.csv"
    for file in os.listdir(tmp_path):
        if file.endswith(".csv"):
            shutil.move(os.path.join(tmp_path, file), final_path)
    shutil.rmtree(tmp_path)

    return df


# 3. Feature engineering
def prepare_user_features(df_clean):
    print(" Création des features utilisateur")
    df_clean = df_clean.repartition("user_id") 
    df_users = df_clean.groupBy("user_id").agg(
        count("*").alias("nb_event"),
        countDistinct("user_session").alias("nb_sessions"),
        count(when(col("event_type") == "view", True)).alias("nb_views"),
        count(when(col("event_type") == "cart", True)).alias("nb_carts"),
        count(when(col("event_type") == "purchase", True)).alias("nb_purchases"),
        avg(when(col("event_type") == "view", col("price"))).alias("avg_price_viewed"),
        avg(when(col("event_type") == "purchase", col("price"))).alias("avg_price_purchases"),
        countDistinct("event_date").alias("nb_days_active")
    )

    df_users = df_users.withColumn("conversion_rate", when(col("nb_event") > 0, col("nb_purchases") / col("nb_event")))
    df_users = df_users.withColumn("view_to_cart_rate", when(col("nb_views") > 0, col("nb_carts") / col("nb_views")))
    df_users = df_users.withColumn("cart_to_purchase_rate", when(col("nb_carts") > 0, col("nb_purchases") / col("nb_carts")))

    # Sauvegarde
    os.makedirs("output", exist_ok=True)
    df_users = df_users.repartition(5)  # Divise le DataFrame en 5 partitions
    df_users.write.mode("overwrite").option("header", True).csv("/output/user_features_tmp")

    tmp_path = "/output/user_features_tmp"
    final_path = "/output/user_features.csv"
    for file in os.listdir(tmp_path):
        if file.endswith(".csv"):
            shutil.move(os.path.join(tmp_path, file), final_path)
    shutil.rmtree(tmp_path)

    return df_users


# 4. Clustering
def run_clustering(df_users, k=4):
    print(" Clustering en cours")
    features_col = ["nb_days_active", "cart_to_purchase_rate", "view_to_cart_rate"]
    for col_name in features_col:
        df_users = df_users.withColumn(col_name, col(col_name).cast("double")).na.fill({col_name: 0})

    assembler = VectorAssembler(inputCols=features_col, outputCol="features")
    df_vector = assembler.transform(df_users)

    scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withMean=True, withStd=True)
    df_scaled = scaler.fit(df_vector).transform(df_vector)

    kmeans = KMeans(featuresCol="scaled_features", predictionCol="cluster", k=k, seed=42)
    model = kmeans.fit(df_scaled)
    df_clustered = model.transform(df_scaled)

    evaluator = ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster", metricName="silhouette")
    score = evaluator.evaluate(df_clustered)
    print(f" Silhouette Score = {score:.4f}")

    # Sauvegardes
    model_output_path = "/output/model"
    cluster_output_path = "/output/clusters"
    os.makedirs(model_output_path, exist_ok=True)
    os.makedirs(cluster_output_path, exist_ok=True)

    model.write().overwrite().save(model_output_path)
    df_clustered.write.mode("overwrite").parquet(cluster_output_path)

    # Sauvegarde du score
    with open("/output/silhouette_score.txt", "w") as f:
        f.write(f"Silhouette Score: {score:.4f}")

    print(" Modèle et clusters sauvegardés.")
    return df_clustered


# 5. Visualisation PCA 3D
def visualize_clusters(df_clustered):
    print(" Affichage du graphe 3D PCA")

    pca = PCA(k=3, inputCol="scaled_features", outputCol="pca_features")
    df_pca = pca.fit(df_clustered).transform(df_clustered)
    df_plot = df_pca.withColumn("pca_array", vector_to_array("pca_features"))
    df_plot = df_plot.withColumn("pca_1", df_plot["pca_array"][0]) \
                     .withColumn("pca_2", df_plot["pca_array"][1]) \
                     .withColumn("pca_3", df_plot["pca_array"][2])

    pandas_df = df_plot.select("pca_1", "pca_2", "pca_3", "cluster").toPandas()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        pandas_df["pca_1"], pandas_df["pca_2"], pandas_df["pca_3"],
        c=pandas_df["cluster"], cmap='viridis', alpha=0.6
    )
    ax.set_title("Clusters de clients - PCA 3D")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    plt.tight_layout()

    os.makedirs("/output/clusters", exist_ok=True)
    plt.savefig("/output/clusters/graph3d_pca.png")
    print("📸 Graphe sauvegardé graph3d_pca.png")
    plt.show()


# 6. Résumé terminal
def summarize_and_explain_clusters(df_clustered):
    print(" Résumé des clusters")
    df_summary = df_clustered.groupBy("cluster").agg(
        count("*").alias("nb_users"),
        avg("nb_event").alias("avg_events"),
        avg("nb_sessions").alias("avg_sessions"),
        avg("conversion_rate").alias("avg_conversion_rate"),
        avg("avg_price_purchases").alias("avg_price_purchases")
    )
    df_summary.show(truncate=False)

    print("\n Explication des clusters")
    df_summary_pd = df_summary.toPandas()
    for _, row in df_summary_pd.iterrows():
        cluster = int(row["cluster"])
        description = f"\n Cluster {cluster} ({int(row['nb_users'])} utilisateurs):\n"
        description += "  - " + ("Très actif" if row["avg_events"] > 200 else "Modérément actif" if row["avg_events"] > 100 else "Peu actif") + "\n"
        description += "  - " + ("Sessions fréquentes" if row["avg_sessions"] > 50 else "Sessions régulières" if row["avg_sessions"] > 20 else "Sessions rares") + "\n"
        description += "  - " + ("Excellent taux de conversion" if row["avg_conversion_rate"] > 0.3 else "Taux de conversion moyen" if row["avg_conversion_rate"] > 0.1 else "Faible taux de conversion") + "\n"
        description += "  - " + ("Achats coûteux" if row["avg_price_purchases"] > 500 else "Achats moyens" if row["avg_price_purchases"] > 100 else "Achats peu onéreux") + "\n"
        print(description)


# 7. Exécution
if __name__ == "__main__":
    file_paths = ["data/2019-Oct.csv"]
    df_clean = load_and_clean_data(file_paths)
    df_users = prepare_user_features(df_clean)
    df_clustered = run_clustering(df_users, k=4)
    visualize_clusters(df_clustered)
    summarize_and_explain_clusters(df_clustered)
    print("\n PIPELINE TERMINÉ AVEC SUCCÈS")
