from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.sql.types import IntegerType  # Import IntegerType for explicit casting
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.pipeline import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


def main():
    """
    Main function to run the CS:GO match prediction project.
    """
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("CSGO Match Prediction") \
        .getOrCreate()

    # --- 1. Problem Identification ---
    # The goal is to predict the winner of a CS:GO match based on various in-game factors.
    # This is a binary classification problem: will Team 1 win or lose?

    # --- 2. Finding Target Data ---
    # The data is from the "CS:GO Professional Matches" dataset on Kaggle.
    # We will use 'results.csv' and 'picks.csv'.

    # --- 3. Data Collection ---
    # Assuming the data is downloaded and available in the current directory.
    print("--- Loading Data ---")
    try:
        # Load the datasets provided by the user
        results_df = spark.read.csv("data/results.csv", header=True, inferSchema=True)
        picks_df = spark.read.csv("data/picks.csv", header=True, inferSchema=True)
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please make sure 'results.csv' and 'picks.csv' are in the same directory.")
        spark.stop()
        return

    # --- 4. Data Analysis and Preparation ---
    print("--- Data Analysis and Preparation ---")

    # Select necessary columns and rename for clarity
    results_df = results_df.select(
        col('match_id'),
        col('_map').alias('map'),
        col('rank_1').alias('t1_world_rank'),
        col('rank_2').alias('t2_world_rank'),
        col('match_winner')
    )
    df = results_df.join(picks_df.distinct(), on='match_id', how='inner')
    df = df.withColumn('best_of', col('best_of').cast(IntegerType()))
    picks_df = picks_df.select('match_id', 'best_of')

    # Join the datasets on match_id
    # We use a distinct() on picks_df to avoid duplicate rows for the same match_id


    # Feature Engineering and Cleaning
    # Create the target variable 'winner' (1 if team_1 wins, 0 if team_2 wins)
    # The original 'match_winner' column has 1 for team_1 and 2 for team_2
    df = df.withColumn('winner', when(col('match_winner') == 1, 1).otherwise(0))

    # Drop rows with null values in key columns (this will now also drop rows where 'best_of' was invalid)
    df = df.na.drop(subset=['t1_world_rank', 't2_world_rank', 'best_of', 'map', 'winner'])

    # Select relevant features for the model
    feature_cols = [
        't1_world_rank',
        't2_world_rank',
        'best_of',
        'map'
    ]
    df = df.select(feature_cols + ['winner'])

    # Convert categorical features to numerical using a pipeline
    categorical_cols = ['map']
    numerical_cols = ['t1_world_rank', 't2_world_rank', 'best_of']

    indexers = [StringIndexer(inputCol=c, outputCol=c + "_index", handleInvalid="keep") for c in categorical_cols]
    encoders = [OneHotEncoder(inputCol=indexer.getOutputCol(), outputCol=indexer.getOutputCol() + "_ohe") for indexer in
                indexers]

    # Assemble all features into a single vector
    assembler_inputs = [encoder.getOutputCol() for encoder in encoders] + numerical_cols
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

    # The pipeline will execute the indexing, encoding, and assembling steps in order.
    pipeline = Pipeline(stages=indexers + encoders + [assembler])
    pipeline_model = pipeline.fit(df)
    transformed_df = pipeline_model.transform(df)

    # Split data into training and testing sets
    train_data, test_data = transformed_df.randomSplit([0.8, 0.2], seed=42)
    print(f"Training data count: {train_data.count()}")
    print(f"Testing data count: {test_data.count()}")

    # --- 5. Forming Model ---
    print("--- Model Training ---")


    # Model 1: Logistic Regression
    lr = LogisticRegression(featuresCol='features', labelCol='winner')
    lr_model = lr.fit(train_data)

    # Model 2: Random Forest
    rf = RandomForestClassifier(featuresCol='features', labelCol='winner', seed=42)
    rf_model = rf.fit(train_data)

    # Model 3: Gradient-Boosted Trees
    gbt = GBTClassifier(featuresCol='features', labelCol='winner', seed=42)
    gbt_model = gbt.fit(train_data)

    models = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
        "Gradient-Boosted Trees": gbt_model
    }

    # --- 6. Evaluating Model ---
    print("--- Model Evaluation ---")

    # Use BinaryClassificationEvaluator for AUC
    evaluator_auc = BinaryClassificationEvaluator(labelCol='winner', rawPredictionCol='rawPrediction',
                                                  metricName='areaUnderROC')

    # Use MulticlassClassificationEvaluator for other metrics
    evaluator_multi = MulticlassClassificationEvaluator(labelCol="winner", predictionCol="prediction")

    for name, model in models.items():
        print(f"--- Evaluating {name} ---")
        predictions = model.transform(test_data)

        # Calculate metrics
        auc = evaluator_auc.evaluate(predictions)
        accuracy = evaluator_multi.setMetricName("accuracy").evaluate(predictions)
        precision = evaluator_multi.setMetricName("weightedPrecision").evaluate(predictions)
        recall = evaluator_multi.setMetricName("weightedRecall").evaluate(predictions)
        f1 = evaluator_multi.setMetricName("f1").evaluate(predictions)

        print(f"Area Under ROC (AUC): {auc:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("-" * 30)

    # --- Hyperparameter Tuning (Example with Random Forest) ---
    print("--- Hyperparameter Tuning for Random Forest ---")
    paramGrid = (ParamGridBuilder()
                 .addGrid(rf.numTrees, [10, 20, 30])
                 .addGrid(rf.maxDepth, [5, 10, 15])
                 .build())

    cv = CrossValidator(estimator=rf,
                        estimatorParamMaps=paramGrid,
                        evaluator=evaluator_auc,
                        numFolds=3)

    cv_model = cv.fit(train_data)
    best_rf_model = cv_model.bestModel

    print("--- Evaluating Best Random Forest Model (after tuning) ---")
    predictions = best_rf_model.transform(test_data)
    auc = evaluator_auc.evaluate(predictions)
    accuracy = evaluator_multi.setMetricName("accuracy").evaluate(predictions)
    f1 = evaluator_multi.setMetricName("f1").evaluate(predictions)

    print(f"Best Model - Num Trees: {best_rf_model.getNumTrees}")
    print(f"Best Model - Max Depth: {best_rf_model.getOrDefault('maxDepth')}")
    print(f"Area Under ROC (AUC): {auc:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Stop the Spark session
    spark.stop()


if __name__ == '__main__':
    main()