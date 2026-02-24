import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.ml.{Pipeline}
import org.apache.spark.ml.feature.{RegexTokenizer, StopWordsRemover, CountVectorizer}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.PipelineModel

object Preprocessing {
  
  def preprocessAndSaveModel(spark: SparkSession, data: DataFrame, numFeatures: Int, modelPath: String): DataFrame = {
    
    // map sentiment to numeric value. 0 for negative and 1 for positive
    val labeledData = data.withColumn("label", when(col("sentiment") === "positive", 1.0).otherwise(0.0))

    // remove HTML tags
    val removeHtmlTags = udf((text: String) => text.replaceAll("<[^>]*>", " "))

    // convert to lowercase
    val cleanedData = labeledData.withColumn("clean_review", lower(removeHtmlTags(col("review"))))

    // tokenize
    val tokenizer = new RegexTokenizer()
      .setInputCol("clean_review")
      .setOutputCol("tokens")
      // split on non-word characters
      .setPattern("\\W+") 

    // remove stopwords
    val remover = new StopWordsRemover()
      .setInputCol("tokens")
      .setOutputCol("filtered_tokens")

    // use CountVectorizer to convert tokens to features
    val cv = new CountVectorizer()
      .setInputCol("filtered_tokens")
      .setOutputCol("features")
      .setVocabSize(numFeatures)

    // build the pipeline
    val pipeline = new Pipeline().setStages(Array(tokenizer, remover, cv))

    // fit pipeline to the data
    val model: PipelineModel = pipeline.fit(cleanedData)
    
    // save fitted pipeline model
    model.write.overwrite().save(modelPath)
    
    // transofrm data using the fitted pipeline
    val processedData = model.transform(cleanedData)

    // select only id, features and label
    processedData.select("id", "features", "label")
  }

  def preprocessWithSavedModel(spark: SparkSession, data: DataFrame, modelPath: String): DataFrame = {
    
    // remove HTML tags
    val removeHtmlTags = udf((text: String) => text.replaceAll("<[^>]*>", " "))

    // convert to lowercase
    val cleanedData = data.withColumn("clean_review", lower(removeHtmlTags(col("review"))))

    // load saved pipeline model
    val loadedModel = PipelineModel.load(modelPath)
    
    // transofrm data using the fitted pipeline
    val processedData = loadedModel.transform(cleanedData)
    
    // map sentiment to numeric value. 0 for negative and 1 for positive
    val labeledData = processedData.withColumn("label", when(col("sentiment") === "positive", 1.0).otherwise(0.0))
    
    // select only id, features and label
    labeledData.select("id", "features", "label")
  }

}
