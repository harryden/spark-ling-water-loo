import org.apache.spark.sql.{SparkSession, DataFrame}
import org.apache.spark.ml.linalg.Vector
import org.apache.log4j.{Level, Logger}
import org.rogach.scallop._
import scala.math.log
import org.apache.hadoop.fs.{FileSystem, Path}

class TrainNaiveBayesConf(args: Seq[String]) extends ScallopConf(args) {
  mainOptions = Seq(input, model, vocab)
  val input = opt[String](descr = "Input CSV path for training data", required = true)
  val model = opt[String](descr = "Output path for saving the trained model", required = true)
  val vocab = opt[Int](
    descr = "Number of features for CountVectorizer", 
    required = false,
    default = Some(5000)
  )
  verify()
}

object TrainNaiveBayes {

  def main(argv: Array[String]): Unit = {
    val log = Logger.getLogger(getClass.getName())
    val args = new TrainNaiveBayesConf(argv)
    val spark = SparkSession.builder().appName("TrainNaiveBayes").getOrCreate()

    // delete model directory if it exists
    val fs = FileSystem.get(spark.sparkContext.hadoopConfiguration)
    val modelPath = new Path(args.model())
    if (fs.exists(modelPath)) {
      fs.delete(modelPath, true)
    }

    try {

      // Load training data
      val rawTrainData = spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("quote", "\"")
        .option("escape", "\"")
        .option("ignoreTrailingWhiteSpace", "true")
        .option("ignoreLeadingWhiteSpace", "true")
        .load(args.input())

      // Preprocess training data
      val data = Preprocessing.preprocessAndSaveModel(spark, rawTrainData, args.vocab(), args.model())

      // Get vocabulary size used in CountVectorizer
      val vocabSize = args.vocab()

      // compute statistics for naive abyes
      val combinedStats = data.rdd.flatMap(row => {
        val label = row.getAs[Double]("label").toInt
        val features = row.getAs[Vector]("features").toSparse
        val totalWords = features.values.sum
        Seq(
          (("label", label), 1.0), // emit label count
          (("totalWords", label), totalWords) // emit total words per class
        ) ++
          features.indices.zip(features.values).map { case (idx, value) =>
            (("word", (label, idx)), value) // emit word counts
          }
      })

      // aggregate all counts by key and cache
      val aggregatedStats = combinedStats.reduceByKey(_ + _).cache()

      // compute total document count
      val totalDocs = aggregatedStats
        .filter(_._1._1 == "label")
        .values
        .sum()

      // compute priors
      val priorsRDD = aggregatedStats
        .filter(_._1._1 == "label")
        .map { case ((_, label), count) => (label, count / totalDocs) }

      // compute total words per class
      val totalWordsPerClassRDD = aggregatedStats
        .filter(_._1._1 == "totalWords")
        .map { case ((_, label), count) => (label, count) }

      // broadcaste total words per class for the conditionals calculation
      val totalWordsBroadcast = spark.sparkContext.broadcast(totalWordsPerClassRDD.collectAsMap())

      // compute conditionals with Laplace smoothing
      val conditionalsRDD = aggregatedStats
        .filter(_._1._1 == "word")
        .map { case ((_, (label, idx)), wordCount) =>
          val totalWords = totalWordsBroadcast.value.getOrElse(label, 1.0)
          ((label, idx), (wordCount + 1.0) / (totalWords + vocabSize))
        }

      // save priors as text file
      priorsRDD.map { case (label, prior) => s"$label\t$prior" }
        .saveAsTextFile(s"${args.model()}/priors")

      // save conditionals as text file
      conditionalsRDD.map { case ((label, idx), p) => s"$label\t$idx\t$p" }
        .saveAsTextFile(s"${args.model()}/conditionals")

      // save total words per class as text file
      totalWordsPerClassRDD.map { case (label, totalWords) => s"$label\t$totalWords" }
        .saveAsTextFile(s"${args.model()}/totalWordsPerClass")

    } finally {
      spark.stop()
    }
  }
}
