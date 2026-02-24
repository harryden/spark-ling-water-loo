import org.apache.spark.sql.{SparkSession, DataFrame}
import org.apache.spark.ml.linalg.Vector
import org.apache.log4j.{Level, Logger}
import org.rogach.scallop._
import scala.math.log
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.spark.sql.functions._

class ApplyNaiveBayesConf(args: Seq[String]) extends ScallopConf(args) {
  mainOptions = Seq(input, model, output, vocab)
  val input = opt[String](descr = "Input CSV path for test data", required = true)
  val model = opt[String](descr = "Path to the trained model", required = true)
  val output = opt[String](descr = "Output path for predictions", required = true)
  val vocab = opt[Int](
    descr = "Number of features for CountVectorizer", 
    required = false,
    default = Some(5000)
  )
  verify()
}

object ApplyNaiveBayes {

  def main(argv: Array[String]): Unit = {
    val log = Logger.getLogger(getClass.getName())
    val args = new ApplyNaiveBayesConf(argv)
    val spark = SparkSession.builder().appName("ApplyNaiveBayes").getOrCreate()

    // delete model directory if it exists
    val fs = FileSystem.get(spark.sparkContext.hadoopConfiguration)
    val outputPath = new Path(args.output())
    if (fs.exists(outputPath)) {
      fs.delete(outputPath, true)
    }

    try {

        // load test data
        val rawTestData = spark.read.format("csv")
            .option("header", "true")
            .option("inferSchema", "true")
            .option("multiLine", "true")
            .option("quote", "\"")
            .option("escape", "\"")
            .option("ignoreTrailingWhiteSpace", "true")
            .option("ignoreLeadingWhiteSpace", "true")
            .load(args.input())

        // preprocess test data with the saved pipeline model
        val data = Preprocessing.preprocessWithSavedModel(spark, rawTestData, args.model())

        // get vocabulary size
        val vocabSize = args.vocab()

        // get priors
        val priors = spark.sparkContext.textFile(s"${args.model()}/priors")
            .map(line => {
            val parts = line.split("\t")
            // (label, probability)
            (parts(0).toDouble, parts(1).toDouble)
            })
        .collectAsMap()

        // get conditionals
        val conditionals = spark.sparkContext.textFile(s"${args.model()}/conditionals")
            .map(line => {
            val parts = line.split("\t")
            // ((label, word), probability)
            ((parts(0).toInt, parts(1).toInt), parts(2).toDouble)
            })
        .collectAsMap()

        // get total words per class
        val totalWordsPerClass = spark.sparkContext.textFile(s"${args.model()}/totalWordsPerClass")
            .map(line => {
            val parts = line.split("\t")
            // (label, totalWords)
            (parts(0).toInt, parts(1).toDouble)
            })
        .collectAsMap()

        // broadcast maps 
        val bcPriors = spark.sparkContext.broadcast(priors)
        val bcConditionals = spark.sparkContext.broadcast(conditionals)
        val wordCounts = spark.sparkContext.broadcast(totalWordsPerClass)

        // compute predictions for each row
        val predictionsRDD = data.rdd.map(row => {

            // get id and features
            val id = row.getAs[Int]("id")
            val features = row.getAs[Vector]("features").toSparse

            // not used in prediction. only used in output
            val actualLabel = row.getAs[Double]("label").toInt

            // get broadcasted values
            val p = bcPriors.value
            val c = bcConditionals.value
            val totalWords = wordCounts.value

            // get feature indices
            val indices = features.indices

            // get feature values
            val values = features.values

            // compute log-scores for each label
            val labelScores = p.keys.map { label =>
            
                // create version of label as int. used later
                val intLabel = label.toInt

                // compute log of prior
                val logPrior = math.log(p(label))

                // compute log of likelihood

                // pair each index with its corresponding value
                val logLikelihood = indices.zip(values).map { case (idx, count) =>
                    // get conditional probability for word given label
                    val pWordGivenLabel = conditionals.getOrElse(
                        (intLabel, idx), // Check if (label, idx) exists in conditionals
                        1.0 / (totalWords(intLabel) + vocabSize) // apply Laplace smoothing for unseen word in class
                    )

                    // log of conditional probability
                    // multiply by count to account for multiple occurrences of the word
                    count * math.log(pWordGivenLabel)
                // sum all log conditional probabilities
                }.sum
                // total log score for label
                (label, logPrior + logLikelihood)

            }.toSeq

            // converting log-scores to probabilities. 
            // we do this to be able to output normalized probabilities for each label

            // maximum log-score across the labels
            val maxLogScore = labelScores.map { case (_, logScore) => logScore }.max

            // subtract the maximum log-score from each score and exponentiate
            // avoids underflow/overflow and preserves relative probabilities
            val expNormalizedScores = labelScores.map { 
                case (label, logScore) => 
                    val normalizedScore = math.exp(logScore - maxLogScore)
                    (label, normalizedScore)
            }

            // compute sum of the exponentiated scores for normalization
            val totalExpScores = expNormalizedScores.map { case (_, expScore) => expScore }.sum

            // normalize each exponentiated score to calculate probabilities
            // converts the unnormalized scores into valid probabilities
            val labelProbabilities = expNormalizedScores.map { 
                case (label, expScore) => 
                    val probability = expScore / totalExpScores
                    (label, probability)
            }.toMap

            // predict label with the highest probability
            val predictedLabel = labelProbabilities.maxBy { case (_, probability) => probability }._1

            // Arrange probabilities in a fixed order: negative (0.0) first, positive (1.0) second
            // defualt to 0.0 if a label is missing (should not happen)
            val orderedProbabilities = Seq(
                labelProbabilities.getOrElse(0.0, 0.0), 
                labelProbabilities.getOrElse(1.0, 0.0)
            )

            (id, actualLabel.toDouble, predictedLabel, orderedProbabilities)
        })

        // save predictions as tab separated text file
        predictionsRDD.map { case (id, actual, predicted, probs) =>
            s"$id\t$actual\t$predicted\t${probs.mkString("\t")}"
        }
        .saveAsTextFile(args.output())

    } finally {
        spark.stop()
    }
  }
}
