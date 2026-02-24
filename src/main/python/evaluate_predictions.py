import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import argparse

# function to read and combine all prediction parts
def load_predictions(output_dir):
    all_predictions = []
    for file in os.listdir(output_dir):
        if file.startswith("part-") and not file.endswith(".crc"):
            with open(os.path.join(output_dir, file), "r") as f:
                for line in f:

                    parts = line.strip().split("\t")
                    
                    # extract id, actual, predicted, and probabilities
                    id, actual, predicted, *probabilities = parts
                    actual = int(float(actual))
                    predicted = int(float(predicted))
                    probabilities = [float(p) for p in probabilities]
                    
                    all_predictions.append(
                        {
                            "id": id,
                            "actual": actual,
                            "predicted": predicted,
                            "probabilities": probabilities,
                        }
                    )
                    
    return pd.DataFrame(all_predictions)

def main():
    
    parser = argparse.ArgumentParser(description="Evaluate Naive Bayes Classifier Predictions")
    parser.add_argument(
        "--dir", 
        type=str, 
        required=True, 
        help="Directory containing prediction files (e.g., cs651/predictions)"
    )
    args = parser.parse_args()
    
    # load predictions
    df = load_predictions(args.dir)

    # evaluate the model
    accuracy = accuracy_score(df['actual'], df['predicted'])
    precision = precision_score(df['actual'], df['predicted'])
    recall = recall_score(df['actual'], df['predicted'])
    f1 = f1_score(df['actual'], df['predicted'])
    conf_matrix = confusion_matrix(df['actual'], df['predicted'])

    # print metrics
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1)
    
    print("Confusion Matrix:\n", conf_matrix)
    
    # save output to csv. save to data/parsed_predictions.csv
    output_file = os.path.join("data", "parsed_predictions.csv")
    df.to_csv(output_file, index=False)

if __name__ == "__main__":
    main()
