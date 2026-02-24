import pandas as pd
from sklearn.model_selection import train_test_split
import argparse

def split_dataset(input_file, train_file, test_file, train_size=0.8):
    
    df = pd.read_csv(input_file)
    
    df['id'] = range(1, len(df) + 1)
    df = df[['id'] + [col for col in df.columns if col != 'id']]
    
    train_df, test_df = train_test_split(
        df, 
        train_size=train_size, 
        stratify=df['sentiment'], 
        random_state=42
    )
    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split IMDb dataset into training and testing sets.")
    parser.add_argument("--input", type=str, required=True, help="Path to the input CSV file.")
    parser.add_argument("--train_output", type=str, required=True, help="Path to save the training CSV file.")
    parser.add_argument("--test_output", type=str, required=True, help="Path to save the testing CSV file.")
    parser.add_argument("--train_size", type=float, default=0.8, help="Proportion of data to use for training.")
    
    args = parser.parse_args()
    
    split_dataset(args.input, args.train_output, args.test_output, args.train_size)
