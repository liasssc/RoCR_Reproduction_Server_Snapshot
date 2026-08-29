from datasets import load_dataset

dataset = load_dataset(
    "alireza7/LaMP-QA",
    "Art_and_Entertainment",
    split="train[:5]"
)

print(dataset[0])