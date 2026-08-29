from datasets import load_dataset

dataset = load_dataset(
    "Anthropic/hh-rlhf",
    split="train[:1000]"
)

print(dataset[0])