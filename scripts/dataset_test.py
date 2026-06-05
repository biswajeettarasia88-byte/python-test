from datasets import Dataset

data = {
    "text": ["hello", "world"],
    "label": [0, 1]
}

dataset = Dataset.from_dict(data)

print(dataset)
