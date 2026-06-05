from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

comments = [
    "I love this project",
    "This is terrible",
    "Amazing work",
    "Worst thing ever"
]

for comment in comments:
    result = classifier(comment)[0]
    print(comment)
    print(result)
    print("-" * 30)