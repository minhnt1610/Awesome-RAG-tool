import numpy as np
from embed import Embedder

embedder = Embedder()

sample_doc_vector = embed("Hello, I am a computer")
sample_query_vector = embed("Who are you?")

print(sample_doc_vector)
print("---")
print(sample_query_vector)