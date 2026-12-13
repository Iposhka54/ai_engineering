import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_embeddings(sentences):

    embeddings = model.encode(sentences)
    print(embeddings.shape)

def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    return util.semantic_search(query_embedding, embeddings, top_k=2)

def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = "I am feeling good today"
    result = find_closest(query, sentences)
    print(result)

if __name__ == "__main__":
    main()