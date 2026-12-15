from openai import OpenAI
from pypdf import PdfReader
import dotenv
import hashlib
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from constants import TERMINATE_COMMAND

dotenv.load_dotenv()

model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True},
)

llm = OpenAI(
            api_key=os.getenv('LLM_API_KEY'),
            base_url=os.getenv('BASE_URL')
        )

vectorstore = Chroma(
    collection_name='medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)

def llm_call(query, context):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY
        the provided source documents below.

          Rules you must follow:
          1. Base your answer ONLY on the provided sources — do not use outside knowledge
          2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
          this question."
          3. Cite sources using [Source N] notation whenever you use information from them
          4. If sources contradict each other, mention the contradiction
          5. Be concise — answer in 3-5 sentences unless the question requires more detail
          6. Never speculate or make assumptions beyond what the sources say

          Sources:
          {context}'''

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': query},
    ]

    response = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0.7,
        messages=messages
    )

    return response.choices[0].message.content

def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]

def read_pdf_file(file_name):
    docs = []

    reader = PdfReader(file_name)
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '',
                         metadata={'source': file_name, 'page': i + 1})
        docs.append(doc)
    return docs

def update_database_from_pdf_file(file_name):
    docs = read_pdf_file('symptoms.pdf')

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )

    chunks = splitter.split_documents(docs)
    ids = generate_id(chunks)

    vectorstore.add_documents(chunks, ids=ids)

def main():
    while True:
        user_input = input(f'Ask something: (type "{TERMINATE_COMMAND}" for terminate): ').strip()
        if user_input == TERMINATE_COMMAND:
            print('Good luck')
            break
        retrieved_chunks = vectorstore.similarity_search_with_score(user_input, k=3)

        parts = []

        for i, (doc, score) in enumerate(retrieved_chunks):
            parts.append(
                f'Source {i + 1} | page {doc.metadata.get('page', '?')} | cosine similarity {score: .3f} \n {doc.page_content}'
            )

        context = '\n\n_____\n\n'.join(parts)

        print(llm_call(user_input, context))

if __name__ == "__main__":
    main()