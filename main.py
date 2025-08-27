from unstructured.partition.html import partition_html
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import ollama


urls=[
    "https://www.moneycontrol.com/news/business/tata-motors-mahindra-gain-certificates-for-production-linked-payouts-11281691.html",
    "https://www.moneycontrol.com/news/business/tata-motors-launches-punch-icng-price-starts-at-rs-7-1-lakh-11098751.html",
    "https://www.moneycontrol.com/news/business/stocks/buy-tata-motors-target-of-rs-743-kr-choksey-11080811.html"
]

def load_documents(urls):
    docs=[]
    for url in urls:
        elements= partition_html(url=url)
        chunks= chunk_by_title(elements)
        for chunk in chunks:
            docs.append(
                Document(
                    page_content=chunk.text,
                    metadata={"source": url}
                )
            )
    return docs


docs= load_documents(urls)
text_spiltter= RecursiveCharacterTextSplitter(
    chunk_size= 1000, chunk_overlap= 200, add_start_index= True
)
all_splits= text_spiltter.split_documents(docs)

embeddings= GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key="")

vector_store= Chroma(
    collection_name="Stock_project_collection",
    embedding_function= embeddings,
    persist_directory="./chroma_langchain_db1"
)

vector_store.add_documents(documents=all_splits)

query= input("Enter query here - ")

result= vector_store.similarity_search(query)

context = "\n\n".join([doc.page_content for doc in result])

prompt= f""" 

Use the following context to answer the question at the end.
If you don't know the answer, just say you don't know, don't try to make up an answer.

context= {context}

question= {query}

Answer:

"""

import ollama

response = ollama.chat(
    model='deepseek-r1:1.5b',
    messages=[{'role': 'user', 'content': prompt}]
)
print(response['message']['content'])

