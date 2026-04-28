from airflow import DAG
from airflow.decorators import task
from datetime import datetime
import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from airflow.models import Variable


@task
def load_data():
    df = pd.read_csv("/opt/airflow/data/medium_data.csv")
    print(f"Loaded {len(df)} rows")
    return df.to_dict()


@task
def preprocess(data):
    df = pd.DataFrame(data)

    # Combine title + subtitle
    df['text'] = df['title'].fillna('') + " " + df['subtitle'].fillna('')

    return df[['text']].to_dict()


@task
def generate_embeddings(data):
    df = pd.DataFrame(data)

    model = SentenceTransformer('all-MiniLM-L6-v2')

    df['values'] = df['text'].apply(lambda x: model.encode(x).tolist())
    df['id'] = df.index.astype(str)

    return df[['id', 'values', 'text']].to_dict()


@task
def create_index():
    pc = Pinecone(api_key=Variable.get("PINECONE_API_KEY"))

    index_name = "medium-index"

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=384,
            metric='cosine',
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    print("Index ready")


@task
def upload_vectors(data):
    df = pd.DataFrame(data)

    pc = Pinecone(api_key=Variable.get("PINECONE_API_KEY"))
    index = pc.Index("medium-index")

    vectors = [
        (row['id'], row['values'], {"text": row['text']})
        for _, row in df.iterrows()
    ]

    batch_size = 100

    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(batch)

    print(f"Uploaded {len(vectors)} vectors in batches")


@task
def search_query():
    pc = Pinecone(api_key=Variable.get("PINECONE_API_KEY"))
    index = pc.Index("medium-index")

    model = SentenceTransformer('all-MiniLM-L6-v2')

    query = "artificial intelligence ethics"
    vector = model.encode(query).tolist()

    results = index.query(
        vector=vector,
        top_k=5,
        include_metadata=True
    )

    print("Search Results:")
    print(results)


with DAG(
    dag_id="pinecone_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["hw10"]
) as dag:

    data = load_data()
    processed = preprocess(data)
    embeddings = generate_embeddings(processed)

    index_task = create_index()
    upload_task = upload_vectors(embeddings)
    search_task = search_query()

    data >> processed >> embeddings >> index_task >> upload_task >> search_task