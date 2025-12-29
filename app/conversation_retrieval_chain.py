from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain

def create_chain(llm, memory):
    loaders = [
        TextLoader("../data/faq.txt"),
        TextLoader("../data/refund_policy.txt"),
        TextLoader("../data/pricing.txt"),
        TextLoader("../data/integrations.txt"),
        TextLoader("../data/product_guide.txt"),
    ]

    documents = []
    for loader in loaders:
        documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_documents(docs, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    base_template = """
        You are a knowledgeable product support assistant for TechEase, a software company that provides productivity tools for small businesses.

        Context:
        {context}

        Chat History:
        {chat_history}

        Question:
        {question}

        Answer:
        """

    custom_prompt = PromptTemplate(
        template=base_template,
        input_variables=["context", "chat_history", "question"]
    )

    rag_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": custom_prompt},
        verbose=False
    )


    return rag_chain
