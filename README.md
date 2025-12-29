# TechEase Product Support Assistant

## Overview
This project implements a mini product-support assistant using LangChain.
It supports conversational memory and retrieval-based answering over internal documents.

## Architecture
- LLM: OpenAI ChatGPT
- Memory: ConversationBufferMemory
- RAG: FAISS + OpenAI Embeddings
- Chains:
  - LLMChain for conversational FAQ
  - RetrievalQA for document-based answers

## Features
- Remembers user context (name, previous questions)
- Retrieves grounded answers from documents
- Avoids hallucinations when data is missing

## How to Run
1. Install dependencies:\
`pip install -r requirements.txt`
2. Set environment variable:\
`OPENAI_API_KEY=your_key`
3. Run notebook:\
notebooks/demo.ipynb

## Sample Conversations
See notebook outputs demonstrating memory and retrieval.