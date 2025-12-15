import os
from dotenv import load_dotenv
import wget

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
# from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


# 1. Load env + init LLM
load_dotenv()
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

# 2. Download & load document
FILENAME = "companyPolicies.txt"
URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"

# if not os.path.exists(FILENAME):
#     wget.download(URL, out=FILENAME)
#     # print("\n✅ File downloaded")

loader = TextLoader(FILENAME)
documents = loader.load()

# 3. Split & create vector store
#tại sao lại chia 1000 và tại sao dùng huggingfaceEmbeding???
#test câu trả lời đúng 
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings()
docsearch = Chroma.from_documents(texts, embeddings)
# print("✅ Document ingested into ChromaDB")

# 4. Custom prompt
prompt_template = """Use the information from the document to answer the question at the end. 
If you don't know the answer, just say that you don't know, do not make up an answer.

{context}

Question: {question}
"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

def run_chat():
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    chat_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=docsearch.as_retriever(),
        memory=memory,
        chain_type="stuff",
         return_source_documents=False
    )

    print("\n Start chatting (type 'quit' to exit)")
    while True:
        query = input("You: ")
        if query.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye!")
            break

        result = chat_chain.invoke({"question": query})
        print("Bot:", result["answer"])
# What is the primary purpose of the Mobile Phone Policy?

# Are employees allowed to use company-issued mobile devices for personal purposes?

# What security precautions should employees take when using mobile phones?

# How should employees handle sensitive company information when using mobile devices?
# 7. Run chatbot
if __name__ == "__main__":
    run_chat()
