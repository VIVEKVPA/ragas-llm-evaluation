from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredWordDocumentLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
import nltk
load_dotenv()

nltk.data.path.append("/Users/SANexGenUser/PycharmProjects/ragas-llm-evaluation/nltk_data/")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
ragas_llm = LangchainLLMWrapper(llm)
embed = OpenAIEmbeddings()
loader = DirectoryLoader(
    path="/Users/SANexGenUser/Downloads/Test_Docs/",
    glob="**/*.docx",
    loader_cls=UnstructuredWordDocumentLoader
)
docs = loader.load()
generate_embeddings = LangchainEmbeddingsWrapper(embed)
generator = TestsetGenerator(llm=ragas_llm, embedding_model=generate_embeddings)
dataset = generator.generate_with_langchain_docs(documents=docs, testset_size=20)
print(dataset.to_list())
