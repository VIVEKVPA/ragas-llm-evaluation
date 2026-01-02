from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import pytest
from ragas.llms import LangchainLLMWrapper
load_dotenv()

@pytest.fixture
def llm_wrapper():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    ragas_llm = LangchainLLMWrapper(llm)  # type: ignore
    return ragas_llm