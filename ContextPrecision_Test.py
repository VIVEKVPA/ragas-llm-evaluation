import os
import pytest
import requests
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference

@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
async def test_context_precision():


    # os.environ["OPENAI_API_KEY"] = "add_your_openai_api_key"

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    ragas_llm = LangchainLLMWrapper(llm)
    context_precision = LLMContextPrecisionWithoutReference(llm=ragas_llm)
    question = "How many articles are there in the Selenium webdriver python course?"
    url = "https://rahulshettyacademy.com/rag-llm/ask"
    response_dict = requests.post(url,
                  json={
                      "question": question,
                      "chat_history": [
                      ]
                  }).json()

    sample = SingleTurnSample(
        user_input=question,
        response=response_dict["answer"],
        retrieved_contexts=[response_dict["retrieved_docs"][0]["page_content"], response_dict["retrieved_docs"][1]["page_content"],
                            response_dict["retrieved_docs"][2]["page_content"], response_dict["retrieved_docs"][3]["page_content"]]
    )

    score = await context_precision.single_turn_ascore(sample)
    print(score)
    assert score > 0.8