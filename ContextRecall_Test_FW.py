import os

import requests
from dotenv import load_dotenv
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextRecall

from utils import get_llm_response, load_test_data

load_dotenv()
from langchain_openai import ChatOpenAI
import pytest


@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
@pytest.mark.parametrize("get_data",
                          load_test_data("testdata_fw.json"), indirect=True
                        )
async def test_context_recall(llm_wrapper, get_data):

    context_recall = LLMContextRecall(llm=llm_wrapper)
    score = await context_recall.single_turn_ascore(get_data)
    print(score)
    assert score > 0.9
    





@pytest.fixture
def get_data(request):
    test_data = request.param
    response_dict = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        retrieved_contexts=[response_dict["retrieved_docs"][0]["page_content"],
                            response_dict["retrieved_docs"][1]["page_content"],
                            response_dict["retrieved_docs"][2]["page_content"],
                            response_dict["retrieved_docs"][3]["page_content"]],
        reference=test_data["reference"]
    )

    return sample