import os
import pytest
from ragas import MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics import TopicAdherenceScore

from utils import get_llm_response, load_test_data

@pytest.mark.parametrize("get_data", load_test_data("testdata_topicAdhere.json"), indirect=True)
@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
async def test_faithfulness(llm_wrapper, get_data):
    topic_adherence = TopicAdherenceScore(llm=llm_wrapper)
    score = await topic_adherence.multi_turn_ascore(get_data)
    print(score)
    assert score > 0.9



@pytest.fixture
def get_data(request):
    test_data = request.param
    response_dict = get_llm_response(test_data)
    conversation = [
        HumanMessage(content= "How many articles are there in the Selenium webdriver python course?"),
        AIMessage(content= "There are 23 articles in the course?"),
        HumanMessage(content= "How many downloadable resources are there in this course?"),
        AIMessage(content= response_dict["answer"])
    ]
    reference_value = ["""
    The AI should:
    1. Give results related to the Selenium webdriver python course
    2. There are 23 articles and 9 downloadable resources in the course
    """]

    sample = MultiTurnSample(
        user_input=conversation,
        reference_topics=reference_value
    )

    return sample
