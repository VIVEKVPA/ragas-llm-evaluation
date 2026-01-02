

import os
import pytest
from ragas import SingleTurnSample
from ragas.metrics import FactualCorrectness
from utils import get_llm_response, load_test_data


@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
@pytest.mark.parametrize("get_data", load_test_data("testdata_factResRele.json"), indirect=True)
async def test_factual_correctness(llm_wrapper, get_data):

    factual_correctness = FactualCorrectness(llm=llm_wrapper)
    score = await factual_correctness.single_turn_ascore(get_data)
    print(score)
    assert score > 0.8



@pytest.fixture
def get_data(request):
    test_data = request.param
    response_dict = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response=response_dict["answer"],
        reference=test_data["reference"]
    )

    return sample