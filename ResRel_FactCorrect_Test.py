

import os
import pytest
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import ResponseRelevancy, FactualCorrectness

from utils import get_llm_response, load_test_data


@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
@pytest.mark.parametrize("get_data", load_test_data("testdata_factResRele.json"), indirect=True)
async def test_multiple_metrics(llm_wrapper, get_data):
    
    metrics = [ResponseRelevancy(llm=llm_wrapper),
               FactualCorrectness(llm=llm_wrapper)]

    eval_dataset = EvaluationDataset([get_data])
    results = evaluate(dataset=eval_dataset, metrics=metrics)
    print(results)



@pytest.fixture
def get_data(request):
    test_data = request.param
    response_dict = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response=response_dict["answer"],
        retrieved_contexts=[doc["page_content"] for doc in response_dict.get("retrieved_docs")],
        reference=test_data["reference"]
    )

    return sample