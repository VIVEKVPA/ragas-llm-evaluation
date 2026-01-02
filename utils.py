import json
from pathlib import Path
import requests


def get_llm_response(test_data):
    url = "https://rahulshettyacademy.com/rag-llm/ask"
    response_dict = requests.post(url,
                                  json={
                                      "question": test_data["question"],
                                      "chat_history": [
                                      ]
                                  }).json()
    
    return response_dict


def load_test_data(filename):
    project_directory = Path(__file__).parent.absolute()
    test_data_path = project_directory/"testdata"/filename
    with open(test_data_path) as f:
       return json.load(f)