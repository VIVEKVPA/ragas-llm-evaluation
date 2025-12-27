# ragas-llm-evaluation ✅

A small test project to evaluate LLM context precision using `ragas` and `langchain-openai`.

---

## Table of Contents
- **Project Overview** 🔍
- **Features** ✨
- **Requirements** ⚙️
- **Quick Start** 🚀
- **Configuration & Security** 🔐
- **Running Tests** 🔧
- **Project Structure** 📁
- **Troubleshooting** 💡
- **Contributing** 🤝
- **License & Contact** 📬

---

## Project Overview 🔍
This repository contains a minimal example that demonstrates how to evaluate the *context precision* of an LLM response using `ragas`'s `LLMContextPrecisionWithoutReference` metric together with a LangChain OpenAI wrapper (`langchain-openai`). The main test (`ContextPrecision_Test.py`) queries a RAG endpoint, gathers retrieved documents, and computes a precision score for the returned answer.

## Features ✨
- Async pytest-based test that exercises an end-to-end RAG + LLM flow
- Uses `ragas` metrics to compute context precision without a reference
- Demonstrates wrapping LangChain's OpenAI chat model with `LangchainLLMWrapper`

## Requirements ⚙️
- Python 3.8+
- Pip

Key dependencies (see `requirements.txt`):
- `pytest`
- `pytest-asyncio`
- `langchain-openai`
- `requests`
- `ragas==0.2.13`
- `python-dotenv`

Install with:

```bash
pip install -r requirements.txt
```

## Quick Start 🚀
1. Clone the repo:

```bash
git clone <repo-url>
cd ragas-llm-evaluation
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Set your OpenAI API key (see below) and run the tests.

## Configuration & Security 🔐
The test consumes an OpenAI API key via the `OPENAI_API_KEY` environment variable.

- Recommended: Create a `.env` file in the project root with:

```env
OPENAI_API_KEY=sk-...
```

- The repository currently contains a hard-coded API key inside `ContextPrecision_Test.py` for demonstration purposes. **Do not commit real API keys**—replace the hard-coded key with environment-based loading (for example, using `python-dotenv`):

```python
from dotenv import load_dotenv
load_dotenv()
# rely on os.environ['OPENAI_API_KEY']
```

## Running Tests 🔧
Run all tests:

```bash
pytest -q
```

Run a single test by keyword:

```bash
pytest -q -k ContextPrecision_Test
```

Notes:
- `ContextPrecision_Test.py` is async and uses `pytest-asyncio`.
- The test calls an external RAG endpoint (`https://rahulshettyacademy.com/rag-llm/ask`) and an OpenAI model, so network access and a valid API key are required.
- Consider skipping the test in CI or when the API key is not present:

```python
import os
import pytest

@pytest.mark.skipif(not os.getenv('OPENAI_API_KEY'), reason='OPENAI_API_KEY not set')
@pytest.mark.asyncio
async def test_context_precision():
    ...
```

## Project Structure 📁
```
.
├─ ContextPrecision_Test.py        # Async pytest test using ragas and langchain
├─ requirements.txt                # Python dependencies
├─ pytest.ini                      # pytest configuration
├─ README.md                       # This file
└─ __pycache__/                    # Python bytecode (ignored in VCS)
```

## Troubleshooting & Tips 💡
- If tests fail due to network or API issues:
  - Confirm `OPENAI_API_KEY` is set and valid.
  - Ensure `https://rahulshettyacademy.com/rag-llm/ask` is reachable.
- If you hit rate limits or model errors, retry with backoff or use a different API key/model.
- Low context precision results may indicate missing or irrelevant retrieved documents; verify the retrieval step and use `temperature=0` for deterministic LLM outputs.

## Contributing 🤝
- Open issues or PRs for fixes or improvements.
- Keep secrets out of the repo; add checks to CI to detect accidental secrets.
- If you'd like, I can add a small change to the test to load the API key from environment and add a GitHub Actions workflow to run tests in CI.

## License & Contact 📬
- Suggested license: **MIT** (add a `LICENSE` file if desired).
- For questions or changes, open an issue or create a pull request.

---

If you'd like, I can also:
- Add an example GitHub Actions workflow to run tests in CI ✅
- Update `ContextPrecision_Test.py` to load the API key from `.env` and add a skip-if-no-key guard ✅

