# Mini Agentic Pipeline

A lightweight, scalable framework for building and evaluating AI agents that can answer questions by retrieving from a knowledge base or calling external APIs.

## System Architecture

```mermaid
graph TD
    A[User Query] --> B[Orchestrator]
    B --> C{Query Type?}
    C -->|KB Query| D[Retrieve from Vector DB]
    C -->|API Query| E[Call Actor Service]
    D --> F[Generate Answer from KB]
    E --> G[Format API Response]
    F --> H[Final Answer]
    G --> H
    H --> I[Logs & Metrics]
```

## Features

- Semantic search over knowledge base documents
- Dynamic API calls to external services
- Extensible actor framework for custom integrations
- Comprehensive logging and evaluation

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Rahul-s27/mini-agentic-pipeline
   cd mini-agentic-pipeline
   ```

2. **Install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Copy `.env.example` to `.env` and fill in your API keys:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

4. **Prepare data**
   - Place knowledge base documents in `data/kb_docs/`
   - Add product data to `data/products.csv`

## Running the System

### 1. Start the Actor Service
```bash
uvicorn actor.app:app --reload --port 8000
```

### 2. Index Knowledge Base
```bash
python src/scripts/index_kb.py
```

### 3. Run the Orchestrator
```bash
# Single query
python src/controller/orchestrator.py --query "What is your return policy?"

# Or use the CLI
python src/agent/agent.py --query "Price of EchoPhone X?"
```

### 4. Run Tests
```bash
python src/tests/run_tests.py
```

## Configuration

### Environment Variables
Create a `.env` file with:
```
GROQ_API_KEY=your_groq_api_key
EMBEDDING_MODEL=all-MiniLM-L6-v2
ACTOR_URL=http://localhost:8000
```

### Prompt Versions
Prompts are versioned in `prompts/`:
- `system_v1.txt`: Main system prompt
- `finalize_v1.txt`: Response formatting prompt

To update a prompt:
1. Create a new version (e.g., `system_v2.txt`)
2. Update the reference in the relevant component

## Logging and Evaluation

- **Trace Logs**: `logs/orchestrator/query_<uuid>.json`
  - Contains detailed execution trace for each query
  - Includes timing, decisions, and responses

- **Evaluation Metrics**: `reports/evaluation.csv`
  - Query performance metrics
  - Action distribution
  - Quality scores (manually added)

## Demo Video
https://drive.google.com/file/d/1jsroTaUxjSMW7ZOw4w_ls3QFetPtSAV8/view?usp=sharing - 5-8 minute walkthrough covering:
- System architecture
- Data setup
- Live queries (KB, API, mixed)
- Log analysis
- Performance metrics

## Known Limitations

1. **Current Limitations**
   - Single embedding model supported
   - Basic retry logic
   - Limited error handling for malformed API responses
   - No authentication on actor endpoints

2. **Potential Improvements**
   - Add more sophisticated query routing
   - Support multiple embedding models
   - Implement API key rotation
   - Add authentication middleware
   - Containerize with Docker

## License
[MIT](LICENSE)
