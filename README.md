# WhatsApp AI Coding Agent 🤖

An intelligent coding assistant that lives inside WhatsApp. Send a natural-language coding task (optionally attach a PDF), and the agent autonomously plans, codes, tests, debugs, and commits the solution — all over chat.

---

## ✨ Features

- **End-to-end code generation** — from task description to working, committed code without leaving WhatsApp
- **Multi-step agentic workflow** — LangGraph orchestrates 11 nodes: analysis → algorithm → code → match → test → debug → commit
- **Human-in-the-loop approvals** — the agent pauses and asks you to approve the algorithm before writing code, and again before running tests
- **Autonomous debugging** — if tests fail, the agent classifies the error, installs missing packages, and rewrites the code (up to 10 iterations)
- **PDF context** — attach a PDF (invoice, spec sheet, problem statement) and the agent reads it with `pypdf` as extra context
- **Multi-language support** — Python, JavaScript, and Java
- **RAG layer** — ChromaDB vector store for retrieving relevant context via semantic search
- **Auto GitHub commit** — final code and tests are committed to a private `AI-Agent-Results` repo automatically

---

## 🏗️ Architecture

```
WhatsApp User
      │
      ▼
┌─────────────────────────────────────────┐
│          FastAPI Webhook (app/)          │
│  GET /webhook  — Meta verification       │
│  POST /webhook — receive messages        │
│    ├─ Text → worker queue               │
│    └─ PDF  → download & store           │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│       LangGraph Orchestrator            │
│          (orchestrator/controller.py)   │
│                                         │
│  user_analysis ──► algorithm ──► [PAUSE]│
│       │                                 │
│  (approval) ──► code ──► match          │
│                  ▲         │            │
│                  │       tests ──[PAUSE]│
│                  │         │            │
│              debug ◄── testing          │
│                  │         │            │
│               commit ◄─────┘            │
│                  │                      │
│              cleanup                    │
└─────────────────────────────────────────┘
                  │
                  ▼
        Azure OpenAI (gpt-4o-mini)
        ChromaDB  (RAG / vectordb)
        GitHub    (auto-commit)
        WhatsApp Cloud API (replies)
```

---

## 📁 Project Structure

```
whatsapp_agent/
├── app/
│   ├── main.py              # FastAPI app — webhook handler, background worker
│   └── whatsapp_send.py     # WhatsApp Cloud API helpers (send text, file, doc)
│
├── orchestrator/
│   ├── controller.py        # LangGraph StateGraph — all 11 workflow nodes
│   └── vectordb.py          # ChromaDB client used by the orchestrator
│
├── rag/
│   └── vectordb.py          # RAG ingest / retrieval helpers
│
├── agents/
│   ├── check_agent.py       # Standalone: algorithm ↔ code match checker
│   ├── code_agent.py        # Standalone: code generator
│   ├── diff_agent.py        # Standalone: diff analysis
│   └── fix_agent.py         # Standalone: bug fix agent
│
├── data/
│   ├── invoice_sample.pdf   # Sample PDF for testing
│   └── generated_test_pdf.pdf
│
├── db/
│   ├── chroma/              # ChromaDB persistent store
│   └── chroma_persistence/
│
├── chroma_db/               # Additional ChromaDB collection
│
└── tests/
    ├── test_agent.py
    ├── test_coding.py
    ├── test_judge.py
    ├── test_orchestrator.py
    ├── test_rag_ingest_retrieval.py
    ├── test_rag_integration.py
    ├── test_retrieval.py
    ├── test_azure_openai_connection.py
    ├── test_openai_connection.py
    ├── verify_model_config.py
    ├── demo_rag_workflow.py
    ├── RAG_QUICK_START.py
    ├── RAG_TEST_SUITE_README.py
    └── run_all_tests.py
```

---

## 🔄 Workflow Step-by-Step

| Step | Node | What happens |
|------|------|-------------|
| 1 | `user_analysis_node` | Parses intent (GREETING / TASK / CODE_FIX / RESET), reads PDF if attached, produces task summary |
| 2 | `algorithm_node` | LLM writes a step-by-step algorithm and **sends it to you for approval** |
| 3 | *(pause)* | Workflow waits for your WhatsApp reply ("yes" / "no, change X") |
| 4 | `code_node` | LLM writes the code and sends it over WhatsApp |
| 5 | `match_node` | LLM checks code matches the approved algorithm — loops back if not |
| 6 | `ask_for_tests_node` | Agent asks you to supply test cases, then **pauses again** |
| 7 | `test_gen_node` | LLM generates unit tests |
| 8 | `dependency_node` | LLM lists required packages |
| 9 | `testing_node` | Runs tests in a sandbox — on failure classifies as TERMINAL or CODE error; installs deps or rewrites code (up to 10 retries) |
| 10 | `commit_node` | Commits code + tests to GitHub (`AI-Agent-Results` repo) |
| 11 | `cleanup_node` | Sends final summary, deletes temp files, clears session |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **API / Webhook** | Python · FastAPI · Uvicorn |
| **Workflow orchestration** | LangGraph (StateGraph) |
| **LLM** | Azure OpenAI — `gpt-4o-mini` (api-version `2024-02-15-preview`) |
| **Vector DB / RAG** | ChromaDB |
| **Messaging** | WhatsApp Cloud API (Meta Graph API v19.0) |
| **PDF parsing** | pypdf |
| **Version control** | GitPython — auto-commits to GitHub |
| **Code execution** | Sandboxed executor (`sandbox.executor`) |

---

## ⚙️ Environment Variables

Create a `.env` file at the project root:

```env
# WhatsApp Cloud API
WHATSAPP_ACCESS_TOKEN=your_whatsapp_access_token
WHATSAPP_PHONE_ID=your_phone_number_id
WHATSAPP_PHONE_NUMBER=your_full_phone_number   # used to skip self-messages
WHATSAPP_API_VERSION=v19.0                     # optional, defaults to v19.0
WEBHOOK_VERIFY_TOKEN=your_custom_verify_token

# Azure OpenAI
AZURE_OPENAI_KEY=your_azure_openai_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/

# GitHub (for auto-commit)
GITHUB_TOKEN=your_github_personal_access_token
GITHUB_USERNAME=your_github_username
```

---

## 🚀 Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/srushti181203/whatsapp_agent.git
cd whatsapp_agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# edit .env with your credentials

# 4. Start the server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# 5. Expose via ngrok (for local dev)
ngrok http 8000
# Set the HTTPS URL as your Meta App webhook URL
```

---

## 🧪 Running Tests

```bash
# Run all tests
python tests/run_all_tests.py

# Individual suites
python -m pytest tests/test_orchestrator.py -v
python -m pytest tests/test_rag_ingest_retrieval.py -v

# Verify Azure OpenAI connection
python tests/test_azure_openai_connection.py

# RAG quick-start demo
python tests/demo_rag_workflow.py
```

---

## 📋 Usage Examples

**Send a coding task:**
> "Write a Python function that parses a CSV file and returns the top 5 rows sorted by the second column"

**Attach a PDF:**
> Upload an invoice PDF + caption: "Extract all line items and total amount from this invoice"

**Reset the session:**
> "reset" or "restart"

---

## 🔒 Notes

- Session state is **in-memory** — a server restart clears all active sessions
- Code execution runs in a **sandbox** (`sandbox.executor`) — review its isolation guarantees before production use
- The GitHub auto-commit uses `force=True` on push to the `AI-Agent-Results` repo
- Messages longer than 4,000 characters are automatically chunked before sending

---

## 📄 License

MIT
