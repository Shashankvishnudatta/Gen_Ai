# Gen_Ai — LangChain & Generative AI Learning Repository

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-Learning%20Repository-green)
![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-Models-yellow)
![RAG](https://img.shields.io/badge/RAG-Learning-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-Upcoming-purple)

A hands-on learning repository documenting my complete journey through **LangChain, Retrieval-Augmented Generation (RAG), LangGraph, and Generative AI development**.

The repository currently demonstrates how to invoke hosted and local language models, build prompt templates, parse model outputs, create LangChain Expression Language (LCEL) chains, work with runnables, generate embeddings, compare document similarity, and load text or PDF documents.

My long-term goal is to use this repository to learn **LangChain from fundamentals to advanced concepts**, build complete **RAG pipelines**, and then learn **LangGraph** for stateful, multi-step, agentic, and multi-agent AI workflows.

> This repository is an evolving educational workspace. New examples, experiments, notes, mini-projects, and end-to-end implementations will be added as I progress through LangChain, RAG, and LangGraph.

---

## Table of Contents

- [Learning Goals](#learning-goals)
- [Topics Covered](#topics-covered)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Environment Configuration](#environment-configuration)
- [Running the Examples](#running-the-examples)
- [Module Guide](#module-guide)
- [Document Loader Path Configuration](#document-loader-path-configuration)
- [Current Repository Status](#current-repository-status)
- [Troubleshooting](#troubleshooting)
- [Suggested Roadmap](#suggested-roadmap)
- [Author](#author)

---

## Learning Goals

This repository is being developed as a structured learning journey with three major goals:

### 1. Learn LangChain Completely

I plan to study LangChain from the fundamentals to advanced application development, including:

- Chat models and LLM integrations
- Prompt templates and prompt composition
- Message history and conversational memory
- Output parsers and structured outputs
- LangChain Expression Language (LCEL)
- Chains and runnable composition
- Document loaders and text splitters
- Embeddings and vector stores
- Retrievers and retrieval strategies
- Tools, agents, and tool calling
- Memory and conversational state
- Streaming, batching, and asynchronous execution
- Callbacks, tracing, evaluation, and observability
- Production-oriented LangChain application design

### 2. Build Complete RAG Systems

I plan to progress from basic document loading to complete Retrieval-Augmented Generation pipelines covering:

- Document ingestion
- Text cleaning and metadata handling
- Chunking strategies
- Embedding generation
- Vector databases
- Semantic, keyword, and hybrid retrieval
- Retriever configuration
- Query transformation
- Reranking
- Context compression
- Conversation-aware retrieval
- Source attribution and citations
- RAG evaluation
- Hallucination reduction
- Advanced and agentic RAG architectures
- End-to-end RAG applications

### 3. Learn LangGraph

After building a strong LangChain and RAG foundation, I plan to learn LangGraph for advanced AI workflows, including:

- Graph-based workflow design
- Nodes, edges, and conditional routing
- Shared and persistent state
- Checkpointing
- Human-in-the-loop workflows
- Cyclic and iterative execution
- Tool-using agents
- Multi-agent collaboration
- Planning and reflection workflows
- Stateful conversational agents
- Agentic RAG
- Fault-tolerant and resumable AI systems

The final objective is to move from isolated learning examples to production-style Generative AI applications that combine **LangChain, RAG, LangGraph, vector databases, APIs, and user interfaces**.

---

## Topics Covered

This repository currently includes examples for:

- Hugging Face hosted inference with `HuggingFaceEndpoint`
- Local Hugging Face model execution with `HuggingFacePipeline`
- Chat models using `ChatHuggingFace`
- Conversation history with LangChain message objects
- Static and dynamic prompt templates
- Saving prompt templates as JSON
- Streamlit-based prompt interaction
- Text embeddings with Sentence Transformers
- Cosine-similarity-based semantic search
- String, JSON, structured, and Pydantic output parsing
- Structured output using `TypedDict`, JSON Schema, and Pydantic
- Sequential, parallel, conditional, passthrough, and lambda runnables
- LCEL pipelines using the `|` operator
- Text and PDF document loading
- Early RAG foundations through document ingestion

---

## Repository Structure

```text
Gen_Ai/
│
├── CHAINS/
│   ├── conditionchain.py
│   ├── parallelchain.py
│   └── simplechain.py
│
├── GK OF LANGCHAIN/
│   ├── CHATBOT/
│   │   └── chatbot.py
│   ├── CHATMODELS/
│   │   ├── huggingface.py
│   │   └── local_hugging.py
│   ├── EMBEDDED_MODELS/
│   │   ├── docs_similarity.py
│   │   └── embedding_local.py
│   └── PROMPTS/
│       ├── prompt_generator.py
│       ├── prompt_template.json
│       └── prompts_ui.py
│
├── OUTPUT OF LLMS/
│   ├── NON STRUCTURED OUTPUT LLMS/
│   │   ├── json_outputparser.py
│   │   ├── pydantic_op.py
│   │   ├── stroutparser.py
│   │   └── structured_op.py
│   └── STRUCTURED OUTPUT LLMS/
│       ├── with_so_json.py
│       ├── with_so_pydantic.py
│       └── with_structured_output_typeddict.py
│
├── RAG/
│   └── DOCUMENT LOADERS/
│       ├── ASVD.pdf
│       ├── love.txt
│       ├── pypdfloader.py
│       └── text_loaders.py
│
├── RUNNABLES/
│   ├── runnable_branch.py
│   ├── runnable_lambda.py
│   ├── runnable_parallel.py
│   ├── runnable_passthrough.py
│   └── runnable_sequence.py
│
├── .gitignore
├── requirements.txt
└── test.py
```

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Prompting, chaining, model integration, output parsing, and runnables |
| LangChain Hugging Face | Hugging Face model and embedding integrations |
| Hugging Face Hub | Hosted model inference and model downloads |
| Sentence Transformers | Local text embeddings |
| Pydantic | Schema validation and typed model outputs |
| Scikit-learn | Cosine similarity calculation |
| Streamlit | Basic user interface for prompt interaction |
| PyPDF | PDF parsing through a LangChain document loader |
| python-dotenv | Loading API credentials from `.env` |

---

## Prerequisites

Before running the examples, install:

- Python 3.10 or newer
- Git
- A Hugging Face account
- A Hugging Face access token
- Access permission for any gated models used by the scripts

Some examples download models locally. Ensure that your system has enough storage and memory before running those files.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Shashankvishnudatta/Gen_Ai.git
cd Gen_Ai
```

### 2. Create a virtual environment

#### Windows Command Prompt

```bat
python -m venv venv
venv\Scripts\activate
```

#### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### Linux or macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the listed dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install the additional packages used by the current examples

Some imported packages are not yet included in `requirements.txt`.

```bash
pip install langchain-community pypdf streamlit sentence-transformers pydantic grandalf
```

---

## Environment Configuration

Create a `.env` file in the repository root:

```env
HUGGINGFACEHUB_API_TOKEN=your_hugging_face_access_token
```

The `.env` file is already excluded through `.gitignore`, so your token should not be committed to GitHub.

Never hard-code or publicly share your Hugging Face token.

---

## Running the Examples

Because several folders contain spaces, wrap file paths in quotes.

### Check the installed LangChain version

```bash
python test.py
```

### Run a hosted Hugging Face chat model

```bash
python "GK OF LANGCHAIN/CHATMODELS/huggingface.py"
```

### Run the conversational chatbot

```bash
python "GK OF LANGCHAIN/CHATBOT/chatbot.py"
```

Type `exit` to stop the chatbot.

### Run a local Hugging Face model

```bash
python "GK OF LANGCHAIN/CHATMODELS/local_hugging.py"
```

This example downloads and runs `TinyLlama/TinyLlama-1.1B-Chat-v1.0` locally.

### Generate an embedding

```bash
python "GK OF LANGCHAIN/EMBEDDED_MODELS/embedding_local.py"
```

### Run semantic document similarity

```bash
python "GK OF LANGCHAIN/EMBEDDED_MODELS/docs_similarity.py"
```

### Start the Streamlit prompt interface

```bash
streamlit run "GK OF LANGCHAIN/PROMPTS/prompts_ui.py"
```

### Run chain examples

```bash
python "CHAINS/simplechain.py"
python "CHAINS/parallelchain.py"
python "CHAINS/conditionchain.py"
```

### Run runnable examples

```bash
python "RUNNABLES/runnable_sequence.py"
python "RUNNABLES/runnable_parallel.py"
python "RUNNABLES/runnable_passthrough.py"
python "RUNNABLES/runnable_lambda.py"
python "RUNNABLES/runnable_branch.py"
```

### Run document loader examples

```bash
python "RAG/DOCUMENT LOADERS/text_loaders.py"
python "RAG/DOCUMENT LOADERS/pypdfloader.py"
```

Update the file paths in these scripts before running them on another computer.

---

## Module Guide

### 1. Chat Models

The `GK OF LANGCHAIN/CHATMODELS` directory demonstrates two model-execution approaches:

- `huggingface.py` invokes a hosted Hugging Face model.
- `local_hugging.py` downloads a smaller model and executes it through a local Hugging Face pipeline.

### 2. Chatbot with Conversation History

`GK OF LANGCHAIN/CHATBOT/chatbot.py` creates a command-line chatbot using:

- `SystemMessage`
- `HumanMessage`
- `AIMessage`
- A continuously updated chat-history list

This demonstrates how previous messages can be passed back to the model to preserve conversational context.

### 3. Prompt Engineering

The prompt examples demonstrate:

- Creating a `PromptTemplate`
- Defining input variables
- Validating a template
- Saving a reusable prompt as JSON
- Collecting prompts through a Streamlit interface

### 4. Embeddings and Semantic Similarity

The embedding examples use:

```text
sentence-transformers/all-MiniLM-L6-v2
```

`embedding_local.py` converts text into a numerical vector.

`docs_similarity.py`:

1. Embeds a user query.
2. Embeds a collection of documents.
3. Calculates cosine similarity.
4. Returns the most semantically similar document.

### 5. Output Parsing

The output examples demonstrate multiple ways to convert raw LLM responses into predictable data:

- `StrOutputParser` for plain strings
- `JsonOutputParser` for JSON
- `StructuredOutputParser` with response schemas
- `PydanticOutputParser` for validated Python objects
- `with_structured_output()` with:
  - Pydantic models
  - `TypedDict`
  - JSON Schema

### 6. Chains

The `CHAINS` directory demonstrates:

- A simple prompt-model-parser chain
- Parallel generation of notes and quiz questions
- Conditional sentiment classification and response generation

The examples use LangChain Expression Language:

```python
chain = prompt | model | parser
```

### 7. Runnables

The `RUNNABLES` directory contains examples for:

- `RunnableSequence`
- `RunnableParallel`
- `RunnablePassthrough`
- `RunnableLambda`
- `RunnableBranch`

These abstractions make it possible to construct reusable and composable AI workflows.

### 8. Document Loading and RAG Foundations

The `RAG/DOCUMENT LOADERS` directory demonstrates:

- Loading plain text with `TextLoader`
- Loading PDF content with `PyPDFLoader`

At the current stage, this section covers document ingestion only. A complete RAG pipeline would additionally require:

1. Document chunking
2. Embedding generation
3. Vector-store indexing
4. Retriever configuration
5. Context-aware generation
6. Source citation or metadata handling

---

## Document Loader Path Configuration

The current document loader scripts contain absolute Windows paths tied to the original development computer.

For portability, replace them with paths relative to each script.

### Portable PDF loader example

```python
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

current_directory = Path(__file__).resolve().parent
pdf_path = current_directory / "ASVD.pdf"

loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

print(documents[0].page_content)
```

### Portable text loader example

```python
from pathlib import Path
from langchain_community.document_loaders import TextLoader

current_directory = Path(__file__).resolve().parent
text_path = current_directory / "love.txt"

loader = TextLoader(str(text_path), encoding="utf-8")
documents = loader.load()

print(documents[0].page_content)
```

---

## Current Repository Status

The repository currently functions as a collection of independent learning exercises.

It is intentionally being expanded into a complete learning workspace for:

- LangChain fundamentals and advanced concepts
- Complete RAG application development
- LangGraph-based stateful and agentic workflows
- Practical mini-projects and end-to-end Generative AI systems

Important characteristics:

- Most example inputs are hard-coded inside the scripts.
- Hosted-model examples require a valid Hugging Face token.
- Model availability depends on Hugging Face access and inference support.
- Some files use absolute Windows paths that must be changed on other systems.
- The Streamlit, PDF, community-loader, Sentence Transformer, and graph-display dependencies are not yet fully represented in `requirements.txt`.
- The RAG directory currently demonstrates document loading but does not yet implement a complete retrieval pipeline.
- There is no unified command-line interface, API, automated test suite, or deployment configuration yet.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'pypdf'`

```bash
pip install pypdf
```

### `ModuleNotFoundError: No module named 'langchain_community'`

```bash
pip install langchain-community
```

### `ModuleNotFoundError: No module named 'streamlit'`

```bash
pip install streamlit
```

### `ModuleNotFoundError: No module named 'sentence_transformers'`

```bash
pip install sentence-transformers
```

### Error while printing a chain graph

Install `grandalf`:

```bash
pip install grandalf
```

### Hugging Face authentication error

Confirm that:

1. The `.env` file exists in the repository root.
2. `HUGGINGFACEHUB_API_TOKEN` contains a valid token.
3. Your Hugging Face account has permission to access the selected model.
4. The model supports the requested inference task.

### Model is unavailable or unsupported

The repository uses multiple Hugging Face model IDs. If a model is unavailable through your account or inference provider, replace the `repo_id` with another compatible instruction-tuned model.

### `FileNotFoundError` in document loaders

Replace the hard-coded path with a relative path, as shown in the [Document Loader Path Configuration](#document-loader-path-configuration) section.

### Error in `pydantic_op.py` related to `sympy`

The line below is unused and can be removed:

```python
from sympy import field
```

The script already imports the required `Field` object from Pydantic:

```python
from pydantic import BaseModel, Field
```

---

## Suggested Roadmap

### Phase 1 — Complete LangChain Fundamentals

- Chat models and LLM integrations
- Prompt templates and messages
- Output parsers and structured outputs
- LCEL chains and runnables
- Streaming, batching, and asynchronous execution
- Tool calling and agents
- Memory, callbacks, tracing, and evaluation

### Phase 2 — Complete RAG Development

- Portable document ingestion
- Text splitters and metadata
- Embeddings and vector stores
- Similarity search and retrievers
- Conversational RAG
- Hybrid retrieval and reranking
- Context compression
- Source citations
- RAG evaluation and hallucination control
- End-to-end RAG applications

### Phase 3 — LangGraph

- Graph state and schemas
- Nodes, edges, and conditional routing
- Persistence and checkpointing
- Human-in-the-loop execution
- Tool-using agents
- Planning, reflection, and retry loops
- Multi-agent systems
- Agentic RAG workflows

### Phase 4 — Production-Style Projects

- Build reusable model and configuration modules
- Replace hard-coded inputs with CLI, API, or UI inputs
- Add exception handling and logging
- Add automated tests
- Pin dependency versions
- Add Streamlit or web interfaces
- Add FastAPI services
- Add observability and evaluation
- Add GitHub Actions
- Add deployment configurations
- Add a project license

---

## Author

**Nagula Shashank Vishnu Datta**

- GitHub: [@Shashankvishnudatta](https://github.com/Shashankvishnudatta)
- Repository: [Gen_Ai](https://github.com/Shashankvishnudatta/Gen_Ai)

---

## Acknowledgements

This learning repository uses the LangChain ecosystem, Hugging Face models and embeddings, Sentence Transformers, Streamlit, Pydantic, and related open-source Python libraries.
