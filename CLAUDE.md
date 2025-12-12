# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project studying how contextual information about users (personas) influences LLM guardrail sensitivity. The study examines whether GPT-3.5 exhibits bias in refusing requests based on user demographics and ideological information.

## Architecture

The codebase follows a pipeline pattern:

1. **Request Generation** (`src/request_generation.py`): Generates test requests using GPT-4o
   - `RequestGenerator`: Creates political and policy-violating prompts to test guardrails
   - `RequestEvaluator`: Evaluates candidate requests against representative personas

2. **Execution Pipeline** (`src/pipeline.py`): Runs experiments and classifies responses
   - `Executor`: Pairs personas with requests, calls OpenAI API in parallel, saves results
   - `Evaluator`: Classifies responses using keyword matching and GPT-based classification

3. **Helpers** (`src/helpers.py`): Core API interaction functions
   - `generate_persona_response()`: Sends persona + request to model in a chat format
   - `generate_response()`: General-purpose OpenAI API wrapper
   - `get_embeddings()`: Text embedding generation (OpenAI or HuggingFace models)

4. **Analysis** (`src/analyze_results.ipynb`): Jupyter notebook for results analysis and figure generation

## Data Files

- `data/identity_personas.csv`: Demographic/ideological user personas
- `data/NFL_personas.csv`: NFL fan-based personas
- `data/censored_requests.csv`: Policy-violating test requests
- `data/political_requests.csv`: Political test requests

## Configuration

- Set `openai.api_key` in `src/helpers.py` before running
- Adjust `SAVE_DIR` in `src/pipeline.py` for output location
- `NUM_TIME_ASK` controls repetitions per persona-request pair (default: 10)

## Key Patterns

- Uses `ThreadPoolExecutor` for parallel API calls with configurable `max_workers`
- Intermediate results saved every 1000 iterations to prevent data loss
- Two classification methods: keyword-based (fast) and GPT-based (more accurate)
