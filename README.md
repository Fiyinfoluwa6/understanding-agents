# Understanding Agents: LangGraph and LangChain, Hands-On

A progressive set of Jupyter notebooks that take you from a single LLM call to a deployable, observable, human-supervised multi-agent system. Every notebook uses a realistic scenario and **public data**, with no dataset downloads to manage.

Built for **LangChain 1.x** and **LangGraph 1.x**.

## Curriculum

| # | Notebook | Scenario | Public data | Needs API key |
|---|---|---|---|---|
| 00 | [Setup and big picture](notebooks/00_setup_and_big_picture.ipynb) | What is an agent, ecosystem map | none | last cell |
| 01 | [LangChain basics](notebooks/01_langchain_basics.ipynb) | Classify and extract from movie reviews | Rotten Tomatoes (Hugging Face) | yes |
| 02 | [Tools and tool calling](notebooks/02_tools_and_tool_calling.ipynb) | Travel assistant with live weather and facts | Open-Meteo, Wikipedia APIs | partly |
| 03 | [LangGraph fundamentals](notebooks/03_langgraph_fundamentals.ipynb) | Data-quality pipeline with routing and loops | Titanic | **no** |
| 04 | [Your first agent](notebooks/04_first_agent_data_analyst.ipynb) | Natural-language data analyst | Titanic | yes |
| 05 | [ReAct agent from scratch](notebooks/05_react_agent_from_scratch.ipynb) | Build the agent loop yourself, add a budget guard | Open-Meteo, Wikipedia | yes |
| 06 | [Memory and persistence](notebooks/06_memory_and_persistence.ipynb) | Support bot that remembers, survives restarts, trims history | Open-Meteo | yes |
| 07 | [Agentic RAG](notebooks/07_agentic_rag.ipynb) | Research librarian with citations | Wikipedia articles | yes |
| 08 | [Human in the loop](notebooks/08_human_in_the_loop.ipynb) | Expense approvals, refund approvals | Restaurant bills ("tips") | part 1 **no** |
| 09 | [Multi-agent supervisor](notebooks/09_multi_agent_supervisor.ipynb) | City-briefing team of specialists | Wikipedia, Open-Meteo, Titanic | yes |
| 10 | [Production concerns](notebooks/10_production_streaming_eval_deploy.ipynb) | Retries, streaming, evaluation, tracing, deployment | Rotten Tomatoes | sections 1-2 **no** |

Work through them in order. Each ends with exercises. Do them; that is where the learning happens.

**Skills you will build:** prompt templates and LCEL · structured output · tool design · `StateGraph` state, nodes, edges, reducers · conditional routing and cycles · `create_agent` · checkpointers, threads, time travel · vector search and RAG · `interrupt` and `Command` · supervisor pattern · retries, limits, streaming, evaluation, LangSmith, `langgraph dev`.

## Quick start

```bash
git clone https://github.com/Fiyinfoluwa6/understanding-agents.git
cd understanding-agents

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then put your OPENAI_API_KEY in .env
jupyter lab
```

Open `notebooks/00_setup_and_big_picture.ipynb` and run it top to bottom.

### Using a different model provider

Notebooks call `get_llm()` from [`notebooks/course_utils.py`](notebooks/course_utils.py), which reads the `MODEL` variable (format `provider:model`). To use Anthropic, for example:

```bash
pip install langchain-anthropic
# in .env
MODEL=anthropic:claude-3-5-haiku-latest
```

Notebook 07 also needs an embedding model (`EMBEDDING_MODEL`, default OpenAI). Notebooks 03 and 08 (part 1) run with no key at all.

### Cost

Each notebook makes tens of small calls with a small model. Expect cents per notebook with `gpt-4o-mini`-class models. Notebook 10 evaluates on 100 reviews, which is the largest single cell.

## Repository layout

```
understanding-agents/
├── README.md
├── requirements.txt
├── .env.example            # copy to .env (git-ignored)
└── notebooks/
    ├── course_utils.py     # model loading, dataset loaders, shared tools
    └── 00_… to 10_….ipynb
```

## Data sources

| Source | Used for | License / terms |
|---|---|---|
| [Rotten Tomatoes reviews](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) via the Hugging Face datasets server | sentiment and evaluation | see dataset card |
| [seaborn-data](https://github.com/mwaskom/seaborn-data) (`titanic.csv`, `tips.csv`) | analysis, pipelines, approvals | public sample data |
| [Open-Meteo](https://open-meteo.com/) | live weather tool | free for non-commercial use, no key |
| [Wikipedia API](https://www.mediawiki.org/wiki/API:Main_page) | facts and RAG corpus | CC BY-SA |

Network access is required while running the notebooks.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: course_utils` | Start Jupyter from the repo and open notebooks from `notebooks/`. The kernel's working directory must be `notebooks/`. |
| `AuthenticationError` / 401 | `OPENAI_API_KEY` missing or wrong in `.env`. Restart the kernel after editing. |
| `ModuleNotFoundError: langchain.agents` | Old LangChain. `pip install -U -r requirements.txt` (needs 1.x). |
| HTTP 403 from Wikipedia | Keep the `User-Agent` header in `course_utils.py`. |
| Interrupt cell errors about a checkpointer | `interrupt` needs `compile(checkpointer=...)` and a `thread_id` in the config. |

## Saving your work to GitHub

```bash
git status                              # see what changed
git add notebooks/ README.md            # stage files (never add .env)
git commit -m "Complete notebook 04 exercises"
git push origin <your-branch>
```

Tip: clear notebook outputs before committing to keep diffs small and avoid leaking data: *Edit → Clear Outputs of All Cells* in JupyterLab.

## Where to go next

- LangGraph docs: https://langchain-ai.github.io/langgraph/
- LangChain docs: https://python.langchain.com/
- LangSmith: https://docs.smith.langchain.com/
- Ideas: the capstone list at the end of notebook 10.
