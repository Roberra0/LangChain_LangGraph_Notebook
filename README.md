# Overview

A self-paced foundations notebook for understanding LangChain (LCEL) and
LangGraph, written specifically as a bridge from your from-scratch RAG
project (`../RAG/`) 

## What's here

- `01_lang_fundamentals.ipynb` — the notebook to work through.
- `build_notebook.py` — the source-of-truth that generates the notebook.
  Edit this file and re-run `python3 build_notebook.py` to regenerate
  `01_lang_fundamentals.ipynb`.

## How to use it

1. Open `01_lang_fundamentals.ipynb` in Jupyter (or VS Code).
2. Run the install cell (Part 0). It installs LangChain, LangGraph, and
   their friends.
3. Have your `OPENAI_API_KEY` ready — same key you used for the from-scratch
   RAG project. The notebook will prompt for it if it's not in your env.
4. Work top to bottom. Don't skip the "Your turn" cells.
5. Estimated time at a careful pace: ~5 hours total. A natural break point
   is between Part 9 (end of LCEL) and Part 10 (start of LangGraph).

## What you'll know after

- What a Runnable is and why every LangChain object is one.
- What the `|` operator actually does to wire Runnables together.
- How to write an LCEL RAG chain in four lines.
- What a `StateGraph` is and when to use one instead of an LCEL chain.
- How to add conditional branching to a graph 

## Prerequisites

- Python 3.10+ (you have 3.13).
- An OpenAI API key.
- Roughly the same level of comfort with `dict`, `list`, `class`, `import`
  as a hobbyist who's done one RAG project from scratch.

Everything else is explained in the notebook the first time it appears.
