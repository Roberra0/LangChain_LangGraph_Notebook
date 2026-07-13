"""
Build script for `02_agents_and_tools.ipynb`.

Run with:   python3 build_notebook_02.py
Output:     ./02_agents_and_tools.ipynb

Target runtime for the reader: ~60 min at a careful pace.
Assumes notebook 1 (LangChain / LCEL / LangGraph fundamentals) is done.
"""

import json
from pathlib import Path
from textwrap import dedent


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    }


# ============================================================================
# PART 0 — Setup
# ============================================================================

def part_0():
    return [
        md("""
        # LangGraph Agents — Tools, Cycles, Tracing, Eval

        This notebook is the continuation of `01_lang_fundamentals.ipynb`. It
        covers the *new* material in AIE8's
        `05_Our_First_Agent_with_LangGraph` notebook:

        1. **Tools** — Python functions the LLM can request to call.
        2. **`bind_tools`** — wiring tools to a model.
        3. **`MessagesState` + `add_messages`** — a state shape that *accumulates*
           rather than overwrites.
        4. **`ToolNode`** — a prebuilt LangGraph node that runs tool calls.
        5. **The agent loop** — a cycle in the graph (`agent → action → agent → ...`).
        6. **LangSmith** — automatic tracing and small-scale evaluation.
        7. **Loop limits + helpfulness** — keeping the cycle from running forever.

        Target time: about **60 minutes** at a careful pace. The graph wiring
        will feel familiar from notebook 1 — tools and the loop are the new
        ideas. We won't slow down to re-explain Runnables or `|`.
        """),
        md("""
        ## 0.1 What you need before starting

        - **OpenAI key** — same one as before.
        - **Tavily key** — free signup at https://tavily.com. They give you
          a generous free tier; the key looks like `tvly-...`.
        - **LangSmith key** — free signup at https://smith.langchain.com.
          Settings → API Keys. Key looks like `lsv2_...`.

        Both Tavily and LangSmith free tiers cover this notebook many times
        over. Sign up and grab the keys *before* you run the next cell.
        """),
        code("""
        # Run once. Safe to re-run.
        %pip install -q langchain langchain-core langchain-openai langchain-community langgraph langsmith tavily-python arxiv openevals
        """),
        code("""
        import os
        import getpass
        from uuid import uuid4

        # --- OpenAI ---
        if not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI key: ")

        # --- Tavily (web search tool) ---
        if not os.environ.get("TAVILY_API_KEY"):
            os.environ["TAVILY_API_KEY"] = getpass.getpass("Tavily key (tvly-...): ")

        # --- LangSmith (tracing + eval) ---
        if not os.environ.get("LANGCHAIN_API_KEY"):
            os.environ["LANGCHAIN_API_KEY"] = getpass.getpass("LangSmith key (lsv2_...): ")

        # Turn tracing ON. Every LangChain/LangGraph call from here will be
        # logged to LangSmith automatically. We give the run a unique project
        # name so the traces are easy to find later.
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"]    = f"lang_basics-agents-{uuid4().hex[:8]}"

        print("Project:", os.environ["LANGCHAIN_PROJECT"])
        """),
    ]


# ============================================================================
# PART 1 — Why agents? The tension.
# ============================================================================

def part_1():
    return [
        md("""
        # Part 1 — Why Agents?

        **Why / Goal:** Understand the *limitation* an LCEL chain or simple
        graph has, and why "tool calling" was invented to fix it.

        **Estimated time:** 3 min. Just reading.
        """),
        md("""
        ## 1.1 The tension

        In notebook 1, every chain we built had a **fixed shape**: retrieve,
        prompt, model, parse. The model only ever sees the context the
        retriever fetched. If the answer needs information the retriever
        doesn't have — say, the current weather, today's news, or a
        calculation — the model has to either guess or say "I don't know."

        We want the model to be able to say *"I don't know yet, but if I
        could call this Python function I might find out."* Then the
        framework should execute the function and feed the result back to
        the model so it can keep going.

        ## 1.2 Mental model — tool calling

        Modern LLMs (OpenAI's, Anthropic's, etc.) support **function calling**.
        We give the model a menu of available functions — each with a name,
        a description, and an argument schema. When asked a question, the
        model can choose to either:

        - Answer directly, or
        - **Request a tool call** — output something like *"please call
          `add` with `a=3, b=4`"*.

        The model doesn't run the function. It just asks. Our job is to
        execute the request and hand the result back to the model. The
        model then incorporates that result into its next response — which
        might be another tool call, or a final answer.

        That back-and-forth is a **cycle** in the graph:

        ```
                ┌──── action (run the tool) ────┐
                ▼                                │
              agent (call model) ──── if tool_calls in last msg, loop ───┘
                │
                └── else → END
        ```

        That cycle is the whole reason LangGraph exists.
        """),
    ]


# ============================================================================
# PART 2 — Tools (Tavily, Arxiv)
# ============================================================================

def part_2():
    return [
        md("""
        # Part 2 — The Toolbelt: Tavily and Arxiv

        **Why / Goal:** Set up two ready-made tools. Tavily searches the web;
        Arxiv searches academic papers. We'll give the agent access to both.

        **Estimated time:** 5 min.
        """),
        md("""
        ## 2.1 Two community-provided tools

        LangChain's `langchain_community` package ships with hundreds of
        prebuilt tools. We won't write any from scratch — we'll just import
        these two.
        """),
        code("""
        from langchain_community.tools.tavily_search import TavilySearchResults
        from langchain_community.tools.arxiv.tool import ArxivQueryRun

        tavily_tool = TavilySearchResults(max_results=3)
        arxiv_tool  = ArxivQueryRun()

        tool_belt = [tavily_tool, arxiv_tool]

        for t in tool_belt:
            print(f"name        : {t.name}")
            print(f"description : {t.description[:120]}...")
            print()
        """),
        md("""
        The `name` and `description` are **how the model knows what each
        tool is for**. When we bind these tools to a model (next Part),
        these strings get shipped to the model along with each request.
        The model reads them, decides which (if any) to call.

        That's the answer to AIE8's Question #1: *"How does the model
        determine which tool to use?"* — it reads the descriptions.
        """),
        md("""
        ## 2.2 Tools are Runnables

        Each tool has `.invoke()`. We can call them directly, no model
        involved, just to see what they do.
        """),
        code("""
        # Direct call (no LLM)
        result = tavily_tool.invoke({"query": "what is langgraph"})
        print(type(result))
        print(result[0] if isinstance(result, list) else result)
        """),
        code("""
        # Same for arxiv
        result = arxiv_tool.invoke({"query": "retrieval augmented generation"})
        print(result[:500], "...")
        """),
        md("""
        Good — both tools work standalone. Now we hand them to a model.
        """),
    ]


# ============================================================================
# PART 3 — bind_tools
# ============================================================================

def part_3():
    return [
        md("""
        # Part 3 — Binding Tools to a Model

        **Why / Goal:** Teach the model what tools it has. After binding,
        the model's responses may include `.tool_calls` — structured
        requests for us to execute.

        **Estimated time:** 8 min.
        """),
        md("""
        ## 3.1 `bind_tools`

        `model.bind_tools([...])` returns a **new model** with the tools
        attached. Calling `.invoke()` on it works as before, but the
        returned `AIMessage` may now have a non-empty `.tool_calls` list.
        """),
        code("""
        from langchain_openai import ChatOpenAI

        base_model       = ChatOpenAI(model="gpt-4.1-nano", temperature=0)
        model_with_tools = base_model.bind_tools(tool_belt)
        print("ready")
        """),
        md("""
        ## 3.2 Watch the model *decide*

        Two prompts. One the model can answer from memory (it shouldn't
        call any tool). One that probably needs a search (it should ask
        Tavily or Arxiv).
        """),
        code("""
        from langchain_core.messages import HumanMessage

        # Easy: no tool needed
        easy_msg = model_with_tools.invoke([HumanMessage(content="What is 2 + 2?")])
        print("=== Easy question ===")
        print("content    :", easy_msg.content)
        print("tool_calls :", easy_msg.tool_calls)
        print()

        # Harder: probably needs to look things up
        hard_msg = model_with_tools.invoke([
            HumanMessage(content="Find a recent arxiv paper about deep research agents.")
        ])
        print("=== Hard question ===")
        print("content    :", hard_msg.content)
        print("tool_calls :", hard_msg.tool_calls)
        """),
        md("""
        Things to notice:

        - For the easy question, `content` has the answer and `tool_calls`
          is `[]`.
        - For the hard one, `content` is usually empty and `tool_calls`
          contains one or more dicts like
          `{"name": "arxiv", "args": {"query": "..."}, "id": "call_..."}`.

        The model is *requesting* the call. It hasn't actually searched
        anything yet. We have to execute the request and hand the result
        back.
        """),
        md("""
        ## 3.3 Reflection

        1. After `bind_tools`, what changes about the model's response shape?
        2. Where does the model find the list of tools and their descriptions?
        3. What does the model NOT do, even when it returns `tool_calls`?
        """),
    ]


# ============================================================================
# PART 4 — MessagesState + add_messages
# ============================================================================

def part_4():
    return [
        md("""
        # Part 4 — A New State Shape: Messages That Accumulate

        **Why / Goal:** In notebook 1, our State had separate keys
        (`question`, `context`, `answer`) and each node *overwrote* the key
        it touched. For an agent loop, every iteration produces a new
        message we want to *keep* — the conversation grows. We need a
        state field whose updates **append** rather than **replace**.

        **Estimated time:** 7 min. Important conceptually.
        """),
        md("""
        ## 4.1 The tension

        Recall from notebook 1: when a node returned `{"answer": "X"}`, the
        framework replaced `state["answer"]` with `"X"`. That's fine when
        the field is a single value.

        But for the agent loop, here's what we want to happen across
        iterations:

        ```
        After human asks: state["messages"] = [HumanMessage("...")]
        After agent runs: state["messages"] = [HumanMessage("..."), AIMessage(tool_calls=[...])]
        After action runs: state["messages"] = [HumanMessage("..."), AIMessage(...), ToolMessage("...")]
        After agent runs:  state["messages"] = [Human, AI, Tool, AIMessage("final")]
        ```

        Every node *adds* to the list. If returning `{"messages": [new]}`
        replaced the whole list, we'd lose history.

        ## 4.2 Mental model — reducers

        LangGraph lets us declare, per field, **how updates should merge
        with the existing value**. That merge function is called a
        **reducer**. The default reducer is "replace." For `messages`, we
        want the reducer to be "append."

        The append reducer is provided as `add_messages` from
        `langgraph.graph.message`. We attach it to a field using `Annotated`.

        `Annotated` is a Python typing tool that lets us write `Annotated[
        T, metadata]` — the type is still `T`, but tools can read the extra
        metadata. LangGraph reads the metadata to find the reducer.
        """),
        code("""
        from typing import Annotated
        from typing_extensions import TypedDict
        from langgraph.graph.message import add_messages

        class AgentState(TypedDict):
            # The type is `list`. The metadata `add_messages` tells LangGraph
            # "when a node returns a value for this field, append instead of replace."
            messages: Annotated[list, add_messages]
        """),
        md("""
        That's it. One field, with a reducer attached. Compare to notebook
        1's three-field State (`question`, `context`, `answer`) — this
        one is simpler in shape but richer in content, because the
        `messages` list IS the conversation history.
        """),
        md("""
        ## 4.3 Quick demo — see the reducer at work

        We'll skip the graph for a moment and just call `add_messages`
        directly to prove it appends rather than replaces.
        """),
        code("""
        from langchain_core.messages import HumanMessage, AIMessage

        existing = [HumanMessage(content="hi")]
        new      = [AIMessage(content="hello!")]

        merged = add_messages(existing, new)
        for m in merged:
            print(f"  [{m.type}] {m.content}")
        """),
        md("""
        Exactly the same pattern LangGraph will use when nodes return
        `{"messages": [some_new_message]}`.
        """),
    ]


# ============================================================================
# PART 5 — Agent loop graph
# ============================================================================

def part_5():
    return [
        md("""
        # Part 5 — The Agent Loop Graph

        **Why / Goal:** Build the actual agent. Two nodes, one conditional
        edge, one cycle.

        **Estimated time:** 12 min.
        """),
        md("""
        ## 5.1 The shape

        ```
                  ┌──────────────────────────────┐
                  ▼                              │
        START → agent ─── tool_calls? ───────────┤
                  │                              │
                  └── no → END               yes ▼
                                             action (ToolNode)
        ```

        Two nodes:

        - **`agent`** — calls the model. The model decides: answer or
          request tool calls.
        - **`action`** — a prebuilt `ToolNode` that executes whatever tool
          calls are in the latest `AIMessage`, returns one `ToolMessage`
          per call.

        One conditional edge:

        - After `agent` runs, check the last message. If it has
          `.tool_calls`, go to `action`. Otherwise, go to `END`.

        One unconditional edge:

        - After `action` runs, always go back to `agent` so the model can
          see the tool results and decide what to do next.
        """),
        md("""
        ## 5.2 The two node functions
        """),
        code("""
        from langgraph.prebuilt import ToolNode

        # Node 1: agent — invoke the tool-bound model with the current message history
        def call_model(state: AgentState) -> dict:
            response = model_with_tools.invoke(state["messages"])
            # Return ONLY the new message. add_messages will append it.
            return {"messages": [response]}

        # Node 2: action — a prebuilt node that knows how to execute tool_calls
        tool_node = ToolNode(tool_belt)

        # Quick sanity-check the ToolNode standalone
        # (we'll wire it into a graph in a moment)
        print("nodes ready")
        """),
        md("""
        Note `ToolNode` is doing real work for us. Without it, we'd have
        to read `state["messages"][-1].tool_calls`, look up each tool by
        name, call it with the right args, wrap the result in a
        `ToolMessage` with the matching `tool_call_id`, and return them.
        `ToolNode` does that boilerplate.
        """),
        md("""
        ## 5.3 The conditional edge

        After the agent runs, we look at the last message. If it has any
        `tool_calls`, we route to `"action"`. Otherwise we route to `END`.
        """),
        code("""
        from langgraph.graph import StateGraph, START, END

        def should_continue(state: AgentState) -> str:
            last = state["messages"][-1]
            if getattr(last, "tool_calls", None):
                return "action"
            return "end"

        builder = StateGraph(AgentState)
        builder.add_node("agent",  call_model)
        builder.add_node("action", tool_node)

        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            should_continue,
            {
                "action": "action",   # route key → node name
                "end":    END,
            },
        )
        builder.add_edge("action", "agent")   # the cycle

        agent_graph = builder.compile()
        print("agent compiled")
        """),
        md("""
        ## 5.4 Run it — easy question first

        Should produce zero tool calls.
        """),
        code("""
        from langchain_core.messages import HumanMessage

        result = agent_graph.invoke({"messages": [HumanMessage(content="What is 2 + 2?")]})

        print(f"total messages: {len(result['messages'])}")
        for m in result["messages"]:
            print(f"  [{m.type}] {m.content[:120]}")
        """),
        md("""
        ## 5.5 Run it — needs a tool

        Should produce at least one tool call → action → final answer.
        """),
        code("""
        result = agent_graph.invoke({
            "messages": [HumanMessage(content="Find a recent arxiv paper about LangGraph agents and tell me its title.")]
        })

        print(f"total messages: {len(result['messages'])}")
        for m in result["messages"]:
            kind = m.type
            preview = (m.content or "")[:160]
            tool_calls = getattr(m, "tool_calls", None)
            print(f"  [{kind}] {preview}")
            if tool_calls:
                for tc in tool_calls:
                    print(f"      → tool_call: {tc['name']}({tc['args']})")
        """),
        md("""
        ## 5.6 Stream the trace

        `astream(..., stream_mode="updates")` yields one event per node
        execution. Useful when you want to *watch* the loop iterate.
        """),
        code("""
        async for chunk in agent_graph.astream(
            {"messages": [HumanMessage(content="Search arxiv for 'retrieval augmented generation survey' and summarise the most relevant paper in one sentence.")]},
            stream_mode="updates",
        ):
            for node, values in chunk.items():
                print(f"--- update from {node} ---")
                for m in values["messages"]:
                    print(f"  [{m.type}] {(m.content or '')[:200]}")
                    for tc in getattr(m, "tool_calls", []) or []:
                        print(f"      → {tc['name']}({tc['args']})")
                print()
        """),
        md("""
        ## 5.7 Your turn

        Ask the agent: *"Use arxiv to find a paper about LangGraph,
        then use the web search to find out where the first author works."*
        Stream the updates. Count how many times the `agent` node fires
        vs. the `action` node. That count is the loop depth.
        """),
        code("""
        # YOUR TURN

        # async for chunk in agent_graph.astream(
        #     {"messages": [HumanMessage(content=...)]},
        #     stream_mode="updates",
        # ):
        #     ...
        """),
        md("""
        ## 5.8 Reflection

        1. Trace a 4-iteration loop: human → agent → action → agent → END.
           How many messages are in `state["messages"]` at the end?
        2. Why does the edge from `action` go back to `agent` rather than
           straight to `END`?
        3. What would happen if the model is buggy and keeps emitting
           tool calls forever? (We'll fix this in Part 8.)
        """),
    ]


# ============================================================================
# PART 6 — LangSmith tracing
# ============================================================================

def part_6():
    return [
        md("""
        # Part 6 — LangSmith: Tracing for Free

        **Why / Goal:** When the agent loop has 6+ steps, printing them is
        OK but painful to debug. LangSmith records every step automatically
        and gives you a UI to inspect each one. You already turned it on
        in Part 0 — every call you ran above is already logged.

        **Estimated time:** 4 min. Mostly clicking in the browser.
        """),
        md("""
        ## 6.1 Open your traces

        Go to https://smith.langchain.com → Projects → find the project
        named like `lang_basics-agents-XXXXXXXX` (printed in Part 0). Open
        it.

        You should see a row for each `.invoke()` and `.astream()` you ran
        above. Click into one of the multi-step ones (the arxiv search).
        You'll see:

        - A tree of node executions (`agent`, `action`, `agent`, ...)
        - For each LLM call: the exact messages sent, the response, token
          counts, latency
        - For each tool call: the args and the result

        This is the whole reason LangSmith exists. You didn't have to add
        any logging code — setting `LANGCHAIN_TRACING_V2=true` (Part 0)
        was enough.

        > 🔄 Optional: re-run an `.invoke()` cell above and refresh
        > LangSmith. You'll see the new row appear in real time.
        """),
        md("""
        ## 6.2 Reflection

        1. What's the minimum you have to do in your code to enable
           tracing?
        2. What's one thing LangSmith shows you that the local `print`
           output didn't?
        """),
    ]


# ============================================================================
# PART 7 — Mini eval with LangSmith
# ============================================================================

def part_7():
    return [
        md("""
        # Part 7 — Tiny LangSmith Evaluation

        **Why / Goal:** Print-and-eyeball doesn't scale. LangSmith lets us
        define a small dataset of questions + expected outputs and
        automatically score the agent against it. We'll build the
        smallest meaningful example.

        **Estimated time:** 8 min.
        """),
        md("""
        ## 7.1 Wrap the agent for evaluation

        Evaluators expect `inputs: dict → outputs: dict`. Our agent
        expects `{"messages": [...]}` and returns the same. Let's wrap it
        in two small LCEL Runnables that adapt the shapes.

        (This is exactly the pattern from notebook 1, Part 6 — pipe-glue.)
        """),
        code("""
        from langchain_core.runnables import RunnableLambda

        to_agent_input    = RunnableLambda(lambda x: {"messages": [HumanMessage(content=x["text"])]})
        from_agent_output = RunnableLambda(lambda s: {"answer": s["messages"][-1].content})

        agent_for_eval = to_agent_input | agent_graph | from_agent_output

        print(agent_for_eval.invoke({"text": "What is LangGraph in one sentence?"}))
        """),
        md("""
        ## 7.2 Define a tiny dataset

        Three questions, each with a `must_mention` list — phrases that
        should appear in a good answer. The evaluator will score `1.0`
        only if every phrase shows up.
        """),
        code("""
        questions = [
            {
                "inputs":  {"text": "Use arxiv to find a paper about retrieval-augmented generation. What is the abbreviation usually used for that technique?"},
                "outputs": {"must_mention": ["RAG"]},
            },
            {
                "inputs":  {"text": "What does LangGraph add on top of LangChain?"},
                "outputs": {"must_mention": ["graph"]},
            },
            {
                "inputs":  {"text": "What is 17 times 23?"},
                "outputs": {"must_mention": ["391"]},
            },
        ]
        print(f"{len(questions)} examples ready")
        """),
        md("""
        ## 7.3 Upload to LangSmith
        """),
        code("""
        from langsmith import Client

        ls_client = Client()

        dataset_name = f"lang_basics_agent_eval_{uuid4().hex[:6]}"
        dataset = ls_client.create_dataset(
            dataset_name=dataset_name,
            description="Mini eval set for the lang_basics agent notebook.",
        )
        ls_client.create_examples(dataset_id=dataset.id, examples=questions)
        print("dataset:", dataset_name)
        """),
        md("""
        ## 7.4 Define one evaluator

        An evaluator is a function that gets the question, the agent's
        output, and the expected output, and returns a score. Ours is a
        plain Python `must_mention` check — every required phrase has to
        appear in the answer.
        """),
        code("""
        def must_mention(outputs: dict, reference_outputs: dict) -> float:
            required = reference_outputs.get("must_mention") or []
            return float(all(phrase.lower() in outputs["answer"].lower() for phrase in required))
        """),
        md("""
        > In the AIE8 notebook they also use `openevals.create_llm_as_judge`
        > for a more nuanced correctness score. We're keeping it simple
        > here — but the wiring is the same: add the evaluator to the
        > `evaluators=[...]` list.
        """),
        md("""
        ## 7.5 Run the eval

        This will run the agent on every question in the dataset, score
        each one, and upload everything to LangSmith.
        """),
        code("""
        results = ls_client.evaluate(
            agent_for_eval,
            data=dataset_name,
            evaluators=[must_mention],
            experiment_prefix="lang_basics_baseline",
            max_concurrency=2,
        )
        results
        """),
        md("""
        Open LangSmith → Datasets → your dataset → Experiments. You'll
        see one row per question with a `must_mention` score, plus the
        full trace of each agent run. Click into a failing row to see
        exactly where the agent went wrong.

        ## 7.6 Reflection

        1. What's the shape an evaluator function expects and returns?
        2. The `must_mention` evaluator scores `0` or `1` — pretty harsh.
           What's one obvious weakness? (Hint: synonyms; case; word order.)
        3. How would you imagine swapping it for an LLM-as-judge evaluator?
        """),
    ]


# ============================================================================
# PART 8 — Loop limits and helpfulness
# ============================================================================

def part_8():
    return [
        md("""
        # Part 8 — Loop Limits and Helpfulness Checks

        **Why / Goal:** Cycles can run forever if the model keeps emitting
        tool calls. Two safety patterns:

        1. **Hard limit** — count messages, exit if too many.
        2. **Helpfulness check** — after the model writes a final answer,
           a *second* LLM grades whether it actually addresses the
           original question. If not, loop back for another try.

        **Estimated time:** 4 min.
        """),
        md("""
        ## 8.1 The patterns, written out

        Both are implemented as extra logic in the conditional-edge
        function. The function returns one of three values:

        - `"action"` — model wants to call a tool, do it
        - `"end"` — we're done, exit
        - `"continue"` — answer is unhelpful, send back to the agent

        We'll write the function but not run a full demo; the wiring is
        identical to Part 5.
        """),
        code("""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        # A small judge — separate model, dedicated prompt.
        judge_prompt = ChatPromptTemplate.from_messages([
            ("system", "You judge whether an answer is helpful for a question. "
                       "Respond with exactly 'Y' or 'N'."),
            ("human",  "Question: {q}\\n\\nAnswer: {a}\\n\\nIs the answer helpful? Y or N."),
        ])
        judge_model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        helpfulness_chain = judge_prompt | judge_model | StrOutputParser()

        MAX_MESSAGES = 10

        def tool_call_or_helpful(state: AgentState) -> str:
            last = state["messages"][-1]
            # 1) Pending tool call? Run it.
            if getattr(last, "tool_calls", None):
                return "action"
            # 2) Safety: too many messages? Bail out.
            if len(state["messages"]) > MAX_MESSAGES:
                return "end"
            # 3) Final answer present — judge it.
            verdict = helpfulness_chain.invoke({
                "q": state["messages"][0].content,
                "a": last.content,
            })
            return "end" if "Y" in verdict.upper() else "continue"
        """),
        md("""
        ## 8.2 Wire it (the only difference)

        Same nodes as Part 5. The only change is in `add_conditional_edges`:
        we now route to `"agent"` for the `"continue"` case, so the loop
        can re-run.

        ```python
        builder.add_conditional_edges(
            "agent",
            tool_call_or_helpful,
            {
                "action":   "action",
                "continue": "agent",   # back into the loop
                "end":      END,
            },
        )
        ```

        That's it. Same graph shape, smarter routing function.
        """),
        md("""
        ## 8.3 Reflection

        1. Without `MAX_MESSAGES`, what could go wrong with the
           helpfulness check?
        2. The judge LLM is a small extra cost on every loop. When would
           you want it on, and when would the hard limit alone be enough?
        3. The AIE8 notebook bundles this into "Activity #4" — go open it
           now. The cells that previously needed your markdown commentary
           should now read like a slightly larger version of what you
           just built.
        """),
    ]


# ============================================================================
# PART 9 — Bridge back
# ============================================================================

def part_9():
    return [
        md("""
        # Part 9 — Bridge Back to AIE8 `05_Our_First_Agent_with_LangGraph`

        **Why / Goal:** Close the loop. Re-read the AIE8 notebook with
        new eyes.

        **Estimated time:** 2 min self-check + however long the re-read
        takes.
        """),
        md("""
        ## 9.1 Self-check

        Without scrolling, answer in your head:

        1. What does `model.bind_tools([...])` change about the model's
           output?
        2. Why does our `messages` field have `Annotated[list, add_messages]`
           on it instead of just `list`?
        3. What's the job of `ToolNode`?
        4. In the conditional edge function, what specific attribute of
           the last message do we check to decide "tool call vs done"?
        5. What's the minimum code change to enable LangSmith tracing?
        6. What's the simplest way to prevent an infinite agent loop?

        If any feel shaky, jump back to the relevant Part.
        """),
        md("""
        ## 9.2 Re-read AIE8 `05`

        Open
        `/Users/roberra/Documents/projects/ai_eng/code/AIE8/05_Our_First_Agent_with_LangGraph/Introduction_to_LangGraph_for_Agents_Assignment_Version.ipynb`.

        Predictions:

        - Tasks 1–2 (deps, env vars) — already done.
        - Task 3 (Tool Belt) — exact same `TavilySearchResults` +
          `ArxivQueryRun` pattern from our Part 2. Question #1 (how does
          the model pick a tool?) — covered in our Part 2.
        - Task 4 (State) — the `AgentState` with `Annotated[list,
          add_messages]` is our Part 4.
        - Task 5 (Graph) — `call_model`, `ToolNode`, `should_continue`,
          `add_conditional_edges`, the back-edge — our Part 5. Question
          #2 (cycle limits) — our Part 8.
        - Breakout Room #2 LangSmith / openevals — our Parts 6 and 7.
          They also wire in `create_llm_as_judge`; we mentioned it but
          didn't run it. If you want to try, swap our `must_mention`
          list for `[must_mention, correctness_evaluator]`.
        - Helpfulness check (Activity #4) — our Part 8.

        The thing we did NOT cover from AIE8 `05`: the final "Patterns of
        GenAI" demo at the bottom. That's just a fun application — three
        question prompts about Context Engineering / Fine-tuning / Agents.
        Run it as a vibe-check once you've worked through the rest.

        You're done.
        """),
    ]


# ============================================================================
# Assemble
# ============================================================================

def build():
    cells = []
    for fn in [part_0, part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8, part_9]:
        cells.extend(fn())

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out = Path(__file__).parent / "02_agents_and_tools.ipynb"
    out.write_text(json.dumps(notebook, indent=1))
    print(f"Wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
