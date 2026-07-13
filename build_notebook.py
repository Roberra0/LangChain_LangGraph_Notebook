"""
Build script for `01_lang_fundamentals.ipynb`.

Run with:   python3 build_notebook.py
Output:     ./01_lang_fundamentals.ipynb

This script is kept as the source-of-truth for the notebook so it's easy to
iterate on. To change a cell, edit this file and re-run.
"""

import json
from pathlib import Path
from textwrap import dedent


# ---------- helpers ----------

def md(source: str) -> dict:
    """A markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    """A code cell."""
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": dedent(source).strip("\n").splitlines(keepends=True),
    }


# ============================================================================
# PART 0 — Setup & Orientation
# ============================================================================

def part_0():
    return [
        md("""
        # LangChain / LCEL / LangGraph — Foundations Notebook

        This notebook exists to take you from *"I built RAG from scratch once"*
        to *"I can read the AIE8 LangChain notebook and every cell makes sense."*

        We will build the same idea — retrieve, then generate — three times:

        1. Once with **plain functions** (Parts 1–3) to understand the building blocks.
        2. Once with **LCEL** (Parts 4–9) — the `|` chain style.
        3. Once with **LangGraph** (Parts 10–13) — the stateful-graph style.

        At each step we will:
        - **Why / Goal** — what problem we're trying to solve
        - **Tension** — why the current approach feels awkward
        - **Mental model** — the new idea, in plain English
        - **Solution** — the smallest working code
        - **Application** — a worked example
        - **Your turn** — a short hands-on exercise
        - **Reflection** — questions to lock the idea in

        ## Heads-up

        - Read every markdown cell. Run every code cell. Do every "Your turn."
        - When something feels familiar from your earlier from-scratch RAG project
          (`/Users/roberra/Documents/projects/RAG/rag_workbook.ipynb`), I'll point
          you there for a refresher. Open it in another tab.
        - Estimated time at a careful pace: ~5 hours total. Suggested split:
          Parts 0–9 in one sitting (~2.5h), then Parts 10–13 in another (~2.5h).
        """),
        md("""
        ## 0.1 Setup

        Install the libraries we'll use (you may already have some). Run this once.
        """),
        code("""
        # Run this once. Safe to re-run; pip will skip what's already installed.
        %pip install -q langchain langchain-core langchain-openai langchain-community langgraph typing_extensions
        """),
        md("""
        ## 0.2 OpenAI key

        We'll use OpenAI for the model and embedding calls (matches your earlier
        RAG project so the API key you already have works).

        Run this cell; if the env var isn't set, it'll prompt you to paste it.
        """),
        code("""
        import os
        import getpass

        if not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

        print("Key loaded:", bool(os.environ.get("OPENAI_API_KEY")))
        """),
        md("""
        ## 0.3 The map (read this carefully)

        Everywhere in this notebook, we are taking a piece of code you already
        wrote by hand and showing the LangChain equivalent. Keep this table in
        the back of your mind:

        | What you built from scratch | LangChain equivalent | Part where we cover it |
        |---|---|---|
        | `EmbeddingModel.embed(text)` | `OpenAIEmbeddings().embed_query(text)` | Part 8 |
        | `VectorDB.build_from_texts(texts)` | `InMemoryVectorStore.from_texts(texts, ...)` | Part 8 |
        | `VectorDB.search_by_text(q, k=3)` | `vectorstore.as_retriever(...).invoke(q)` | Part 8 |
        | `PromptTemplate.render(**kwargs)` | `ChatPromptTemplate.from_messages(...).invoke({...})` | Part 4 |
        | `ChatModel.complete(messages)` | `ChatOpenAI(...).invoke(messages)` | Part 5 |
        | `RetrievalAugmentedQAPipeline` class | A 4-line LCEL chain | Part 9 |
        | (no equivalent — graph-shaped flow) | LangGraph `StateGraph` | Part 11 |

        Two new ideas you didn't build:

        - **Runnable** — a uniform interface (`.invoke()`) every LangChain piece shares.
        - **LCEL** — the `|` operator that wires Runnables together.

        Those two are the entire point of Parts 2 and 3.
        """),
    ]


# ============================================================================
# PART 1 — dict and TypedDict
# ============================================================================

def part_1():
    return [
        md("""
        # Part 1 — `dict` and `TypedDict` (pure Python)

        **Why / Goal:** LangGraph will ask us to define a `State` object using
        something called `TypedDict`. Before we get there, let's make sure we
        agree on what a regular `dict` is and what `TypedDict` adds.

        **Estimated time:** 15 min.
        """),
        md("""
        ## 1.1 Regular `dict` refresher

        A `dict` (dictionary) is Python's way of bundling related pieces of data
        under **named keys**. Think of it as labeled boxes.
        """),
        code("""
        # A dict storing the state of a one-question RAG run
        state = {
            "question": "What is the capital of France?",
            "context": [],            # we'll fill this in later
            "answer": "",             # and this
        }

        print(state)
        print()
        print("question →", state["question"])
        print("context  →", state["context"])
        """),
        md("""
        ## 1.2 The tension with plain dicts

        A plain `dict` will happily let you typo a key. Watch:
        """),
        code("""
        # Set a value with a typo
        state["quesiton"] = "oops, wrong key"

        # Python doesn't complain. Now the dict has BOTH keys: "question" and
        # "quesiton". This kind of bug can be invisible for a long time.
        print(list(state.keys()))
        """),
        md("""
        Nothing in the language told us that `state` was *supposed* to have exactly
        the keys `question`, `context`, `answer`. The `dict` is a free-for-all.

        We'd like a way to write down — once, in one place — "a state dict has
        these three keys, with these three value types." That's what `TypedDict`
        is for.
        """),
        md("""
        ## 1.3 `TypedDict` — same dict, with a written-down shape

        `TypedDict` is just a way to *describe the shape* of a dict. At runtime,
        a `TypedDict` is still a regular dict — Python doesn't crash on a typo
        either. But your editor (VS Code, PyCharm, etc.) and tools like `mypy`
        can warn you when you set the wrong key or the wrong value type.

        Think of it as **documentation that your editor can read**.
        """),
        code("""
        from typing_extensions import TypedDict

        # We declare the shape ONCE, here:
        class State(TypedDict):
            question: str
            context: list
            answer: str

        # We use it like a normal dict. It IS a normal dict at runtime.
        s: State = {
            "question": "What is the capital of France?",
            "context": [],
            "answer": "",
        }

        print(type(s))           # → <class 'dict'>
        print(s["question"])

        # Try typoing the key in your editor — it will underline it.
        # At runtime, though, it still works (no error here):
        s["quesiton"] = "still allowed at runtime"
        print(list(s.keys()))
        """),
        md("""
        Key idea: **`TypedDict` is a `dict`**. The only thing the `class State(...)`
        block adds is a written-down promise about what keys/types belong in it.
        That promise is checked by tools, not by Python itself.

        When LangGraph asks you to define a `State` as a `TypedDict`, it's just
        asking you to write down — in one place — what fields your application
        will pass around.
        """),
        md("""
        ## 1.4 Your turn

        Below is a stub. Define a `TypedDict` called `Order` with three fields:

        - `customer_name: str`
        - `items: list`
        - `total_cents: int`

        Then build one example order as a dict and print it.
        """),
        code("""
        # YOUR TURN — fill this in

        from typing_extensions import TypedDict

        # class Order(TypedDict):
        #     ...

        # example: Order = {
        #     ...
        # }
        # print(example)
        """),
        md("""
        ## 1.5 Reflection

        Answer these in your head before moving on:

        1. If `TypedDict` doesn't actually enforce anything at runtime, what's
           the point of using it?
        2. What's the relationship between a `dict` and a `TypedDict`? (Hint:
           one *is* the other.)

        ➡ Next: we'll leave plain Python behind and meet our first LangChain
        idea — the **Runnable**.
        """),
    ]


# ============================================================================
# PART 2 — What is a Runnable?
# ============================================================================

def part_2():
    return [
        md("""
        # Part 2 — What is a Runnable?

        **Why / Goal:** Everything in LangChain — models, prompt templates,
        retrievers, parsers — is a *Runnable*. If you understand Runnables,
        you understand the shape of every LangChain object. This is the
        single most important concept in the whole notebook.

        **Estimated time:** 25 min.
        """),
        md("""
        ## 2.1 The tension — different shapes everywhere

        In your from-scratch RAG project, every piece of the pipeline had its
        own method name and its own input/output shape. Roughly, in pseudocode:

        ```python
        # Step 1 — embed the question:    method is .embed()
        q_vec = embedding_model.embed(question)            # str → list[float]

        # Step 2 — find similar chunks:   method is .search()
        hits  = vector_db.search(q_vec, top_k=3)           # list[float] → list[(str, float)]

        # Step 3 — fill in the prompt:    method is .render()
        msgs  = prompt_template.render(context=hits, question=question)  # kwargs → list[dict]

        # Step 4 — call the model:        method is .complete()
        text  = chat_model.complete(msgs)                  # list[dict] → str
        ```

        Notice two things:

        1. **Every method is named differently** — `.embed`, `.search`, `.render`,
           `.complete`. You have to remember what each piece is called.
        2. **Every method takes/returns a different shape** — strings, vectors,
           tuples, dicts. So between every step, you write **glue code**: a
           variable assignment that hands the output of one step to the input
           of the next.

        That's the human-written orchestration that holds your pipeline together.
        It works — you wrote it — but it's repetitive. Now imagine swapping one
        component out (say, a different vector DB with a `.query()` method instead
        of `.search()`). You have to chase all the glue.
        """),
        md("""
        ## 2.2 Mental model — what if everything had the same shape?

        LangChain's bet:

        > Force every component to expose the **same method** — `.invoke(input)`
        > — that takes one thing in and returns one thing out. Then we don't
        > have to remember different method names, and we can wire pieces
        > together without thinking.

        That's all a **Runnable** is: an object with a `.invoke()` method.

        - `model.invoke(messages)` → returns the model's response
        - `template.invoke({"name": "Bob"})` → returns a filled-in prompt
        - `retriever.invoke("query string")` → returns a list of documents
        - `parser.invoke(message)` → returns the parsed value

        Same shape everywhere. That uniformity is the foundation that makes the
        `|` operator (Part 3) possible.
        """),
        md("""
        ## 2.3 Quick Python primer: `lambda`

        Before we see our first Runnable, one Python-language refresher.

        A `lambda` is a small **anonymous function** written in one line. These
        two snippets do exactly the same thing:

        ```python
        # Long form
        def add_one(x):
            return x + 1

        # Short form (lambda)
        add_one = lambda x: x + 1
        ```

        Both create a function that takes `x` and returns `x + 1`. The lambda is
        just shorter. You'll see lambdas used as one-off little functions when
        we don't want to bother giving them a name.
        """),
        code("""
        # Verify both forms are equivalent
        def add_one_def(x):
            return x + 1

        add_one_lambda = lambda x: x + 1

        print(add_one_def(5))
        print(add_one_lambda(5))
        """),
        md("""
        ## 2.4 The solution — `RunnableLambda`

        `RunnableLambda` is a LangChain wrapper. You hand it any plain Python
        function (or lambda), and it gives that function a `.invoke()` method.
        So `RunnableLambda` is the lightest possible way to make something a
        Runnable.
        """),
        code("""
        from langchain_core.runnables import RunnableLambda

        # Make a Runnable that uppercases its input
        upper = RunnableLambda(lambda x: x.upper())

        # Use the standard Runnable interface: .invoke()
        print(upper.invoke("hello, langchain"))
        """),
        md("""
        ## 2.5 Application — wrap a named function

        A `RunnableLambda` doesn't care if you give it a `lambda` or a `def`-style
        function. Both work the same. Use a `def` when the logic is more than
        one line.
        """),
        code("""
        def first_sentence(text: str) -> str:
            # Returns everything up to and including the first period.
            i = text.find(".")
            if i == -1:
                return text
            return text[: i + 1]

        first_sent_runnable = RunnableLambda(first_sentence)

        sample = "LangChain is a framework. It standardizes interfaces. It is opinionated."
        print(first_sent_runnable.invoke(sample))
        """),
        md("""
        Important callback: notice that `first_sent_runnable` and `upper` from
        the previous cell are **the same shape** from the outside — both have
        `.invoke()`, both take one string, both return one string. That sameness
        is the whole point. In Part 3 we'll use it to chain them together.
        """),
        md("""
        ## 2.6 Your turn

        Write a function `count_words(text)` that returns the number of words
        in `text` (use `len(text.split())`). Wrap it in a `RunnableLambda` and
        call `.invoke()` on it with the string `"the quick brown fox"`. You
        should get `4`.
        """),
        code("""
        # YOUR TURN

        # def count_words(text):
        #     ...
        #
        # word_counter = RunnableLambda(count_words)
        # print(word_counter.invoke("the quick brown fox"))
        """),
        md("""
        ## 2.7 Reflection

        1. In one sentence, what does it mean for something to "be a Runnable"?
        2. Why is `RunnableLambda` useful even if all it does is wrap a function
           you already have?

        ➡ Next: now that everything has the same shape, we can compose pieces
        together with a single operator.
        """),
    ]


# ============================================================================
# PART 3 — LCEL: composing with |
# ============================================================================

def part_3():
    return [
        md("""
        # Part 3 — LCEL: Composing Runnables with `|`

        **Why / Goal:** Even with uniform `.invoke()` methods, calling steps
        in order by hand is still annoying. LCEL — LangChain Expression
        Language — is the `|` operator that lets us write a whole pipeline
        as one expression.

        **Estimated time:** 25 min.
        """),
        md("""
        ## 3.1 The tension — verbose chaining

        Suppose we have three Runnables and want to apply them in order. The
        manual way looks like this:
        """),
        code("""
        from langchain_core.runnables import RunnableLambda

        step1 = RunnableLambda(lambda s: s.lower())            # lowercase
        step2 = RunnableLambda(lambda s: s.replace(",", ""))   # strip commas
        step3 = RunnableLambda(lambda s: len(s.split()))       # word count

        # Verbose: do them one at a time
        x = "Hello, LangChain, this is verbose"
        a = step1.invoke(x)
        b = step2.invoke(a)
        c = step3.invoke(b)
        print(c)
        """),
        md("""
        That works, but it's full of "take the output of the previous step and
        hand it to the next step" boilerplate. Three variable names, three
        manual passes.
        """),
        md("""
        ## 3.2 Mental model — what `|` does

        Normally, `|` in Python (between non-numeric objects) doesn't have a
        built-in meaning. But Python lets each class **define what `|` means
        for its own instances** by writing a special method called `__or__`.

        LangChain's `Runnable` class did exactly that. They wrote a definition
        that says:

        > "When someone writes `a | b` where both `a` and `b` are Runnables,
        > build me a **new Runnable** that runs `a` first and pipes its output
        > into `b`."

        So `a | b` doesn't *do* anything by itself — it just builds a new
        Runnable. The actual work happens when you call `.invoke()` on the
        new combined Runnable.

        Picture it:

        ```
            a | b | c     becomes a single Runnable that, when invoked, does:

            input ──→ a.invoke() ──→ b.invoke() ──→ c.invoke() ──→ output
        ```
        """),
        code("""
        # The | version of the same pipeline
        pipeline = step1 | step2 | step3

        # Same input, one .invoke()
        print(pipeline.invoke("Hello, LangChain, this is verbose"))
        """),
        md("""
        ## 3.3 Proving they're equivalent

        Just to make sure the `|` version isn't doing anything magic, let's
        show the manual and chained versions produce the same answer.
        """),
        code("""
        sample = "Hello, LangChain, this is verbose"

        manual  = step3.invoke(step2.invoke(step1.invoke(sample)))
        chained = pipeline.invoke(sample)

        print("manual :", manual)
        print("chained:", chained)
        print("equal? ", manual == chained)
        """),
        md("""
        ## 3.4 Application — three Runnables, one expression

        A second example so the pattern sticks. We'll clean and analyse a
        sentence in three steps.
        """),
        code("""
        strip_spaces  = RunnableLambda(lambda s: s.strip())
        to_words      = RunnableLambda(lambda s: s.split())
        count         = RunnableLambda(lambda words: {"n_words": len(words), "first": words[0] if words else None})

        analyse = strip_spaces | to_words | count
        print(analyse.invoke("   the quick brown fox    "))
        """),
        md("""
        Notice we just produced a dict at the end. Runnables don't care about
        types — whatever one returns is what the next receives. The contract
        is *one in, one out*, no `.invoke(a, b, c)` with multiple inputs.
        """),
        md("""
        ## 3.5 Your turn

        Build a 4-step chain that, given a sentence:

        1. Lowercases it
        2. Removes the substring `"the "`
        3. Splits it into a list of words
        4. Returns the length of that list

        Invoke it on `"The cat sat on the mat"`. You should get `4`.
        """),
        code("""
        # YOUR TURN

        # s1 = RunnableLambda(lambda s: ...)
        # s2 = RunnableLambda(lambda s: ...)
        # s3 = RunnableLambda(lambda s: ...)
        # s4 = RunnableLambda(lambda words: ...)

        # chain = s1 | s2 | s3 | s4
        # print(chain.invoke("The cat sat on the mat"))
        """),
        md("""
        ## 3.6 Reflection

        1. When you write `a | b | c`, has anything been computed yet?
        2. What does `.invoke()` on the chained Runnable actually do?
        3. Imagine you wanted to insert a new step between `b` and `c`.
           In the manual version, what would you change? In the `|` version?

        ➡ Next: every example so far has used `RunnableLambda` (our own
        functions). Time to meet real LangChain components — prompt templates.
        """),
    ]


# ============================================================================
# PART 4 — Prompt templates
# ============================================================================

def part_4():
    return [
        md("""
        # Part 4 — Prompt Templates as Runnables

        **Why / Goal:** When we call an LLM, we usually want to slot some
        variables (the user's question, retrieved context, a system role)
        into a template string. LangChain's `ChatPromptTemplate` does this
        and is itself a Runnable, so it composes with `|`.

        **Estimated time:** 20 min.
        """),
        md("""
        ## 4.1 What's a "prompt template" anyway?

        A prompt template is just a string with named placeholders that get
        filled in at call time. In pure Python you can do it like this:
        """),
        code("""
        template = "Tell me about {topic} in one sentence."
        filled = template.format(topic="black holes")
        print(filled)
        """),
        md("""
        > 🔄 Refresher: your old project had a `PromptTemplate.render(**kwargs)`
        > method that did the same job — substitute named placeholders. If this
        > feels fuzzy, peek at `aimakerspace/utils/prompts.py` (or wherever your
        > `PromptTemplate` lives) for a moment, then come back.
        """),
        md("""
        ## 4.2 `ChatPromptTemplate` — same idea, but for chat messages

        OpenAI-style chat models don't take one big string; they take a list of
        **messages**, each with a role (`system`, `human`/`user`, `assistant`).
        `ChatPromptTemplate.from_messages(...)` lets you build such a list
        with placeholders in the message text.
        """),
        code("""
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a {expertise} expert. Be concise."),
            ("human",  "Question: {question}"),
        ])

        # A ChatPromptTemplate is a Runnable. Call .invoke() with a dict whose
        # keys match the placeholders.
        prompt_value = prompt.invoke({"expertise": "astronomy", "question": "What is a black hole?"})

        print(type(prompt_value))
        print()
        print(prompt_value)
        """),
        md("""
        The thing that came back is a `ChatPromptValue` object. You usually
        won't print one directly; you'll pipe it straight into a chat model
        (next Part). For now, just know:

        - **Input** to a `ChatPromptTemplate.invoke(...)`: a `dict` of
          placeholder → value.
        - **Output**: a `ChatPromptValue` holding a list of messages ready
          for an LLM.
        """),
        md("""
        ## 4.3 Application — the RAG-shaped template we'll reuse later

        We'll need a template that accepts `context` and `question`. This is
        the same pattern you used in your old RAG pipeline, just rewritten in
        LangChain's vocabulary.
        """),
        code("""
        rag_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Answer the user's question using ONLY the provided context. "
             "If the answer is not in the context, say 'I don't know.'"),
            ("human",
             "Context:\\n{context}\\n\\nQuestion: {question}"),
        ])

        sample = rag_prompt.invoke({
            "context":  "Maya is a librarian. She works at the Old Town Library.",
            "question": "Where does Maya work?",
        })

        for msg in sample.to_messages():
            print(f"[{msg.type}] {msg.content}")
            print("---")
        """),
        md("""
        ## 4.4 Your turn

        Build a `ChatPromptTemplate` with two placeholders: `tone` and
        `request`. The system message should say
        `"Respond in a {tone} tone."` and the human message should be just
        `"{request}"`. Invoke it with `tone="friendly"` and
        `request="Summarize photosynthesis."` Print the messages.
        """),
        code("""
        # YOUR TURN

        # my_prompt = ChatPromptTemplate.from_messages([
        #     ("system", ...),
        #     ("human",  ...),
        # ])
        # result = my_prompt.invoke({...})
        # for msg in result.to_messages():
        #     print(f"[{msg.type}] {msg.content}")
        """),
        md("""
        ## 4.5 Reflection

        1. What kind of object does `ChatPromptTemplate.invoke()` return, and
           what's inside it?
        2. Why does the template need a `dict` as input rather than positional
           arguments?

        ➡ Next: the chat model itself, also a Runnable. We'll finally chain
        a template into a model.
        """),
    ]


# ============================================================================
# PART 5 — Chat models
# ============================================================================

def part_5():
    return [
        md("""
        # Part 5 — Chat Models as Runnables

        **Why / Goal:** The chat model is the last big piece. In LangChain it
        looks like every other Runnable: build it, call `.invoke()`, get an
        answer. This means it can sit at the end of a `|` chain.

        **Estimated time:** 25 min.
        """),
        md("""
        ## 5.1 Build a chat model and `.invoke()` it once

        `ChatOpenAI(model="gpt-4.1-mini")` builds the model. Calling `.invoke()`
        sends one request and returns an **`AIMessage`** — an object holding
        the response text and some metadata.

        > 🔄 Refresher: your old `ChatModel.complete(messages, raw=True)` returned
        > something similar. `raw=False` would dig out the text. We'll see both
        > here.
        """),
        code("""
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

        ai_message = model.invoke("In one sentence, what is a black hole?")
        print(type(ai_message))
        print()
        print(ai_message)
        """),
        md("""
        The interesting attribute is `.content` — the actual text.
        """),
        code("""
        print(ai_message.content)
        """),
        md("""
        ## 5.2 Our first real chain — `prompt | model`

        Now we can hook the template from Part 4 directly into the model.
        Both are Runnables, so the `|` operator works.
        """),
        code("""
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a {expertise} expert. Be concise."),
            ("human",  "Question: {question}"),
        ])

        chain = prompt | model

        result = chain.invoke({"expertise": "astronomy", "question": "What is a black hole?"})
        print(type(result))                 # → AIMessage
        print(result.content)
        """),
        md("""
        Walk through what just happened:

        1. `chain.invoke({...})` — dict goes in
        2. `prompt` receives the dict, returns a `ChatPromptValue`
        3. The `|` hands that value to `model.invoke(...)`
        4. `model` returns an `AIMessage`
        5. The final step's output is what you get back

        Same `.invoke()` interface from end to end. No glue code.
        """),
        md("""
        ## 5.3 Streaming (briefly)

        `.invoke()` waits for the whole answer. `.stream()` yields pieces as
        they arrive — useful for a chat UI. We won't use it again here, but
        you should know it exists; the AIE8 notebook mentions it.
        """),
        code("""
        for chunk in chain.stream({"expertise": "biology", "question": "What is photosynthesis?"}):
            # chunk is also an AIMessage (a partial one). We print its content piece by piece.
            print(chunk.content, end="", flush=True)
        print()
        """),
        md("""
        ## 5.4 Your turn

        Build a chain `prompt | model` where the prompt takes one placeholder
        `topic` and asks the model to "Explain `{topic}` to a 10-year-old in
        two sentences." Invoke it with `topic="neural networks"` and print
        the `.content`.
        """),
        code("""
        # YOUR TURN

        # my_prompt = ChatPromptTemplate.from_messages([
        #     ("human", "..."),
        # ])
        # my_chain = my_prompt | model
        # result = my_chain.invoke({...})
        # print(result.content)
        """),
        md("""
        ## 5.5 Reflection

        1. What's the type of the value returned by `model.invoke(...)`?
        2. In a chain `prompt | model`, who feeds what to whom?
        3. If you wanted to just get a plain string at the end instead of an
           `AIMessage`, what extra step would you add? (We'll find out next.)
        """),
    ]


# ============================================================================
# PART 6 — Output parsers
# ============================================================================

def part_6():
    return [
        md("""
        # Part 6 — Output Parsers

        **Why / Goal:** Most of the time you just want the model's reply as
        a plain string, not an `AIMessage` object. `StrOutputParser` is a
        Runnable that does exactly that — turns `AIMessage → str`. Add it
        to the end of any chain and you get clean text.

        **Estimated time:** 15 min.
        """),
        md("""
        ## 6.1 The smallest parser

        `StrOutputParser().invoke(ai_message)` returns `ai_message.content`.
        That's it. So you can think of it as "pull the `.content` out."
        """),
        code("""
        from langchain_core.output_parsers import StrOutputParser

        parser = StrOutputParser()

        # Pretend we have an AIMessage from earlier
        from langchain_core.messages import AIMessage
        fake = AIMessage(content="hello there")

        print(parser.invoke(fake))   # → "hello there"
        """),
        md("""
        ## 6.2 Application — full three-step chain

        This is the classic LCEL chain shape:
        `prompt | model | StrOutputParser()`.
        """),
        code("""
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate

        model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a {expertise} expert. Be concise."),
            ("human",  "Question: {question}"),
        ])

        chain = prompt | model | StrOutputParser()

        text = chain.invoke({"expertise": "history", "question": "Who built the pyramids of Giza?"})
        print(type(text))
        print(text)
        """),
        md("""
        Look at the AIE8 notebook again — they wrote almost exactly this:

        ```python
        generator_chain = chat_prompt | ollama_chat_model | StrOutputParser()
        ```

        Same pattern. Same three pieces. The only difference is the model
        (Ollama instead of OpenAI). That's it. That's the "LCEL" they keep
        mentioning.
        """),
        md("""
        ## 6.3 Other parsers exist

        `StrOutputParser` is the simplest. There are parsers that pull JSON,
        Pydantic objects, lists, etc. out of model responses. You'll meet
        them as needed; the mental model — "parser turns the model's output
        into the shape I want" — is the same.
        """),
        md("""
        ## 6.4 Your turn

        Extend the chain to four steps. After the parser, add one of your
        own `RunnableLambda` steps that uppercases the text. Then invoke it
        with `expertise="cooking"`, `question="How do you boil water?"` and
        print the result. It should print an ALL-CAPS string.
        """),
        code("""
        # YOUR TURN

        # from langchain_core.runnables import RunnableLambda
        # upper = RunnableLambda(lambda s: s.upper())
        # four_step = prompt | model | StrOutputParser() | upper
        # print(four_step.invoke({"expertise": "cooking", "question": "How do you boil water?"}))
        """),
        md("""
        ## 6.5 Reflection

        1. What does `StrOutputParser` actually do, in one sentence?
        2. Could you write your own version as a `RunnableLambda`? What would
           the lambda look like?

        ➡ Next: we need to send TWO things into the prompt at once — context
        and question. A single `|` can only pass one value forward. We need
        a new tool: `RunnableParallel`.
        """),
    ]


# ============================================================================
# PART 7 — RunnableParallel and RunnablePassthrough
# ============================================================================

def part_7():
    return [
        md("""
        # Part 7 — Branching Inputs: `RunnableParallel` and `RunnablePassthrough`

        **Why / Goal:** RAG needs to send the prompt **two** things — the
        retrieved context and the original question. But each `|` step only
        passes one value forward. We need a way to compute multiple values
        from the same input and bundle them into a dict for the next step.

        **Estimated time:** 35 min. This is the section that usually unlocks
        LCEL-RAG.
        """),
        md("""
        ## 7.1 The tension — one value in, one value out

        Look at the chain we built in Part 6:

        ```
        prompt | model | parser

        {"expertise": "...", "question": "..."}  →  AIMessage  →  str
        ```

        Each step takes one value, returns one value. Now picture RAG:

        ```
        question (str) ──→ ???  ──→ {"context": ..., "question": ...} ──→ prompt | model | parser
        ```

        We start with a question string. We need to *both* keep the question
        AND go fetch some context. Then feed both into the prompt. How?
        """),
        md("""
        ## 7.2 Mental model — a dict at the start of a chain

        LangChain lets us write a **dict literal as a Runnable**. When the
        chain runs, each value in the dict is called with the same input, and
        the results are bundled back into a dict:

        ```python
        {"context": context_runnable, "question": question_runnable} | next_step
        ```

        - input flows in
        - `context_runnable.invoke(input)` runs
        - `question_runnable.invoke(input)` runs
        - results are merged: `{"context": ..., "question": ...}`
        - that dict is passed to `next_step`

        Internally LangChain wraps that dict in something called a
        `RunnableParallel`. You'll often see it written explicitly:

        ```python
        from langchain_core.runnables import RunnableParallel
        RunnableParallel({"context": ..., "question": ...})
        ```

        For our purposes, a plain dict in a chain works the same way.
        """),
        md("""
        ## 7.3 The other piece — `RunnablePassthrough`

        For the question, we don't want to transform it — we just want to
        pass it through unchanged. `RunnablePassthrough` is a Runnable
        whose `.invoke(x)` returns `x`. It's a no-op, useful for "keep
        this value alive into the next step."
        """),
        code("""
        from langchain_core.runnables import RunnablePassthrough

        passthrough = RunnablePassthrough()
        print(passthrough.invoke("hello"))   # → "hello"
        """),
        md("""
        ## 7.4 Solution — fan out, then fan back in

        Let's build a toy version with no LLM, just `RunnableLambda` and
        `RunnablePassthrough`, so the data flow is crystal clear.

        Given an input string, we'll produce a dict with three views of it:
        the original, the uppercase version, and the word count.
        """),
        code("""
        from langchain_core.runnables import RunnableLambda, RunnablePassthrough

        chain = {
            "original": RunnablePassthrough(),
            "upper":    RunnableLambda(lambda s: s.upper()),
            "n_words":  RunnableLambda(lambda s: len(s.split())),
        }

        # Notice we haven't piped this into anything yet.
        # The dict itself is already a Runnable.
        print(type(chain))
        print(chain.invoke("hello LCEL world"))
        """),
        md("""
        See what happened? One input string, three derived values, bundled
        into a dict. Each value was computed from the **same input**.

        Now we can pipe the dict into a next step — for example a prompt
        template — that expects exactly those keys.
        """),
        md("""
        ## 7.5 Application — a fake "retriever" plugged into a prompt

        We'll write a `RunnableLambda` that pretends to be a retriever and
        wire it into a real prompt + model + parser chain. The actual
        retriever comes in Part 8.
        """),
        code("""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

        # Pretend retriever: ignores the question, returns hardcoded context.
        fake_retriever = RunnableLambda(lambda q: "Maya is a librarian at the Old Town Library.")

        rag_prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer ONLY from the context. If unknown, say 'I don't know.'"),
            ("human",  "Context:\\n{context}\\n\\nQuestion: {question}"),
        ])

        # Fan out: build the dict the prompt needs.
        # Fan back in: pipe that dict into prompt | model | parser.
        rag_chain = (
            {"context": fake_retriever, "question": RunnablePassthrough()}
            | rag_prompt
            | model
            | StrOutputParser()
        )

        print(rag_chain.invoke("Where does Maya work?"))
        """),
        md("""
        That's the whole shape of LCEL RAG. The only thing missing is a
        *real* retriever instead of the fake one. We build that next.
        """),
        md("""
        ## 7.6 Your turn

        Build a small `RunnableParallel`-style dict (no LLM) that takes a
        sentence and returns:

        - `"first_word"` — the first word
        - `"last_word"` — the last word
        - `"original"`  — the unchanged sentence

        Invoke it with `"the quick brown fox"`.
        """),
        code("""
        # YOUR TURN

        # my_chain = {
        #     "first_word": RunnableLambda(lambda s: ...),
        #     "last_word":  RunnableLambda(lambda s: ...),
        #     "original":   RunnablePassthrough(),
        # }
        # print(my_chain.invoke("the quick brown fox"))
        """),
        md("""
        ## 7.7 Reflection

        1. In your own words, what does a dict in an LCEL chain mean?
        2. Why does `RunnablePassthrough` exist if it doesn't do anything?
        3. Look at the `rag_chain` cell above. Which step *receives* the dict
           `{"context": ..., "question": ...}` and what does it do with it?

        ➡ Next: replace the fake retriever with a real one backed by embeddings
        and a vector store.
        """),
    ]


# ============================================================================
# PART 8 — Embeddings, vector store, retriever
# ============================================================================

def part_8():
    return [
        md("""
        # Part 8 — Embeddings, Vector Store, Retriever (LangChain Edition)

        **Why / Goal:** Replace the fake retriever with a real one. This is
        a direct, one-to-one rewrite of the `VectorDB` you built by hand,
        using LangChain's standard interfaces.

        **Estimated time:** 30 min.
        """),
        md("""
        > 🔄 Refresher nudge:
        >
        > The next cells assume you remember roughly:
        > - what an **embedding** is (turning text into a numeric vector so
        >   we can measure similarity between pieces of text),
        > - what a **vector store** does (stores those vectors so we can
        >   quickly find the nearest ones to a query).
        >
        > If either feels hazy, open
        > `/Users/roberra/Documents/projects/RAG/rag_workbook.ipynb` and
        > re-skim the *Embeddings and Vectors* and *Semantic Similarity*
        > sections — five minutes, then come back. We're not going to re-derive
        > the math here; we're just learning new names for things you've
        > already done.
        """),
        md("""
        ## 8.1 The mapping (memorize this)

        | Your from-scratch class | LangChain class | What it does |
        |---|---|---|
        | `EmbeddingModel` | `OpenAIEmbeddings` | text → vector |
        | `VectorDB`       | `InMemoryVectorStore` | stores vectors, finds nearest |
        | `VectorDB.search_by_text(q, k=3)` | `vectorstore.as_retriever(...).invoke(q)` | query → list of docs |

        That last row is the key one. A **retriever** is a Runnable whose
        `.invoke(query_string)` returns a list of `Document` objects.
        """),
        md("""
        ## 8.2 Build it

        First, the toy corpus — ten hand-coded facts about a fictional setting.
        Picking content you can mentally verify (rather than 64 pages of an
        academic paper) makes it obvious whether retrieval is working.
        """),
        code("""
        facts = [
            "Maya is the head librarian at the Old Town Library.",
            "The Old Town Library was founded in 1897.",
            "Maya's favourite book is 'The Wind in the Willows'.",
            "The library has a small garden in the back where children read in summer.",
            "On Wednesdays, Maya hosts a poetry circle at 7pm.",
            "The library closes at 8pm on weekdays and 5pm on weekends.",
            "Maya bikes to work every day along the canal path.",
            "The library has a black cat named Inkwell who sleeps on the front desk.",
            "Annual library membership costs $12 for adults and is free for children.",
            "The library's most prized possession is a first-edition copy of 'Moby Dick'.",
        ]
        print(f"{len(facts)} facts loaded.")
        """),
        code("""
        from langchain_openai import OpenAIEmbeddings
        from langchain_core.vectorstores import InMemoryVectorStore

        # 1) Embedding model. Maps to your old EmbeddingModel.
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        # 2) Vector store, built from our list of strings.
        #    Maps to your old VectorDB.build_from_texts(...).
        vectorstore = InMemoryVectorStore.from_texts(facts, embedding=embeddings)

        # 3) Retriever. Wraps the store with the standard .invoke() interface.
        #    Maps to your old VectorDB.search_by_text(q, k=3).
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        print("Retriever ready.")
        """),
        md("""
        ## 8.3 What does the retriever give us back?

        `.invoke(query)` returns a list of **`Document`** objects. A
        `Document` has two attributes:

        - `.page_content` — the chunk text (a `str`)
        - `.metadata` — a `dict` with provenance (source filename, page
          number, anything else you attach). For our toy corpus it'll be
          mostly empty.
        """),
        code("""
        docs = retriever.invoke("Where does Maya work?")

        print(f"Got back {len(docs)} documents.\\n")
        for i, d in enumerate(docs, 1):
            print(f"--- doc {i} ---")
            print("content :", d.page_content)
            print("metadata:", d.metadata)
        """),
        md("""
        Notice the retriever is itself a Runnable: `retriever.invoke(query)`.
        Same interface as everything else. That uniformity is why we can drop
        it into an LCEL chain in the next Part.
        """),
        md("""
        ## 8.4 Your turn

        Add three more facts about Maya (or the library) to the `facts`
        list, rebuild the vector store and retriever, then query for
        something only those new facts can answer. Print the docs.
        """),
        code("""
        # YOUR TURN

        # extra_facts = [
        #     ...,
        #     ...,
        #     ...,
        # ]
        # full_facts = facts + extra_facts
        # vectorstore = InMemoryVectorStore.from_texts(full_facts, embedding=embeddings)
        # retriever   = vectorstore.as_retriever(search_kwargs={"k": 3})
        # for d in retriever.invoke("YOUR QUERY HERE"):
        #     print(d.page_content)
        """),
        md("""
        ## 8.5 Reflection

        1. What's in a `Document`?
        2. What's the difference between the *vector store* and the *retriever*?
           Why do we wrap one in the other?
        3. Note: the AIE8 notebook uses Qdrant; we used `InMemoryVectorStore`.
           Why doesn't it matter for understanding the chain?

        ➡ Next: plug this real retriever in where the fake one was. The full
        LCEL RAG chain in four lines.
        """),
    ]


# ============================================================================
# PART 9 — Full LCEL RAG chain
# ============================================================================

def part_9():
    return [
        md("""
        # Part 9 — Full LCEL RAG Chain (the payoff)

        **Why / Goal:** This is the moment the whole previous 8 Parts pay off.
        Watch your old `RetrievalAugmentedQAPipeline` class collapse into
        four lines.

        **Estimated time:** 25 min.
        """),
        md("""
        ## 9.1 Assemble

        We have all the pieces:

        - `retriever` (Part 8) — `str → list[Document]`
        - `rag_prompt` (Part 4) — `dict → ChatPromptValue`
        - `model` (Part 5) — `ChatPromptValue → AIMessage`
        - `StrOutputParser` (Part 6) — `AIMessage → str`
        - `RunnableParallel` + `RunnablePassthrough` (Part 7) — fan out

        Glue them together with `|`.
        """),
        code("""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnablePassthrough
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from langchain_core.vectorstores import InMemoryVectorStore

        # 1) Data + retriever
        facts = [
            "Maya is the head librarian at the Old Town Library.",
            "The Old Town Library was founded in 1897.",
            "Maya's favourite book is 'The Wind in the Willows'.",
            "The library has a small garden in the back where children read in summer.",
            "On Wednesdays, Maya hosts a poetry circle at 7pm.",
            "The library closes at 8pm on weekdays and 5pm on weekends.",
            "Maya bikes to work every day along the canal path.",
            "The library has a black cat named Inkwell who sleeps on the front desk.",
            "Annual library membership costs $12 for adults and is free for children.",
            "The library's most prized possession is a first-edition copy of 'Moby Dick'.",
        ]
        embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = InMemoryVectorStore.from_texts(facts, embedding=embeddings)
        retriever   = vectorstore.as_retriever(search_kwargs={"k": 3})

        # 2) Prompt
        rag_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Answer ONLY from the context. If the answer is not in the context, "
             "say 'I don't know.'"),
            ("human",
             "Context:\\n{context}\\n\\nQuestion: {question}"),
        ])

        # 3) Model + parser
        model  = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        parser = StrOutputParser()

        # 4) The whole RAG pipeline — four lines.
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | rag_prompt
            | model
            | parser
        )

        print(rag_chain.invoke("Where does Maya work?"))
        """),
        code("""
        # Try a few more
        for q in [
            "What's the cat's name?",
            "When does the library close on Sundays?",
            "Who is the president of the United States?",
        ]:
            print("Q:", q)
            print("A:", rag_chain.invoke(q))
            print()
        """),
        md("""
        ## 9.2 Side-by-side with your old code

        Your old `RetrievalAugmentedQAPipeline.run_pipeline` method does
        roughly this (paraphrased):

        ```python
        def run_pipeline(self, user_query: str, k: int = 4, **kw) -> dict:
            context_list = self.vector_db_retriever.search_by_text(user_query, k=k)
            context_prompt = ""
            for i, (context, score) in enumerate(context_list, 1):
                context_prompt += f"[Source {i}]: {context}\\n\\n"
            system_msg = rag_system_prompt.create_message(...)
            user_msg   = rag_user_prompt.create_message(
                user_query=user_query,
                context=context_prompt.strip(),
                ...,
            )
            return {"response": self.llm.run([system_msg, user_msg]), ...}
        ```

        Now look at our LCEL version:

        ```python
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | rag_prompt
            | model
            | parser
        )
        ```

        Same six conceptual steps:

        | Step | Your old class | LCEL chain |
        |---|---|---|
        | get context | `vector_db.search_by_text(...)` | `retriever` (in the dict) |
        | keep question | argument `user_query` | `RunnablePassthrough()` (in the dict) |
        | format prompt | `rag_user_prompt.create_message(...)` | `rag_prompt` (after `\\|`) |
        | call LLM | `self.llm.run([...])` | `model` |
        | get plain text | `chat_openai.run(..., text_only=True)` | `parser` |

        The orchestrator class disappears. There's nothing to glue because every
        piece exposes `.invoke()`, and `|` does the wiring.
        """),
        md("""
        ## 9.3 Reflection — the moment to stop and breathe

        1. Trace through `rag_chain.invoke("Who is Inkwell?")` step by step.
           What value does each part of the chain receive and return?
        2. What did your `RetrievalAugmentedQAPipeline.__init__` parameters
           (`response_style`, `include_scores`) buy you? Could you reproduce
           them in this LCEL chain? (Hint: a `RunnableLambda` or a partial
           on the prompt.)
        3. What's the shortest description of LCEL you'd give a friend now?

        ➡ Next: LCEL is great for straight-line chains. But the moment the
        flow needs to **branch** or **loop**, `|` starts to crack. That's
        why LangGraph exists.
        """),
    ]


# ============================================================================
# PART 10 — Where LCEL breaks down
# ============================================================================

def part_10():
    return [
        md("""
        # Part 10 — Where LCEL Breaks Down

        **Why / Goal:** Understand the *limitation* that motivates LangGraph
        before learning LangGraph itself. If you don't feel the pain LCEL
        causes, the graph will look like extra ceremony.

        **Estimated time:** 15 min. Mostly reading.
        """),
        md("""
        ## 10.1 Two scenarios LCEL doesn't handle well

        **Scenario A — branching.** Suppose we want different behaviour
        depending on whether the retriever found anything useful:

        - If `len(context) == 0`, skip the model entirely and just answer
          `"I don't know."`
        - Otherwise, run the model.

        We could do this with `RunnableBranch`, but it gets awkward fast.

        **Scenario B — looping (cycles).** Suppose we want a self-improving
        flow:

        1. Retrieve, generate answer.
        2. A second LLM checks the answer.
        3. If the answer is bad, rewrite the query and go back to step 1.

        This is a **cycle**: we come back to the retrieve step from later in
        the flow. LCEL's `|` is a one-way arrow. You can't draw it with `|`.
        """),
        md("""
        ## 10.2 The shape of the problem

        LCEL chains are great when the flow is:

        ```
        A → B → C → D
        ```

        They struggle when the flow is:

        ```
                ┌──────────────────┐
                │                  │
                ▼                  │
        A ──→ B ──→ C ──→ (good?) ─┘  (if no, loop back to B with a rewritten input)
                          │
                          └──→ D
        ```

        Two things make that diagram hard for `|`:

        1. **Branches** — at `(good?)` we need to send the flow to one of
           two places.
        2. **Cycles** — the `no` arrow goes *backwards* in the diagram.

        For diagrams like that, we want to draw **nodes and edges** directly,
        not chain them with `|`. That's what LangGraph gives us.
        """),
        md("""
        ## 10.3 Reflection

        1. Could you handle Scenario A by adding a `RunnableLambda` early
           in the chain that decides whether to bother running the model?
           What would the function need access to?
        2. What about Scenario B? Why is the loop the hard part?

        ➡ Next: meet `StateGraph` — the LangGraph equivalent of an LCEL
        chain, but with branching and (eventually) cycles available.
        """),
    ]


# ============================================================================
# PART 11 — LangGraph fundamentals
# ============================================================================

def part_11():
    return [
        md("""
        # Part 11 — LangGraph Fundamentals

        **Why / Goal:** Build the smallest possible LangGraph — two nodes
        (retrieve, generate) connected START → retrieve → generate → END —
        that mirrors the AIE8 notebook's graph exactly. Once this is in your
        fingers, the AIE8 notebook will read like a slightly bigger version
        of the same thing.

        **Estimated time:** 40 min. Take your time on the State and node
        sections; they're the load-bearing intuitions.
        """),
        md("""
        ## 11.1 The vocabulary

        - **State** — a `TypedDict` describing the data your graph passes
          between steps. (Yes, the Part 1 `TypedDict` was a setup for this.)
        - **Node** — a function `node(state) → partial_state_update`. It
          reads the current state and returns a **dict containing only the
          keys it's changing**. The framework merges that dict back into
          the shared state.
        - **Edge** — a rule that says "after node X runs, go to node Y."
        - **`START`, `END`** — two special sentinels marking the entry and
          exit of the graph.
        - **`StateGraph`** — the builder you use to register nodes and edges.
        - **`graph.compile()`** — turns the builder into a runnable graph
          (yes, it's itself a Runnable, with `.invoke()`).
        """),
        md("""
        ## 11.2 Define the State

        We'll use the same shape as the AIE8 notebook:
        """),
        code("""
        from typing_extensions import TypedDict
        from langchain_core.documents import Document

        class State(TypedDict):
            question: str
            context:  list   # will hold list[Document]
            answer:   str
        """),
        md("""
        ## 11.3 Define the nodes

        Each node takes the full `State` and returns a dict containing **only
        the keys it's changing**. Not the whole state — just the diff.

        That convention exists because if every node returned the whole state,
        you'd have to remember to copy the unchanged keys forward every time.
        Returning just the diff means each node only thinks about its own job.
        """),
        code("""
        # We'll reuse the retriever from Part 8. Re-creating here so this
        # Part stands alone if you skip cells around.

        from langchain_openai import OpenAIEmbeddings, ChatOpenAI
        from langchain_core.vectorstores import InMemoryVectorStore
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        facts = [
            "Maya is the head librarian at the Old Town Library.",
            "The Old Town Library was founded in 1897.",
            "Maya's favourite book is 'The Wind in the Willows'.",
            "The library has a small garden in the back where children read in summer.",
            "On Wednesdays, Maya hosts a poetry circle at 7pm.",
            "The library closes at 8pm on weekdays and 5pm on weekends.",
            "Maya bikes to work every day along the canal path.",
            "The library has a black cat named Inkwell who sleeps on the front desk.",
            "Annual library membership costs $12 for adults and is free for children.",
            "The library's most prized possession is a first-edition copy of 'Moby Dick'.",
        ]
        embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = InMemoryVectorStore.from_texts(facts, embedding=embeddings)
        retriever   = vectorstore.as_retriever(search_kwargs={"k": 3})

        rag_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Answer ONLY from the context. If the answer is not in the context, "
             "say 'I don't know.'"),
            ("human",
             "Context:\\n{context}\\n\\nQuestion: {question}"),
        ])
        model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        parser = StrOutputParser()

        # Node 1: retrieve
        def retrieve(state: State) -> dict:
            print(f"[retrieve] received state keys: {list(state.keys())}")
            docs = retriever.invoke(state["question"])
            print(f"[retrieve] found {len(docs)} docs")
            return {"context": docs}        # only the key we're changing

        # Node 2: generate
        def generate(state: State) -> dict:
            print(f"[generate] received state keys: {list(state.keys())}")
            context_text = "\\n".join(d.page_content for d in state["context"])
            chain = rag_prompt | model | parser
            answer = chain.invoke({"context": context_text, "question": state["question"]})
            print(f"[generate] produced answer of length {len(answer)}")
            return {"answer": answer}
        """),
        md("""
        Notice both nodes returned dicts with only **some** of the State's
        keys. The framework merges these into the shared state. After
        `retrieve` runs, `state["context"]` is populated; `state["answer"]`
        is still untouched.

        That's the whole "state is mutated step by step" intuition.
        """),
        md("""
        ## 11.4 Build the graph

        Three calls: add a node, add an edge, repeat.
        """),
        code("""
        from langgraph.graph import StateGraph, START, END

        # Empty graph builder, parameterised by our State shape.
        builder = StateGraph(State)

        # Register the two nodes (give them names — usually the function name is fine).
        builder.add_node("retrieve", retrieve)
        builder.add_node("generate", generate)

        # Wire the edges.
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)

        # Compile turns the builder into a runnable graph.
        graph = builder.compile()
        print("Graph compiled.")
        """),
        md("""
        ## 11.5 Run it

        Same `.invoke()` you've been using everywhere else. Compiled graphs
        are Runnables too — that's why the AIE8 notebook called the final
        graph object exactly like an LCEL chain.
        """),
        code("""
        final_state = graph.invoke({"question": "Where does Maya work?"})
        print()
        print("FINAL STATE:")
        for k, v in final_state.items():
            print(f"  {k}: {v if k != 'context' else f'[{len(v)} docs]'}")
        print()
        print("ANSWER:", final_state["answer"])
        """),
        md("""
        Trace the print lines and make sure the order matches your intuition:

        1. `graph.invoke({"question": ...})` — initial state has `question`
           only.
        2. `retrieve` runs, returns `{"context": [...]}`. Framework merges
           it in. State now has `question` and `context`.
        3. `generate` runs, returns `{"answer": "..."}`. Framework merges
           it in. State now has all three keys.
        4. We hit `END`. The final state is returned.
        """),
        md("""
        ## 11.6 Your turn

        Add a third node `shout` that uppercases the answer. Wire it
        between `generate` and `END`. Re-compile and invoke. The final
        `answer` should be in all caps.

        Hint: `shout(state)` should return `{"answer": state["answer"].upper()}`.
        Don't forget to **remove** the existing `generate → END` edge by
        rebuilding the graph from scratch (you can't easily edit a compiled
        graph).
        """),
        code("""
        # YOUR TURN

        # def shout(state: State) -> dict:
        #     return {"answer": state["answer"].upper()}
        #
        # b2 = StateGraph(State)
        # b2.add_node("retrieve", retrieve)
        # b2.add_node("generate", generate)
        # b2.add_node("shout",    shout)
        # b2.add_edge(START,      "retrieve")
        # b2.add_edge("retrieve", "generate")
        # b2.add_edge("generate", "shout")
        # b2.add_edge("shout",    END)
        #
        # loud = b2.compile()
        # print(loud.invoke({"question": "Where does Maya work?"})["answer"])
        """),
        md("""
        ## 11.7 Reflection

        1. What's the difference between an LCEL chain and a `StateGraph` so
           far? (Hint: in shape, not much. The interesting differences come
           next.)
        2. Why does a node return only the keys it's changing rather than
           the full state?
        3. What's the relationship between `TypedDict` from Part 1 and `State`
           here?
        """),
    ]


# ============================================================================
# PART 12 — Conditional edges
# ============================================================================

def part_12():
    return [
        md("""
        # Part 12 — Conditional Edges (the reason we left LCEL)

        **Why / Goal:** Add the *branching* behaviour we couldn't do well
        in LCEL. After `retrieve`, if there's no useful context, we want
        to route the flow to a `dead_end` node instead of `generate`.
        This is exactly Question #2 in the AIE8 assignment.

        **Estimated time:** 30 min.
        """),
        md("""
        ## 12.1 The new tool — `add_conditional_edges`

        Instead of `add_edge(from_node, to_node)`, we say `add_conditional_edges(
        from_node, decide_next_fn, {"a": "node_a", "b": "node_b"})`. The
        `decide_next_fn` is a Python function that receives the current
        State and returns one of the keys of that dict. The framework looks
        up the key and routes there.
        """),
        md("""
        ## 12.2 Build it

        We'll reuse `retrieve` and `generate` from Part 11, add a new
        `dead_end` node, and a routing function `route_after_retrieve`.
        """),
        code("""
        from langgraph.graph import StateGraph, START, END

        # Reuse types/objects from Part 11 if you ran it.
        # If you skipped, re-run Part 11's "Build it" cell first.

        def dead_end(state: State) -> dict:
            return {"answer": "I don't know."}

        def route_after_retrieve(state: State) -> str:
            # No context at all? Bail out.
            if not state["context"]:
                return "none"
            # Otherwise we'll trust the model. (In a real system, you'd
            # also check similarity scores or do a quick relevance check.)
            return "some"

        builder = StateGraph(State)
        builder.add_node("retrieve",  retrieve)
        builder.add_node("generate",  generate)
        builder.add_node("dead_end",  dead_end)

        builder.add_edge(START, "retrieve")

        # The new bit: a branching edge.
        builder.add_conditional_edges(
            "retrieve",
            route_after_retrieve,
            {
                "some": "generate",   # if router returns "some", go to generate
                "none": "dead_end",   # if router returns "none", go to dead_end
            },
        )

        builder.add_edge("generate", END)
        builder.add_edge("dead_end", END)

        graph = builder.compile()
        print("Conditional graph compiled.")
        """),
        md("""
        ## 12.3 Try it

        Our `retriever` always returns 3 docs (because `k=3`), so the `none`
        branch won't fire on its own. To prove the branching works, we'll
        temporarily swap in a retriever that returns nothing for one query.
        """),
        code("""
        # A query the toy corpus can answer:
        print(graph.invoke({"question": "What's the cat's name?"})["answer"])
        print()

        # Now let's simulate the empty-context case by reaching into the
        # retrieve node behaviour. Quickest demo: build a tiny second graph
        # whose retrieve always returns [].

        def retrieve_empty(state: State) -> dict:
            return {"context": []}

        b2 = StateGraph(State)
        b2.add_node("retrieve",  retrieve_empty)
        b2.add_node("generate",  generate)
        b2.add_node("dead_end",  dead_end)
        b2.add_edge(START, "retrieve")
        b2.add_conditional_edges("retrieve", route_after_retrieve, {
            "some": "generate", "none": "dead_end",
        })
        b2.add_edge("generate", END)
        b2.add_edge("dead_end", END)
        empty_graph = b2.compile()

        print(empty_graph.invoke({"question": "anything"})["answer"])
        """),
        md("""
        ## 12.4 This is Question #2 from the AIE8 notebook

        Open the AIE8 notebook to its final cell — the open question
        *"What if the retriever finds no relevant context?"* You just built
        the answer. The shape of the fix is: add a conditional edge with a
        small routing function that inspects the state.

        The fact-checking variant from the same question would be a *cycle*:
        a `verify` node after `generate` that either accepts (→ `END`) or
        routes back to `generate` with feedback. We won't implement the
        cycle in this notebook — but the building blocks (conditional edges +
        nodes that share state) are the same.
        """),
        md("""
        ## 12.5 Your turn

        Add a fourth node `clarify` that handles the case where the
        question is empty (`state["question"].strip() == ""`). Update the
        routing logic so:

        - empty question → `clarify` (returns `{"answer": "Please ask a question."}`)
        - has context → `generate`
        - no context  → `dead_end`

        Hint: you'll likely want a small routing function at `START` too,
        OR you can extend `route_after_retrieve` (since `retrieve` will
        always run first, you can check `state["question"]` there).
        """),
        code("""
        # YOUR TURN

        # def clarify(state: State) -> dict:
        #     return {"answer": "Please ask a question."}
        #
        # def route_smart(state: State) -> str:
        #     if not state["question"].strip():
        #         return "empty"
        #     if not state["context"]:
        #         return "none"
        #     return "some"
        #
        # ... build the graph as before, with three branches ...
        """),
        md("""
        ## 12.6 Reflection

        1. What's the **only** new LangGraph primitive between Part 11 and
           Part 12?
        2. Could you reproduce conditional routing in an LCEL chain? How
           ugly would it get?
        3. What about cycles — could you do those in LCEL? (Hint: think
           about what `a | b | c` actually represents.)
        """),
    ]


# ============================================================================
# PART 13 — Bridge back to AIE8
# ============================================================================

def part_13():
    return [
        md("""
        # Part 13 — Bridge Back to the AIE8 Notebook

        **Why / Goal:** Make sure everything landed. Then go re-read the
        AIE8 notebook with new eyes.

        **Estimated time:** 15 min (the self-check) + however long the
        re-read takes.
        """),
        md("""
        ## 13.1 Self-check

        If you can answer these six questions in your own words without
        scrolling up, you're ready for the AIE8 notebook.

        1. What does it mean for something to "be a Runnable"?
        2. What does the `|` operator actually do under the hood?
        3. Why does `RunnableParallel` (the dict-in-a-chain) exist — what
           problem does it solve?
        4. What is a `Document` object and what's in it?
        5. What's the difference between an LCEL chain and a `StateGraph` —
           and when would you reach for each?
        6. What does a LangGraph node return, and why isn't it the whole
           state?

        Take a minute. If any of these feel shaky, jump back to the relevant
        Part. The Parts are numbered to match the order things were
        introduced — they're easy to find.
        """),
        md("""
        ## 13.2 Re-read the AIE8 notebook

        Open
        `/Users/roberra/Documents/projects/ai_eng/code/AIE8/04_Production_RAG/Assignment_Introduction_to_LCEL_and_LangGraph_LangChain_Powered_RAG.ipynb`
        and read it top to bottom.

        Predictions:

        - The "Runnable" section will read as a definition you already know.
        - `chat_prompt | ollama_chat_model | StrOutputParser()` will look
          like the chain you built in Part 6.
        - The `class State(TypedDict)` cell will look like Part 1.
        - `def retrieve(state: State)` and `def generate(state: State)` will
          look like Part 11's nodes — pay attention to the fact that they
          return only the changed keys.
        - `StateGraph(State)`, `add_sequence(...)`, `add_edge(START, ...)`,
          `compile()` are all things you've now used.
        - The open question at the bottom (no context, fact-checking) is
          Part 12's conditional edges.

        The only piece in the AIE8 notebook that we *didn't* cover here is
        Qdrant specifically (we used `InMemoryVectorStore`). That's a different
        storage backend — the retriever interface is identical. Read that
        section and confirm nothing about the *flow* changes.

        Done. You're caught up.
        """),
    ]


# ============================================================================
# Assemble & write
# ============================================================================

def build():
    cells = []
    for fn in [part_0, part_1, part_2, part_3, part_4, part_5, part_6,
               part_7, part_8, part_9, part_10, part_11, part_12, part_13]:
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

    out = Path(__file__).parent / "01_lang_fundamentals.ipynb"
    out.write_text(json.dumps(notebook, indent=1))
    print(f"Wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
