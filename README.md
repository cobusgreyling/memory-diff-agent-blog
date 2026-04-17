![memory-diff-agent — git log your agent's mind](images/memory-diff-agent.jpg)

# Memory-Diff-Agent — Building An LLM Agent Whose Memory Is A Folder Of Markdown Files

## When An Agent Remembers Something About You, You Should Be Able To Read It, Edit It, And Roll It Back

Most production LLM agents have a memory layer. Almost none of them are inspectable in any meaningful way.

You ask the agent to remember a preference. Something happens. A vector gets written. A summary gets updated. A row appears in a Postgres table somewhere. Maybe. You can't really tell. And the next time you talk to the agent, you can't see what it thinks it knows about you — only how it behaves in response.

This is a strange contract to enter into.

I built a small LangGraph project to push back against it. It's called `memory-diff-agent`, and the headline idea is simple: **the agent's memory is a folder of markdown files, the folder is a git repo, and every memory change is shown to you as a diff before it lands.**

Repo: [github.com/cobusgreyling/memory-diff-agent](https://github.com/cobusgreyling/memory-diff-agent)

---

### The Problem With Current Memory Systems

Most agent memory falls into one of three buckets:

- **Opaque.** Vector stores hold embeddings of past turns. You can't open them, you can't edit them, you can only retrieve from them. If a wrong fact gets in, the path to fixing it is "delete the namespace and start over."
- **Append-only.** Conversation buffers grow forever. There's no curation, just accumulation. Old, contradicted information sits next to current truth.
- **Silent.** Frameworks like LangMem, mem0, and the assistant-memory features in commercial products write things on your behalf without surfacing what they wrote. You only find out a fact was remembered when you notice the agent acting on it three sessions later.

Each of these is a defensible choice for some workloads. But none of them treats the user as someone who might want to know — or change — what the agent has decided to remember.

> **The contract should be legible. You should always know what the agent thinks it knows about you, why, and when each fact was added.**

That sentence is the whole project.

---

### Memory As A Filesystem

The core design decision: drop the database, drop the vector store, drop the JSON log. Use the filesystem.

```
memory_store/
  .git/
  MEMORY.md                       ← auto-generated index, grouped by type
  user-background.md
  feedback-style.md
  project-kv-cache-research.md
  ref-paper-attention-sinks.md
```

Each `.md` file is one memory record. It has YAML-ish frontmatter (name, title, description, type) and a markdown body. `MEMORY.md` is rebuilt on every change as an index.

The directory is its own git repo. Every turn that produces memory changes becomes a commit. Which means:

```bash
git -C memory_store log --oneline
# 4538b37 turn 3
# d277ae5 turn 2
# ddb94a6 turn 1
# 97fd15d init memory store

git -C memory_store diff turn-1..turn-3 -- project-kv-cache-research.md
git -C memory_store blame project-kv-cache-research.md
git -C memory_store checkout d277ae5  # see what the agent knew after turn 2
```

The history is real. `git blame` works on the agent's mind. So does `git revert`.

---

### A Typed Taxonomy, Not A Single Bucket

Instead of one undifferentiated memory blob, records have one of four types. The boundaries matter:

| Type | Question it answers | Example |
|------|---------------------|---------|
| `user` | *Who am I talking to?* | "10y Go background, focused on LLM serving costs" |
| `feedback` | *How do they want me to behave?* | "Wants terse answers, no qualifiers" |
| `project` | *What are we working on?* | Hypotheses, findings, open questions |
| `reference` | *What external resources matter?* | Papers, URLs, datasets |

The separation between `user` and `feedback` turned out to be the most error-prone in early testing — the model kept tucking "be terse" into the user-background record. The fix was a single sharp rule in the patch prompt:

> *Collaboration preferences are NEVER user-type. They are always feedback. If in doubt, ask: "is this about who they are, or how they want me to behave?" Behavior → feedback.*

After that rule landed, classification became reliable. Worth noting: this is exactly the kind of editorial judgment that's invisible in vector-based memory. There, "be terse" and "Go background" become embeddings in the same space, and you have no lever to keep them apart.

---

### The Two-Phase Loop — Answer First, Curate Second

The LangGraph pipeline has two nodes:

```
        ┌─────────────┐         ┌─────────────┐
user ─► │   respond   │ ──────► │   propose   │ ──► MemoryPatch
        └─────────────┘         └─────────────┘
               ▲                        │
               │                        ▼
        memory snapshot          structured output
        in system prompt         (Pydantic model)
```

1. **respond** — the full memory snapshot is rendered into the system prompt. The model answers normally.
2. **propose** — a second model call, using `with_structured_output(MemoryPatch)`, returns a list of typed `MemoryOp`s describing what (if anything) about the exchange is worth remembering.

The two-phase split is deliberate. It lets the model treat memory as **an editorial decision after the fact, not a mid-thought distraction.** The first call is allowed to be a thoughtful research-partner response. The second call is a focused librarian deciding what to file.

This separation also means the curation prompt can carry rules that would clutter the conversational system prompt — like "never propose changes that merely restate the user's message" or "prefer updating an existing record over creating a near-duplicate."

---

### Review Before Write

When the patch comes back, the CLI shows it as a diff and waits for approval:

```
╭──────────────────────────────── memory diff ─────────────────────────────────╮
│ + CREATE [feedback] feedback-style                                           │
│   Response Style Preferences                                                 │
│   why: User explicitly stated a preference for terse, dense answers.         │
│     + - Keep answers short and dense                                         │
│     + - Skip qualifiers (avoid hedging language)                             │
│     + - Don't pad — user will ask follow-ups if they want more               │
│                                                                              │
│ ~ UPDATE [project] project-kv-cache-research                                 │
│   why: Adding the attention sinks paper as the grounding reference.          │
│     -## Open Questions                                                       │
│     +## Current Focus                                                        │
│     +KV eviction grounded in attention sinks (Xiao et al., 2023).            │
╰──────────────────────────────────────────────────────────────────────────────╯
apply? [Y/n/s] _
```

`Y` applies all, `n` skips the patch entirely, `s` walks ops one at a time. If you don't want to be prompted, `--auto-apply` makes it transparent — you still see the diff, the changes still get committed, you just don't gate them.

The `why:` field is required on every operation. That's not for the user, it's for the model — forcing it to articulate the motivation produces noticeably better filing decisions and gives you a real audit trail.

There's one prompt rule worth highlighting: **the agent is forbidden from narrating memory writes in its conversational response.** No "*Saving that to memory*", no "Got it, I'll remember that." The diff is shown right after the answer. Anything the agent says about its own memory writes is just noise on top.

---

### What This Compares To

| Approach | Inspectable? | Diffable? | Editable? | Self-curating? |
|---|---|---|---|---|
| `ConversationBufferMemory` | yes (raw) | no | no | no |
| Vector memory (Chroma, FAISS) | indirectly | no | no | no |
| `ConversationSummaryMemory` | yes (one summary) | no | with effort | partially |
| LangMem / mem0 | yes (records) | no | yes | yes |
| **memory-diff-agent** | **yes (typed records)** | **yes (git)** | **yes (markdown)** | **yes (with approval)** |

The differentiator is the **review-before-write** loop combined with **markdown + git as the storage substrate**. Other systems write silently and force you to audit after the fact. Here, nothing enters the store without you seeing what's about to land — and once it's there, it's a markdown file you can edit by hand and a git commit you can revert.

---

### Limitations Worth Naming

- **No retrieval layer.** The full memory is injected into every system prompt. Fine for ~50 records of a few hundred tokens. Past that, the cost is real and a retrieval step makes sense — but selective injection should still preserve the "what got read this turn" trace.
- **No structured conflict resolution.** If you contradict a stored fact, the system prompt asks the model to surface it conversationally. A future version could detect contradictions and propose a `delete` + `create` patch automatically.
- **One mental model per store.** No multi-user, no per-project scoping inside a single store. The workaround is to point `--store` at different directories.

---

### Why I Think This Matters

The instinct in agent design has been to make memory more sophisticated — bigger contexts, better embeddings, smarter retrieval. Those are real wins. But they treat memory as something the system manages on the user's behalf.

This project goes the other direction. Memory is something the user **co-curates with the agent**, with the agent doing the proposing and the user holding the editorial pen. The substrate is dumb on purpose — markdown files in a folder — because dumb substrates are the ones you can actually understand, edit, and trust over time.

That trade — give up some sophistication, gain a lot of legibility — feels like the right one for any agent you'd want to live with for more than a few sessions.

Repo and code: [github.com/cobusgreyling/memory-diff-agent](https://github.com/cobusgreyling/memory-diff-agent)
