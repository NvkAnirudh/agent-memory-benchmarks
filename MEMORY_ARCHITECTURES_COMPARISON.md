# Agent Memory Architectures: Technical Comparison

**A comparative analysis of 5 leading agent memory systems**

*Last Updated: December 2025*

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture Comparison Matrix](#architecture-comparison-matrix)
3. [Detailed Architecture Breakdowns](#detailed-architecture-breakdowns)
4. [Key Differentiators](#key-differentiators)
5. [Use Case Recommendations](#use-case-recommendations)

---

## Overview

Agent memory systems solve the fundamental problem of stateless LLMs by providing mechanisms to retain, organize, and retrieve information across conversations. However, each system takes a fundamentally different architectural approach.

**The 5 Systems Analyzed:**
- **Mem0** - Hybrid datastore with graph-enhanced variant
- **Zep** - Temporal knowledge graph with episodic memory
- **LlamaIndex** - Composable memory blocks with priority system
- **Letta (MemGPT)** - OS-inspired virtual memory with tiered storage
- **LangChain** - Pluggable memory types (deprecated, included for reference)

---

## Architecture Comparison Matrix

| Feature | Mem0 | Zep | LlamaIndex | Letta/MemGPT | LangChain |
|---------|------|-----|------------|--------------|-----------|
| **Core Paradigm** | Hybrid datastore | Temporal graph | Memory blocks | Virtual memory | Buffer-based |
| **Storage Types** | Vector + Graph + KV | Temporal graph | Vector-based | Tiered (core + archival) | In-memory |
| **Memory Structure** | Flat facts + graph | Hierarchical (3-tier) | Composable blocks | Two-tier hierarchy | Sequential messages |
| **Retrieval Method** | Semantic similarity | Graph traversal + BM25 | Vector similarity | Tool-driven paging | Direct access |
| **Temporal Awareness** | Timestamps only | Bi-temporal (dual timeline) | None | Implicit via archival | None |
| **Fact Extraction** | LLM-driven (2-phase) | Entity + relation extraction | Block-specific | None (raw storage) | None |
| **Deduplication** | LLM decides (ADD/UPDATE/DELETE) | Graph merging | Not built-in | Not applicable | Not applicable |
| **Agent Control** | System-managed | System-managed | System-managed | Agent self-edits | System-managed |
| **Token Efficiency** | ~7k per conversation | N/A (graph-based) | Configurable flush | High (virtual memory) | Low (stores all) |
| **Latency (p95)** | 91% lower than OpenAI | 90% lower than MemGPT | Depends on vector DB | Moderate | Very low |
| **Graph Support** | Optional (Mem0^g) | Native (Neo4j-based) | No | No | No |

---

## Detailed Architecture Breakdowns

### 1. Mem0 - Hybrid Datastore with Incremental Processing

**Paper:** [Mem0: Building Production-Ready AI Agents](https://arxiv.org/abs/2504.19413)

#### Core Architecture

Mem0 uses a **hybrid datastore** combining three storage mechanisms:
- **Key-value stores** - Quick access to structured facts/preferences
- **Graph stores** - Relationships between entities (people, places, objects)
- **Vector stores** - Semantic search across conversation context

#### Two-Phase Processing Pipeline

**Phase 1: Extraction**
```
Input: (message_t-1, message_t) + conversation_summary + recent_history
Process: LLM function φ extracts salient memories
Output: Candidate facts for storage
```

**Phase 2: Update**
```
1. Retrieve top-10 semantically similar existing memories
2. LLM decides operation for each candidate:
   - ADD: Create new memory (no semantic equivalent exists)
   - UPDATE: Augment existing memory with new info
   - DELETE: Remove contradicted memories
   - NOOP: No changes needed
```

#### Memory Representation

**Base Mem0:**
- Dense natural language text in vector DB
- ~7k tokens per conversation average
- Embeddings for similarity matching

**Mem0^g (Graph Variant):**
- Directed labeled graph: G = (V, E, L)
- Nodes (V): Entities with type, embedding, timestamp
- Edges (E): Relationships as triplets (source, relation, destination)
- Backed by Neo4j
- ~14k tokens per conversation (2x base)

#### Performance Metrics
- **26% relative improvement** over OpenAI (LLM-as-a-Judge)
- **91% lower p95 latency**
- **90%+ token cost savings**

---

### 2. Zep - Temporal Knowledge Graph Architecture

**Paper:** [Zep: A Temporal Knowledge Graph Architecture](https://arxiv.org/abs/2501.13956)

#### Core Architecture

Three-tier hierarchical graph model: G = (N, E, φ)

**Tier 1: Episodic Subgraph**
- Raw, non-lossy data storage (messages, text, JSON)
- Reference timestamp (t_ref) for relative date extraction
- Preserves full conversation context

**Tier 2: Semantic Entity Subgraph**
- Extracted entities and their relationships
- Bidirectional links to episodes (traceability)

**Tier 3: Community Subgraph**
- Higher-level groupings of related entities
- Emergent structure from entity relationships

#### Bi-Temporal Timeline System

Two parallel timelines enable sophisticated temporal reasoning:

**Timeline T (Event Time):**
- When events actually occurred in the real world
- Each fact has: t_valid (when true) and t_invalid (when no longer true)

**Timeline T' (Transaction Time):**
- When data was recorded in the system
- Each fact has: t'_created and t'_expired

**Example:** A user says "I moved to NYC last year"
- Event time (T): Last year when the move happened
- Transaction time (T'): Now when they told you

#### Fact Invalidation

When contradictory information arrives:
```
Old fact: Lives in SF (t_valid=2020, t_invalid=null)
New fact: Lives in NYC (t_valid=2024)
Result: Old fact updated (t_invalid=2024), new fact added
```

#### Multi-Strategy Retrieval Pipeline

**f(α) = χ(ρ(φ(α))) = β**

1. **Search (φ)** - Three parallel methods:
   - Cosine similarity (vector search)
   - BM25 (full-text search)
   - BFS graph traversal

2. **Reranking (ρ)** - Multiple strategies:
   - Reciprocal Rank Fusion (RRF)
   - Maximal Marginal Relevance (MMR)
   - Episode-mentions (frequency-based)
   - Node distance (graph proximity)
   - Cross-encoder (LLM relevance scoring)

3. **Constructor (χ)** - Formats results with temporal validity ranges

#### Performance
- **18.5% accuracy improvement** over MemGPT
- **90% lower latency**
- **94.8% vs 93.4%** on Deep Memory Retrieval benchmark

---

### 3. LlamaIndex - Composable Memory Blocks

**Docs:** [LlamaIndex Memory](https://docs.llamaindex.ai/en/stable/module_guides/deploying/agents/memory/)

#### Core Architecture

Dual-memory system with pluggable long-term blocks:

**Short-term Memory:**
- FIFO queue of ChatMessage objects
- Fixed token allocation (e.g., 600 tokens = 2% of 30k limit)
- When exceeded, last X messages flushed to long-term

**Long-term Memory:**
- Composable Memory Block objects
- Receive flushed messages and process them
- Priority-based activation when token limits exceeded

#### Memory Block Types

**1. StaticMemoryBlock**
```python
StaticMemoryBlock(
    name="core_info",
    static_content="User's name is Sam.",
    priority=0  # Always kept in context
)
```
- Persistent facts that never change
- Priority 0 = always active

**2. FactExtractionMemoryBlock**
```python
FactExtractionMemoryBlock(
    name="extracted_info",
    llm=llm,
    max_facts=50,
    priority=1
)
```
- LLM extracts discrete facts from conversations
- Maintains deduplicated fact list
- Example: "User is vegetarian", "User likes potatoes"

**3. VectorMemoryBlock**
```python
VectorMemoryBlock(
    name="vector_memory",
    vector_store=weaviate_store,
    embed_model=embed_model,
    similarity_top_k=2,
    retrieval_context_window=5,
    priority=2
)
```
- Stores batches of flushed messages in vector DB
- Semantic similarity retrieval
- Each entry = multiple messages (not per-message storage)

#### Priority-Based Memory Management

When total memory exceeds token limit:
```
Priority 0: Always kept (static info)
Priority 1: Next to disable (extracted facts)
Priority 2+: Subsequent blocks disabled in order
```

This allows graceful degradation under token pressure.

#### Memory Merging

On retrieval: `memory.aget()` returns merged view:
```xml
<memory>
  <core_info>Static content</core_info>
  <extracted_info><fact>...</fact></extracted_info>
  <vector_memory>Retrieved message batches</vector_memory>
</memory>
```

#### Configuration Parameters
- `token_limit`: Total memory budget
- `chat_history_token_ratio`: Short-term vs long-term split
- `token_flush_size`: How many tokens to flush per batch
- `insert_method`: "system" or "user" message injection

---

### 4. Letta (MemGPT) - OS-Inspired Virtual Memory

**Docs:** [MemGPT Concepts](https://docs.letta.com/concepts/memgpt/)
**Paper:** "MemGPT: Towards LLMs as Operating Systems" (2023)

#### Core Philosophy

Treats LLMs like operating systems with virtual memory management:
- **Physical memory** = Limited context window (RAM)
- **Disk storage** = Unlimited archival memory (hard drive)
- **Paging** = Moving data between tiers

#### Two-Tier Memory Hierarchy

**Core Memory (In-Context)**
- Directly editable by the agent
- Two fixed components:
  - **Persona**: Agent's own identity/instructions
  - **Human**: User information and preferences
- Lives in main context window
- Analogous to OS main memory (RAM)

**Archival Memory (Out-of-Context)**
- Backed by vector database (Chroma, pgvector)
- Semantically searchable
- Unlimited capacity
- Analogous to OS disk storage

#### Agent Self-Editing

Unlike other systems, **the agent itself decides** what to remember:

```
Agent uses tools to:
- core_memory_append(name, content)
- core_memory_replace(name, old_content, new_content)
- archival_memory_insert(content)
- archival_memory_search(query)
```

The LLM learns to manage memory through function calling based on task context.

#### Virtual Memory Paging

**Automatic Swapping:**
- System transparently moves data between core and archival
- Agent retrieves relevant memories via search tools
- No manual memory management required

**Example Flow:**
1. User asks about old conversation
2. Agent calls `archival_memory_search("topic from 2 months ago")`
3. Relevant memories paged into context
4. Agent responds with retrieved info
5. New conversation details stored via `archival_memory_insert()`

#### Tool-Driven Architecture

All memory operations happen through tools, making it simple to:
- Swap vector DB backends
- Use traditional SQL databases
- Implement custom storage layers

No hard-coded memory mechanisms—fully extensible.

---

### 5. LangChain - Pluggable Memory Types (Legacy)

**Docs:** [LangChain Memory](https://python.langchain.com/docs/modules/memory/)

**Note:** ConversationBufferMemory deprecated since v0.3.1. Included for completeness as many projects still use it.

#### Memory Types

**1. ConversationBufferMemory**
```python
memory = ConversationBufferMemory()
```
- Stores entire conversation history verbatim
- No compression or processing
- Simple FIFO buffer
- Use case: Short conversations where token count isn't a concern

**2. ConversationBufferWindowMemory**
```python
memory = ConversationBufferWindowMemory(k=5)
```
- Only keeps last K messages
- Oldest messages dropped
- Sliding window approach

**3. ConversationSummaryMemory**
```python
memory = ConversationSummaryMemory(llm=llm)
```
- Summarizes conversation periodically
- Passes summary to {history} parameter
- Reduces token usage for long conversations

**4. ConversationKGMemory**
```python
memory = ConversationKGMemory(llm=llm)
```
- Extracts entities and relationships
- Builds knowledge graph over time
- Queries graph for relevant context

#### Architecture Limitations

- **No temporal awareness** - Can't track when facts were learned
- **No deduplication** - Contradictory info coexists
- **Limited retrieval** - Sequential access only
- **High token usage** - Buffer and window approaches wasteful

#### Why It's Deprecated

LangChain now recommends **LangGraph** for stateful memory management, which provides:
- More flexible state management
- Better integration with complex workflows
- Explicit state schemas

---

## Key Differentiators

### Memory Structure Philosophy

**Flat Storage (Mem0 base, LangChain):**
- Simple vector embeddings or text buffers
- Fast retrieval, minimal structure
- Good for: FAQ bots, simple assistants

**Hierarchical (Zep, LlamaIndex):**
- Multiple layers of abstraction
- Episodes → Facts → Communities (Zep)
- Static → Extracted → Vector (LlamaIndex)
- Good for: Complex reasoning, multi-session agents

**Graph-Based (Mem0^g, Zep, LangChain KG):**
- Entities and relationships as nodes/edges
- Enables reasoning over connections
- Good for: Knowledge-intensive tasks, relationship queries

**Tiered Storage (Letta):**
- Hot (in-context) vs cold (archival) separation
- Agent-controlled memory management
- Good for: Long-running agents, large knowledge bases

### Temporal Reasoning

**No Temporal Awareness:**
- LlamaIndex, LangChain, Mem0 base, Letta
- Facts have timestamps but no validity periods
- Can't reason about "what was true when"

**Basic Timestamps:**
- Mem0: Creation time only
- Tracks when fact was learned, not when it was true

**Advanced Bi-Temporal:**
- Zep: Dual timelines (event + transaction)
- Tracks both real-world validity and system knowledge
- Enables: "What did I know about X on date Y?"

### Agent Autonomy

**System-Managed Memory (Most):**
- Mem0, Zep, LlamaIndex, LangChain
- Agent has no control over what's stored
- Automatic extraction and storage

**Agent-Controlled Memory (Letta):**
- Agent explicitly calls memory tools
- Self-edits core memory
- Decides what to archive vs retrieve
- Requires agent to learn memory management

### Retrieval Sophistication

**Basic Vector Search:**
- Mem0 base, LlamaIndex, Letta
- Cosine similarity only
- Fast but limited context

**Multi-Strategy (Zep):**
- Combines vector, full-text, graph traversal
- Multiple reranking approaches
- Slower but more accurate

**Hybrid (Mem0^g):**
- Vector for semantic + Graph for relationships
- Best of both worlds
- Higher storage costs

### Fact Management

**No Deduplication:**
- LangChain, Letta, LlamaIndex (except FactExtraction)
- Contradictory facts coexist
- Relies on retrieval to surface relevant info

**LLM-Driven Operations (Mem0):**
- ADD/UPDATE/DELETE/NOOP decisions
- Intelligent merging of similar facts
- Higher latency but cleaner storage

**Graph Merging (Zep):**
- Facts invalidate previous facts via temporal edges
- Maintains history of changes
- Can reconstruct "what was known when"

---

## Use Case Recommendations

### Simple Customer Support Bot
**Recommendation: LlamaIndex (StaticMemoryBlock + VectorMemoryBlock)**

Why:
- Simple setup, clear documentation
- Static block for company policies
- Vector block for conversation history
- No graph complexity needed

### Long-Running Personal Assistant
**Recommendation: Letta (MemGPT)**

Why:
- Agent needs to manage its own memory
- Unlimited archival storage
- Self-editing enables personalization
- Handles months of interactions

### Research Assistant / Knowledge Work
**Recommendation: Zep**

Why:
- Temporal reasoning ("What papers did I read last month?")
- Graph structure for concept relationships
- Episode preservation for traceability
- High accuracy retrieval

### Multi-User SaaS Platform
**Recommendation: Mem0**

Why:
- Multi-level memory (user, session, agent)
- Production-ready with cloud offering
- Graph variant for user relationship modeling
- Strong performance benchmarks

### Quick Prototype / MVP
**Recommendation: LangChain (despite deprecation)**

Why:
- Minimal setup, widely documented
- Good enough for demos
- Plan migration to LangGraph later

### Enterprise Knowledge Base
**Recommendation: Zep or Mem0^g**

Why:
- Graph structure models organizational knowledge
- Zep: Temporal tracking for compliance
- Mem0^g: Relationship discovery
- Both handle scale

---

## Performance Summary

| System | Latency | Accuracy | Token Cost | Storage Overhead |
|--------|---------|----------|------------|------------------|
| Mem0 | Very Low (91% ↓) | High (+26%) | Very Low (90% ↓) | Low (7k) |
| Zep | Very Low (90% ↓) | Very High (+18.5%) | N/A (graph) | Medium |
| LlamaIndex | Variable | Medium | Configurable | Low-Medium |
| Letta | Medium | Medium | High (efficient) | Low |
| LangChain | Very Low | Low | Very High | Minimal |

**Legend:** ↓ = reduction vs baseline

---

## References & Further Reading

### Primary Sources
- [Mem0 Paper (2025)](https://arxiv.org/abs/2504.19413) - Production-Ready AI Agents with Scalable Memory
- [Zep Paper (2025)](https://arxiv.org/abs/2501.13956) - Temporal Knowledge Graph Architecture
- [MemGPT Paper (2023)](https://arxiv.org/abs/2310.08560) - Towards LLMs as Operating Systems
- [LlamaIndex Memory Docs](https://docs.llamaindex.ai/en/stable/module_guides/deploying/agents/memory/)
- [LangChain Memory Guide](https://python.langchain.com/docs/modules/memory/)

### GitHub Repositories
- [Mem0](https://github.com/mem0ai/mem0)
- [Zep](https://github.com/getzep/zep)
- [Letta](https://github.com/letta-ai/letta)
- [LlamaIndex](https://github.com/run-llama/llama_index)
- [LangChain](https://github.com/langchain-ai/langchain)

### Benchmarks Referenced
- Deep Memory Retrieval (DMR) benchmark
- LLM-as-a-Judge evaluation
- LongMemEval dataset

---

## Conclusion

No single memory architecture is universally best. Choose based on:

1. **Complexity tolerance** - Letta requires most expertise, LangChain least
2. **Temporal needs** - Only Zep provides true temporal reasoning
3. **Agent autonomy** - Letta gives agents control, others are system-managed
4. **Scale requirements** - Mem0 and Zep designed for production scale
5. **Budget constraints** - Graph storage (Zep, Mem0^g) costs more

**General Guidance:**
- **Starting out?** LlamaIndex
- **Production SaaS?** Mem0
- **Complex reasoning?** Zep
- **Long-term agents?** Letta
- **Simple prototype?** LangChain → migrate to LangGraph

The field is rapidly evolving—expect new architectures and hybrid approaches in 2025.

---

*Document Version: 1.0*
*Lines: 496*
