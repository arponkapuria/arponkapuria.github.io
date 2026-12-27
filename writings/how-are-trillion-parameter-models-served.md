---
title: "How are Trillion-Parameter Models Served ?"
description: This article explores how trillion-parameter models are served in production, from GPU memory requirements and parallelism to KV cache optimization, attention architectures and prefill/decode disaggregation.

date: December 26, 2026
modified: December 26, 2026

author: Arpon Kapuria
category: Dev Journal
tags: LLM Serving, Inference Optimization
---

## Problem Statement

How do you serve a model that has a trillion parameters? Although It sounds like a problem only a big lab could reason about, but you can work out most of it with multiplication and division. This article walks through that math and shows where each number and idea comes from.

We’ll use the same reference setup throughout:

| Item | Value |
| --- | --- |
| Model size | 1 trillion (10¹²) parameters |
| Number format | BF16: 2 bytes for each parameter |
| GPU | NVIDIA H100 |
| GPU memory (HBM) | 80 GB |
| Compute speed | 989 TFLOP/s (trillion operations each second) |
| Memory bandwidth | 3.35 TB/s (speed of reads from HBM) |

## Requirements

In BF16, each parameter takes 2 bytes, so the weights alone take 10¹² × 2 bytes = 2 TB (2,000 GB).

An H100 holds 80 GB, which means you need 2,000 ÷ 80 = 25 GPUs just to store the weights.

And weights aren’t the whole story. A real system also stores the KV cache (covered later), activations, and runtime buffers, so it needs more than 25 GPUs.

## The Memory Wall

To produce one token, the model runs one *forward pass*: the input travels through every layer.

Inside a layer, weights multiply activations (`w1·x1 + w2·x2 + …`). Each parameter costs one multiplication and one addition, so one token costs 10¹² × 2 = 2 × 10¹² operations, or 2 TFLOP. This assumes that each weight is used once.

#### Compute time

The 25 GPUs share the work, so each one handles 2 TFLOP ÷ 25 = 0.08 TFLOP. That takes 0.08 ÷ 989 = 0.000081 s, or 0.081 ms.

That’s the best case, with every GPU running at full speed.

#### Read time

A GPU has two parts that matter here: memory, which holds the weights, and compute units, which do the math. Before the math can happen, the weights have to move from one to the other.

Each GPU reads 3.35 TB per second, and all 25 read in parallel: 25 × 3.35 = 83.75 TB/s. Reading all the weights takes 2 TB ÷ 83.75 TB/s = 24 ms.

![Read time|900](/images/blogs/model-serving/read-time.png)

#### The idle GPU

Now compare the two: 0.081 ms of math against 24 ms of reading. The compute units are busy only 0.081 ÷ 24 = 0.3% of the time and wait for the other 99.7%.

It’s like owning a very fast aircraft that stays parked at the gate.

## Maximize GPU Utilization with Batching

Here’s the fix: one read of the weights can serve many users. The read still takes 24 ms, while compute time grows by 0.081 ms for each user you add.

| Users (batch size) | Compute time calculation | Read time | Compute in use |
| --- | --- | --- | --- |
| 1 | 1 × 0.081 = 0.081 ms | 24 ms | 0.3% |
| 32 | 32 × 0.081 = 2.6 ms | 24 ms | 2.6 ÷ 24 = 11% |
| 295 | 295 × 0.081 = 24 ms | 24 ms | 100% |

You can get to 295 a second way. In one second, the GPU performs 989 TFLOP and reads 3.35 TB, so it can do 989 ÷ 3.35 = 295 operations for every byte it reads.

![Compute Use vs Batch Size|900](/images/blogs/model-serving/compute-use-vs-batch-size.png)

Operations per byte is called *arithmetic intensity*, and 295 is this GPU’s *ridge point*.

- Below 295, the job is **memory-bound**: compute waits for data.
- Above 295, the job is **compute-bound**: data waits for compute.

Your goal as a serving engineer is to stay near 295.

## Understanding Prefill vs Decode

Every serving engine runs the same loop: prompt, tokenize, prefill, decode, and stream.

Say you send a 2,000-token document and ask for a summary, and the model writes back 500 tokens.

### Prefill

*Prefill* reads all 2,000 prompt tokens in a single pass.

- Operations: 2,000 tokens × 2 TFLOP = 4,000 TFLOP.
- Data read: 2 TB of weights, one time.
- Arithmetic intensity: 4,000 TFLOP ÷ 2 TB = 2,000. This is more than 295. Prefill is compute-bound.
- Time: 4,000 TFLOP ÷ (25 × 989 TFLOP/s) = 0.162 s (about 0.16 s).

That’s how long you wait for the first token, called **time to first token (TTFT)**.

### Decode

*Decode* writes one token per pass. It can’t do more, as each token depends on the one before it.

- Operations: 2 TFLOP.
- Data read: 2 TB.
- Arithmetic intensity: 2 TFLOP ÷ 2 TB = 1. Decode is memory-bound.
- Time: 24 ms (the read time). This is the **time per output token (TPOT)**.

|  | Prefill | Decode |
| --- | --- | --- |
| Tokens in each pass | All prompt tokens | 1 for each user |
| Arithmetic intensity in this example | 2,000 | 1 |
| Limit | Compute | Memory bandwidth |
| Time in this example | 0.16 s | 500 × 24 ms = 12 s |

Total time = TTFT + 500 × TPOT = 0.16 s + 12 s = 12.16 s.

Almost all of the wait is decode. Prefill starts to hurt with long prompts: at 128K tokens, it takes 131,072 × 0.081 ms, or about 10 s.

Three measurements describe the service: TTFT, TPOT, and **throughput** (tokens per second across all users).

> So far, we’ve cut some corners -
>
> - We ignored the KV cache.
> - Real servers handle hundreds of users, who arrive and leave mid-answer.
> - Prompts can reach 128K tokens, far beyond 2,000. Many users also send the same long system prompt, and you don’t want to recompute it every time.
> - GPUs have to exchange results at every layer, and that isn’t free.
> - If a 20,000-token prompt arrives while 300 users are receiving answers, its prefill freezes them for 1.6 s.

## KV Cache: Memory Footprints and Scaling Challenges

Take the phrase “The cat sat on the”. To predict the next token, attention compares a **query** for the new position with the **key** of every earlier token, and then blends those tokens’ **values**.

$$
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^{T}}{\sqrt{d}}\right)V
$$

Keys and values for earlier tokens never change, so the system computes them once and keeps them in HBM. That store is the **KV cache**.

### Cost of one token?

![Where the KV Cache lives|900](/images/blogs/model-serving/where-the-kv-cache-lives.png)

Let’s size it using the dimensions of `Kimi K2`: 61 layers, 64 attention heads per layer, and 128 numbers in each key and value.

| Step | Calculation | Result |
| --- | --- | --- |
| One key | 128 numbers × 2 bytes | 256 bytes |
| One key and one value | 256 × 2 | 512 bytes |
| All heads in one layer | 512 × 64 | 32,768 bytes |
| All layers | 32,768 × 61 | about 2 MB |

### One conversation?

A 128K conversation is 131,072 tokens, so it needs 131,072 × 2 MB = 262 GB.

Picture 32 H100 GPUs: 32 × 80 = 2,560 GB in total. The weights take 2,000 GB, leaving 560 GB, which fits only two of these conversations (560 ÷ 262 = 2.1). Every new user and every new token adds to the cache. KV cache grows linearly with every token in a conversation.

## Optimizing KV Cache: Evolution of Attention Mechanisms 

##### Multi-head attention (MHA)

This is the original design, where every head keeps its own keys and values. It’s the 262 GB case.

##### Multi-query attention (MQA), Google, 2019

All 64 heads share one set of keys and values, which cuts the cache to 262 ÷ 64 = 4.1 GB. The catch is that model quality can drop.

##### Grouped-query attention (GQA), 2023

GQA is the middle ground: heads are split into groups, and each group shares one set. With 8 groups, the cache is 262 ÷ 8 = 33 GB. Llama 3 and Mistral 7B use it.

##### Multi-head latent attention (MLA), DeepSeek

Instead of storing keys and values, each layer stores one small *latent vector*: 512 numbers plus 64 for position. The model rebuilds every head’s keys and values from it when it needs them.

Per token, that’s (512 + 64) × 2 bytes × 61 layers, or about 70 KB. At 128K tokens, it’s 131,072 × 70 KB = 9.2 GB, about 28 times smaller than MHA (262 ÷ 9.2).

##### Hybrid linear attention

A linear attention layer keeps a fixed-size state and updates it with each new token, so it doesn’t grow with the conversation. Hybrid models keep full attention in some layers, for example, one layer in four.

| Date | Development |
| --- | --- |
| June 2020 | Linear attention |
| February 2021 | Delta rule for linear attention |
| December 2023, May 2024 | Mamba, Mamba-2 |
| May 2024 | Jamba |
| December 2024 | Gated DeltaNet |
| September 2025 | Qwen3-Next: gated DeltaNet and full attention |
| October 2025 | Kimi Linear: KDA and MLA |
| 2026 | Kimi K3, Qwen3.8 and Nemotron 3 use hybrid designs |

##### Sparse attention

Here, the system still keeps the MLA latent for every earlier token, but a small indexer scores them first. Full attention then runs on only the 2,048 highest-scoring tokens.

| Date | Development |
| --- | --- |
| February 2025 | Native Sparse Attention (NSA) |
| September 2025 | DeepSeek Sparse Attention (DSA) in DeepSeek-V3.2-Exp |
| 2026 | GLM-5.x, Mistral Large 4 and others use it |

##### Compressed attention

Why store an entry for every token? Compressed attention merges a group of tokens into a single entry.

### The 2026 landscape

| Model or design | Mechanism | KV cache for each token |
| --- | --- | --- |
| MHA (Kimi K2 dimensions) | 64 key-value heads | about 2,000 KB |
| GQA, 8 groups | 8 key-value heads | 250 KB |
| MiniMax-M3 | Block-sparse GQA | 123 KB |
| Qwen3.8 | 69 gated DeltaNet and 23 GQA layers | 94 KB |
| GLM-5.2 | MLA and DSA, 78 layers | 90 KB |
| MLA (our calculation) | 512 + 64 numbers, 61 layers | 70 KB |
| Mistral Large 4 | MLA and DSA, shared layers, FP8 | 36 KB |
| MQA | 1 key-value head | 31 KB |
| Kimi K3 | 69 KDA and 24 MLA layers | 28 KB |
| Nemotron 3 Ultra | 48 Mamba-2 and 12 GQA layers | 12 KB |
| DeepSeek V4-Pro | Compressed and sparse | 4.9 KB |
| DeepSeek V4.1-Flash | Compressed and sparse, FP8/FP4 | 0.9 KB |

Hybrid models also keep a small fixed state for each user. Going from 2,000 KB to 0.9 KB is a reduction of more than 2,000 times.

## KV Cache Memory Management: PagedAttention

GPUs manage cache memory in blocks. Imagine a tiny one with room for 48 tokens, arranged as 12 blocks of 4.

Three users show up:

- User A: “The cat sat on the mat it purrs” (8 tokens)
- User B: “Hi, hello there!” (4 tokens)
- User C: “Why is the sky blue? Air scatters blue light.” (12 tokens)

The server can’t know how long each answer will be, so older engines reserved 16 slots (4 blocks) per request. The three users filled only 8 + 4 + 12 = 24 of the 48 slots, yet memory counted as full and a fourth request had to wait.

![PagedAttention|900](/images/blogs/model-serving/paged-attention.png)

**PagedAttention** (2023, from the vLLM researchers) hands out a block only when a request needs it. Another mechanism **RadixAttention** lets requests that start with the same tokens share blocks. Despite their names, both manage memory and leave the attention math alone.

## Model Parallelism

The model doesn’t fit on one GPU, so you have to cut it up. You can do that in several ways: tensor, pipeline, expert, and data parallelism.

![Model Parallelism|900](/images/blogs/model-serving/model-parallelism.png)

### Tensor Parallelism

Tensor parallelism slices every weight matrix, so each GPU holds a piece of every layer. But how many parts are necessary?

We will use 64 layers for this calculation (Kimi K2 has 61).

- One layer needs 2,000 GB ÷ 64 = 31.25 GB (about 32 GB).
- If one GPU holds a part of all layers, it can give 80 GB ÷ 64 = 1.25 GB to each layer.
- The number of parts is 31.25 ÷ 1.25 = 25.
- One layer, cut into 25 slices of 1.25 GB, one slice for each GPU.
- All 25 GPUs read at the same time: 25 x 3.35 = 83.75 TB/s.

##### Memory bandwidth

Because all 25 GPUs read their pieces in parallel, you get 25 × 3.35 = 83.75 TB/s. Reading 2 TB still takes only 24 ms, which keeps time per token low.

##### Row split and Column split

Say a matrix `W` multiplies a vector `x`. You can cut `W` by rows or by columns.

![Row Split and Column Split|900](/images/blogs/model-serving/row-split-vs-column-split.png)

- **Row split:** each GPU calculates some complete output numbers. The system puts the parts together (concatenation).
- **Column split:** each GPU calculates a partial value for all output numbers. The system adds the partial values.

##### What production systems use and why?

Production systems use the column-wise split. The naming gets confusing here, because an MLP block has two steps:

1. The first step (`W_up` and `W_gate`) widens the vector. In one expert, it goes from 7,168 to 2,048 numbers, and each matrix is 2,048 × 7,168. The system splits the **output** side, which is a cut between rows in the drawing above. Libraries call this *column parallel* because they write the matrix the other way around.
2. Each GPU now has its own slice of the middle vector. The activation function works on one number at a time, so the GPUs don’t need to talk.
3. The second step (`W_down`, 7,168 × 2,048) brings the vector back to 7,168 numbers. The system splits the **input** side (between columns in the drawing), so each GPU uses the slice it already has.
4. Each GPU ends up with a partial output, and the GPUs add them together once.

> **Why do it this way?** 
> 
> It's because of Communication. This pairing needs only one sum for the whole MLP block. If you split each step independently, the GPUs would have to exchange data twice.

##### Attention heads

Splitting attention is easy in MHA, because each head has its own weight matrices. With 64 heads on 25 GPUs, 14 GPUs get 3 heads and 11 get 2 (14 × 3 + 11 × 2 = 64). MLA complicates this because the heads share the latent vector. In practice, systems use GPU counts that divide 64 evenly, such as 8.

##### Number of all-reduce operations

An **all-reduce** adds up the partial results from all GPUs and gives every GPU the total.

- Attention needs one per layer, because each GPU has output from only some of the heads.
- The MLP needs one per layer, after `W_down`.
- With Kimi K2’s 61 layers, that’s 2 × 61 = 122 all-reduces in every forward pass.

![All Reduce Operations|900](/images/blogs/model-serving/all-reduce-operations.png)

Each token vector holds 7,168 numbers × 2 bytes = 14 KB. NVLink connects GPUs within a server (about 900 GB/s), and InfiniBand connects servers (about 50 GB/s).

### Pipeline Parallelism

Pipeline parallelism gives each GPU whole layers. At about 32 GB per layer, one GPU holds two: GPU 0 takes layers 1 and 2, GPU 1 takes layers 3 and 4, and so on. The matrices stay intact. (This is a simplification, since 25 GPUs × 2 layers covers only 50 layers.)

The downside is that a token has to visit the GPUs one after another. Each reads up to 80 GB at 3.35 TB/s, which takes 24 ms. Across 25 stages, that’s 25 × 24 = 600 ms per token, compared with 24 ms for TP.

**Microbatching** keeps the stages busy: as soon as one batch leaves a stage, the next one moves in.

| Time step | GPU 0 | GPU 1 | GPU 2 |
| --- | --- | --- | --- |
| 1 | Batch A | no work | no work |
| 2 | Batch B | Batch A | no work |
| 3 | Batch C | Batch B | Batch A |

### Combining Tensor and Pipeline Parallelism

NVLink connects only 8 H100s, so tensor parallelism can’t span all 25 GPUs at full speed. The answer is to combine the two methods: 4 servers of 8 GPUs each, 32 GPUs in total.

| Quantity | Calculation | Result |
| --- | --- | --- |
| Layers in each server (PP) | 64 layers ÷ 4 servers | 16 layers |
| Part of one layer on one GPU (TP) | 31.25 GB ÷ 8 GPUs | 3.9 GB |
| Weights on one GPU | 16 × 3.9 GB | 62.5 GB |
| Free memory on one GPU | 80 − 62.5 | 17.5 GB |
| Data between two servers | 7,168 numbers × 2 bytes | 14 KB for each token |
| Read time in one server | 500 GB ÷ (8 × 3.35 TB/s) | 18.7 ms |
| Time for one token | 4 servers × 18.7 ms | 75 ms |

Each server holds 16 layers × 31.25 GB = 500 GB. The servers work one after another, so their times add up. The 75 ms figure is our own estimate and leaves out network delays.

![Comboning TP and PP|900](/images/blogs/model-serving/tp-pp.png)

### Expert Parallelism

A *mixture-of-experts* (MoE) model swaps the single MLP in a layer for many small ones, called **experts**. Ours has 384 per MoE layer. A **router** scores all of them for each token, and the token uses just 8.

That’s how a model can have a huge number of parameters but relatively few **active parameters** per token. Expert parallelism (EP) places different experts on different GPUs and leaves the attention weights unsplit.

##### Size of one Expert

One expert has three matrices (`W_up`, `W_gate`, and `W_down`), each with 2,048 × 7,168 numbers. That’s 3 × 2,048 × 7,168 × 2 bytes = 88 MB.

All the experts together take 384 × 60 MoE layers × 88 MB, or about 2,028 GB. The shared weights add about 24 GB.

##### Layout on 64 GPUs

With 64 GPUs, each one holds 384 ÷ 64 = 6 experts from every MoE layer, plus its own copy of the shared weights.

![Expert Layout|900](/images/blogs/model-serving/expert-layout.png)

##### Memory of one GPU

Experts take 6 × 60 × 88 MB = 31.7 GB per GPU, which leaves 80 − 24 − 31.7 = 24.3 GB free.

![Memory of one GPU|900](/images/blogs/model-serving/memory-of-one-gpu.png)

The system keeps about 2 TB in memory, but each token reads only about 64 GB: Kimi K2’s 32 billion active parameters × 2 bytes.

#### Journey of a token

Let's follow a token that’s being processed on GPU 17:

1. GPU 17 runs attention with its local `W_Q`, `W_K`, and `W_V` matrices.
2. The router produces 384 scores and picks the top 8 experts.
3. The engine looks up which GPUs hold those experts.
4. GPU 17 sends them the token vector (7,168 numbers).
5. Those GPUs do the math, and GPU 17 adds up the results.

![Journey of a token|900](/images/blogs/model-serving/journey-of-a-token.png)

EP has its costs. You still have to store every expert, data has to travel between GPUs, and some experts can get far busier than others.

### Data Parallelism

Data parallelism (DP) copies weights onto many GPUs, and each copy serves different requests. The 24 GB of shared weights in the previous layout work this way.

| Method | What it divides | Communication | Main cost |
| --- | --- | --- | --- |
| TP | Matrices and heads | All-reduce in each layer | Delay of synchronization |
| PP | Layers | Stage to stage | Slow single token |
| EP | Experts | Send and collect | Network and load balance |
| DP | Requests | Small | Copies of weights |

### What production uses

In this table, the numbers under TP, PP, EP, and DP show how many GPUs share each kind of split.

| Deployment | GPUs | TP | PP | EP | DP | Prefill and decode | Wire (GPU connection) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kimi K2, one server (vLLM) | 8 × H200 | 8 | none | none | none | Same GPUs | NVLink 4 |
| DeepSeek-V3 prefill unit (report, December 2024) | 32 × H800 | 4 (attention) | none | 32 | 8 | Own pool | NVLink and InfiniBand |
| DeepSeek-V3 decode unit | 320 × H800 | 4 (attention) | none | 320 | 80 | Own pool | NVLink and InfiniBand |
| DeepSeek live decode (February 2025) | 144 × H800 | none | none | 144 | 144 | Own pool | NVLink and InfiniBand |
| Kimi K2 cluster (SGLang, July 2025) | 128 × H200 | none | none | Wide, 96 spare experts | yes | 4 + 12 nodes | NVLink and RDMA |
| DeepSeek-R1, one rack (SGLang, 2025) | 56 × GB200 | none | none | 48 | yes | 2 + 12 nodes | NVLink 5 only |

> The pattern is clear. A single server can get by with TP alone. A cluster uses DP for attention and EP for experts, and it gives prefill and decode their own GPUs. None of these deployments use PP.

## Scheduling

Picture a food-delivery support bot during the lunch rush. Each request has 2,000 input tokens and 100 output tokens.

| Part | Calculation | Time |
| --- | --- | --- |
| Prefill | 2,000 tokens × 0.081 ms | 0.16 s |
| Decode | 100 tokens × 24 ms per token | 2.4 s |
| One request | 0.16 + 2.4 | 2.56 s |

The simplest scheduler is **first come, first served**, one request at a time. Customer 1 finishes at 2.56 s and customer 2 at 2 × 2.56 = 5.12 s. Customer 300 waits until 300 × 2.56 = 768 s, or 12.8 minutes.

### Continuous Batching

A decode step spends 24 ms reading weights, and one token needs 0.081 ms of compute. That leaves room for 24 ÷ 0.081 = 295 users in each step. Think of a bus with 295 seats that leaves every 24 ms.

##### Decode stage: what 295 users see

- Each step gives all 295 users one new token.
- Their first decode token arrives after 184 ms (162 ms prefill + 24 ms decode), all at the same moment.
- Another token follows every 24 ms.
- Token 100 arrives after 100 × 24 ms = 2.4 s for all 295.

That counts decode only. Each user also needs a prefill before the first token appears.

##### Prefill for 300 users

Prefill time for all prompts: 300 users × 2,000 tokens × 0.081 ms = 48.6 s.

##### Total time

| Method | Calculation | Last user finishes |
| --- | --- | --- |
| One at a time | 300 × 2.56 s | 768 s |
| Continuous batching | 48.6 s prefill + 2.4 s decode | about 51 s |

That’s about 15 times faster (768 ÷ 51). This rough estimate puts all 300 users in one decode group. In reality, only 295 fit, so 5 wait for a free seat.

#### Static vs Continuous

With **static batching**, a group stays together until every answer is done. If the answers take 5, 3, 10, 2, 25, 10, 2, and 1 seconds, the group leaves at 25 s, and finished seats sit empty in the meantime.

With **continuous batching**, a finished user leaves and a new one takes the seat at the very next step.

![Continuous Batching|900](/images/blogs/model-serving/continuous-batching.png)

### Chunked Prefill

While 300 customers are receiving answers, a restaurant partner pastes in a 20,000-token menu. Its prefill takes 20,000 × 0.081 ms = 1.6 s, and everyone else’s answer freezes.

The fix is to cut the prompt into 70-token chunks. Each decode step then handles 295 decode tokens plus 70 prompt tokens.

- Step time: (295 + 70) × 0.081 ms = about 30 ms, not 24 ms.
- Number of chunks: 20,000 ÷ 70 = about 286.
- Time for the long prompt: 286 × 30 ms = about 8.6 s, not 1.6 s.

> **It’s a trade:** everyone else sees a slight delay, and the person with the long prompt waits longer.

![Chunked Prefill|900](/images/blogs/model-serving/chunked-prefill.png)

### What if memory fills up?

The KV cache can fill up, so the scheduler has three jobs:

1. **Admission check.** A new chat of this size needs 125 blocks for the prompt and 7 blocks for the reply. The scheduler admits it only if these blocks are free. If not, the chat waits.
2. **Running batch.** Up to 295 chats run. Each chat takes one more block after each 16 tokens.
3. **Out of blocks.** If a chat needs a block and no block is free, the scheduler pauses the newest or lowest-priority chat. It releases that chat’s blocks.

There is a possibility, you can run out of memory while seats are still empty. Say a GPU sets aside 16 GB for chats.

| Quantity | Calculation | Result |
| --- | --- | --- |
| Size of one block | 16 tokens × 70 KB | 1.1 MB |
| Blocks on the GPU | 16 GB ÷ 1.1 MB | about 14,200 |
| Blocks for a 2,000-token prompt | 2,000 ÷ 16 | 125 |
| Blocks for a 100-token reply | 100 ÷ 16, rounded up | 7 |
| Chats with space for the reply | 14,200 ÷ 132, rounded down | 107 |
| Chats with space for prompts only | 14,200 ÷ 125, rounded down | 113 |
| Spare blocks with 113 chats | 14,200 − 113 × 125 | 75 |
| New blocks in each step | 113 chats ÷ 16 tokens | about 7 |
| Time until no block is free | 75 ÷ 7 = 11 steps × 24 ms | 0.26 s |

So the scheduler admits 107 chats, not 113.

![Seats free, Memory full|900](/images/blogs/model-serving/seats-free-memory-full.png)

> **What happens to a paused chat?** 
> 
> The system can move its cache to the computer’s regular RAM (2,000 tokens × 70 KB = 140 MB, a few milliseconds), or drop it and recompute it later.

### Which request goes first?

| Policy | Rule | Who gets the advantage | Who has the disadvantage |
| --- | --- | --- | --- |
| First come, first served | Order of arrival | The first in line | All users behind a large account |
| Priority | Paid tiers go first | Paying users | Free users at busy times |
| Fair share | The user with the fewest tokens goes first | All except the large account | Heavy users (this is intentional) |
| Deadline aware | The nearest deadline goes first | Urgent requests | Requests that cannot meet the deadline are removed |

If you’ve ever seen a “server is busy” message, it might have come from this layer.

### Prefill/Decode Disaggregation

The two phases want such different things, large systems split GPUs into a **prefill pool** and a **decode pool**.

|  | Prefill | Decode |
| --- | --- | --- |
| Limit | Compute | Read of weights |
| Type of work | Large groups of thousands of tokens | One token at a time, steady |
| What the user sees | Wait for the first word | Time between words |
| Best batch | A few prompts | As many chats as memory permits |

Here’s the path of one message:

1. A router sends the message to the prefill pool.
2. The prefill pool reads the prompt: 0.16 s.
3. The system moves the KV cache to the decode pool: 2,000 tokens × 70 KB = 140 MB. At about 50 GB/s, this takes about 3 ms.
4. The decode pool writes 100 tokens: 100 × 24 ms = 2.4 s.

You see the first word after about 0.2 s (0.16 s + 3 ms + 24 ms) and the full reply after about 2.6 s.

### What serving stacks do

| Stack | Continuous batching | Long prompts | Memory full | Who goes first | Two pools | Routing by cache |
| --- | --- | --- | --- | --- | --- | --- |
| **vLLM** (engine; used for the Kimi K2 run) | Yes | Chunked, on by default: replies first, then prompt chunks | Pauses the chat and reads it again later | Arrival order; priority is optional | With llm-d or Dynamo | One server keeps a prefix cache |
| **SGLang** (engine; Kimi K2 on 128 H200s) | Yes | Chunked: chunk size is a setting | Removes the request and runs it again later | Arrival order, longest cached prefix, or priority | Yes (Kimi K2: 4 + 12 nodes) | Yes: default of its router |
| **NVIDIA Dynamo** (layer above vLLM, SGLang, TensorRT-LLM) | Done by the engine below | Done by the engine below | Done by the engine below | SLA planner: changes pool sizes to meet first-token and per-token targets | Yes | Yes: router that knows the KV cache |
| **llm-d** (Kubernetes layer above vLLM) | Done by the engine below | Done by the engine below | Done by the engine below | Priority queues and fair share; drops requests that would miss the deadline | Yes | Yes: first token 2 times faster than round robin |
| **Mooncake** (platform of Moonshot, behind Kimi) | Not described in the paper summary | Not described | Not described | Deadline-aware scheduler; rejects early when overloaded | Yes | Yes: cache also in RAM and SSD |
| **DeepSeek system** (V3 and R1, February 2025 overview) | Not published | Not published | Not published | Three load balancers: prefill, decode and experts | Yes | Not published |

In short, engines handle batching, long prompts, and memory. The layers above them add deadlines, fairness, separate pools, and routing.

> **Scheduling in six lines**
> - One at a time: a queue of 12.8 minutes and an almost idle machine.
> 
> - Continuous batching: serves 295 users at one time.
> - Chunked prefill: reads long prompts in pieces, so replies do not stop.
> - Admission and preemption: manage memory blocks.
> - Policies: decide who goes first.
> - Disaggregation: reading and writing get their own GPUs.

## Quantization

So far, every parameter has taken 2 bytes. Use fewer bits and everything gets smaller.

| Format | Bytes for each parameter | Size of 1 trillion parameters | Minimum H100s for weights | Use |
| --- | --- | --- | --- | --- |
| BF16 | 2 | 2 TB | 25 | Baseline; rare at this scale |
| FP8 | 1 | 1 TB | 13 (1,000 ÷ 80 = 12.5) | Hopper and Blackwell GPUs; DeepSeek-V3 |
| INT4, weights only | 0.5 | 0.5 TB | 7 (500 ÷ 80 = 6.25) | Kimi K2 Thinking |
| FP4 (NVFP4, MXFP4) | about 0.5 | about 0.55 TB | 7 | Blackwell; gpt-oss uses MXFP4 |

You win twice: with half the bytes, each decode step reads half as much, and you free memory for the KV cache. The risk is lower accuracy. 

> Thinking Machines Lab trained a model in 4-bit.

## Kernels: The last mile

A **kernel** is a program that runs on the GPU. Good kernels get you close to what the hardware can actually do.

| Method | What it does |
| --- | --- |
| FlashAttention | Calculates attention in small tiles in fast on-chip memory (SRAM). The full N×N score table does not go to HBM. |
| FlashMLA, FlashInfer | Attention kernels for decode, made for paged and latent caches |
| Grouped expert GEMMs (for example DeepGEMM) | Runs many small expert matrix multiplications in one start |
| CUDA graphs | Records the decode step one time and repeats it. This removes the start cost of each kernel. |
| Overlapped scheduler | The CPU plans step t+1 while the GPU does step t |
| KV offload | Moves prefix caches that are not in use to CPU memory or SSD. It loads them again when necessary. |

## What is waiting on what

If you remember one thing, make it this question: what’s waiting on what?

- Compute waits on memory, so batch requests.
- Users wait on other users, so chunk long prompts and schedule carefully.
- Memory sits reserved but unused, so hand out blocks as you need them.

>These are back-of-the-envelope estimates for a dense model, without network or software delays. An MoE model reads only part of its weights for each token, so real timings differ.
