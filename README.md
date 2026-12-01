# Kimi-K3.1-Pro-CYBER-JANGT — Native 4× NVIDIA DGX Spark (`SM12.1a`) Engine

Standalone native **C++20 / CUDA 13 (`SM12.1a`) + dual-200GbE `ibverbs` RDMA + Rust (`k3front`)** inference engine for **[`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT)** (`405.93 GB`, 93 layers, bundled 5-layer `dflash2/` speculative drafter) across **4× NVIDIA DGX Spark (`GB10`, `SM12.1a`, `128 GB` unified LPDDR5X-8533 each)**.

No Python, PyTorch, SGLang, vLLM, Triton, Docker, or NCCL is used in the serving path. The entire distributed runtime ships as three precompiled `aarch64` binaries (`bin/k3gb10_rank`, `bin/k3w_pack`, `bin/k3front` — `6.7 MB` total).

## Key Capabilities

- **`9.40 s` `O_DIRECT` Model Load (`13.3 s` Total Cold Boot):** Page-aligned `.k3w` rank containers (`91.72 GiB/Spark`) stream directly from NVMe into unified GPU memory at **`42.37 GB/s` aggregate** (`10.44 – 10.79 GB/s` per Spark).
- **Dual-Domain 200GbE ConnectX-7 `ibverbs` Ring:** Device-doorbell RDMA collectives (`TP=4` + `EP=4`) over the switchless clockwise 1-hop ConnectX-7 RoCEv2 ring, captured directly inside multi-stream CUDA Graphs alongside both the 93-layer target backbone and 5-layer `DFlash2` drafter.
- **Output-Lossless Adaptive `DFlash2` + `COPY=1` Speculative Decoding (`B = 1..4`):** Confidence-scheduled variable verification (`K ∈ {2..5}`), deterministic 4-gram suffix copy drafting (`COPY=1`), zero-rollback 69-layer KDA state staging, and distributed residual Gumbel-Max rejection sampling for exact target distribution parity at both `T = 0` and `T > 0`.
- **True `1,048,576` (`1M`) Zero-Cache-Duplication Context (`DCP = 4`):** Each of the 24 DSA Sparse-MLA layers shards compressed FP8 KV (`c_kv` + `index_k`, `pos % 4 == rank`) across the 4 Sparks with distributed Top-2048 indexer selection and `DFlash2` YaRN (`factor = 32.0`), sustaining **`19.89 tok/s` `DFlash2` (`11.72 tok/s` Pure AR) at `1,048,576` tokens** while keeping **`> 9.1 GiB` `MemAvailable` free per Spark**.

## Hardware & OS Requirements

- **Nodes:** 4× NVIDIA DGX Spark (`aarch64`, Grace CPU + GB10 `SM12.1a`, 128 GB unified memory each, CUDA 13.0 driver)
- **Interconnect:** Switchless 4-node dual-port 200GbE ConnectX-7 RoCEv2 ring (`ibverbs` / RDMA enabled)
- **Weights:** [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT) (including `tiktoken.model` and `dflash2/`)

## Quick Start

### 1. Configure Ring Topology

Copy `fleet.conf.example` to `fleet.conf` and set your 4 Spark management SSH IPs, RoCEv2 interface names, ring link IPs, and `.k3w` output paths:

```bash
git clone https://github.com/jjang-ai/kimi-k3.1-dealign-dgx-spark.git
cd kimi-k3.1-dealign-dgx-spark
cp fleet.conf.example fleet.conf
```

### 2. Pack Per-Rank `.k3w` Weight Containers (One-Time Step)

Converts the Hugging Face safetensors bundle + `dflash2/` drafter into 4096-byte page-aligned `O_DIRECT` `.k3w` shards (`91.72 GiB` per Spark) in parallel across all 4 nodes:

```bash
MODEL_DIR=~/models/Kimi-K3.1-Pro-CYBER-JANGT bash scripts/pack_weights.sh
```

### 3. Start / Stop the 4-Spark Cluster

```bash
# Boot all 4 k3gb10_rank daemons + k3front OpenAI HTTP/SSE server (cold-boots in ~13.5s)
MODEL_DIR=~/models/Kimi-K3.1-Pro-CYBER-JANGT bash scripts/start_cluster.sh

# Stop all ranks and frontend
bash scripts/stop_cluster.sh
```

## Measured Performance (`4× NVIDIA DGX Spark`, `GB10 SM12.1a @ 2502 MHz`)

### Boot, Cold Prefill & Interactive Generation (`max_batch = 4`)

| Metric / Workload | Measured Speed | Latency / Details |
|---|---:|---|
| **`O_DIRECT` NVMe Weight Load (`366.89 GiB`)** | **`42.37 GB/s`** | **`9.40 s`** max across 4 Sparks (`10.48 – 10.79 GB/s` per node) |
| **Total Cluster Cold Boot (`RDMA + Weights + 1M KV`)** | **`13.30 – 13.60 s`** | Ready to serve HTTP requests (`10.5+ GiB` RAM free/Spark) |
| **Raw Cold Prefill (`2,048` / `4,096` / `8,192` toks)** | **`480.1 / 468.7 / 435.4 tok/s`** | `0%` prefix cache, `TP=4` + `DCP=4` zero-duplication |
| **HTTP `16K` Cold Needle-in-a-Haystack (`DCP=4`)** | **`436.4 tok/s` prefill** | `100%` exact passkey retrieval over HTTP |
| **`B=1` `DFlash2 + COPY=1` Code Refactoring (`T=0`)** | **`33.05 tok/s`** | `28.38 tok/s` E2E over HTTP SSE |
| **`B=1` `DFlash2` Easy Code (TypeScript, `T=0`)** | **`32.72 tok/s`** | `29.87 tok/s` E2E over HTTP SSE (`100%` greedy-exact) |
| **`B=1` `DFlash2` Python Code (`T=0`)** | **`29.05 tok/s`** | `27.73 tok/s` E2E over HTTP SSE |
| **`B=1` `DFlash2` Extended Reasoning (`effort="high"`, `T=0.6`)** | **`23.33 tok/s`** | `22.40 tok/s` E2E over HTTP SSE |
| **`B=1` `DFlash2` Technical Prose (`T=0.6`)** | **`19.47 tok/s`** | `18.79 tok/s` E2E over HTTP SSE |
| **`B=1` Base Pure Autoregressive Decode** | **`14.25 tok/s`** | **`70.19 ms/tok`** across 93 layers (`~183 GB/s` sustained/Spark) |
| **`B=2` / `B=4` Batched Adaptive `DFlash2` (`T=0`)** | **`36.21 / 45.17 tok/s`** | Continuous batching (`max_batch = 4`) |

### Zero-Cache-Duplication `1M` Context Scaling (`DCP = 4`, `B = 1`)

| Context Length (`tokens`) | `DFlash2` Single-Stream (`tok/s`) | Pure AR Single-Stream (`tok/s`) | Pure AR Step (`ms/tok`) | Min `MemAvailable` Across 4 Sparks |
|---:|---:|---:|---:|---:|
| **`2,048` (`2K`)** | **`27.36 tok/s`** | `13.81 tok/s` | `72.39 ms` | `9.66 GiB` |
| **`131,072` (`128K`)** | **`30.07 tok/s`** | `13.56 tok/s` | `73.74 ms` | `9.52 GiB` |
| **`262,144` (`256K`)** | **`26.37 tok/s`** | `13.29 tok/s` | `75.26 ms` | `9.38 GiB` |
| **`524,288` (`512K`)** | **`26.56 tok/s`** | `12.70 tok/s` | `78.74 ms` | `9.27 GiB` |
| **`1,048,576` (`1M`)** | **`19.89 tok/s`** | `11.72 tok/s` | `85.36 ms` | **`9.12 GiB`** |

## OpenAI-Compatible HTTP/SSE API (`k3front`)

By default `k3front` listens on `RANK0_SSH:8000` (`http://10.10.100.2:8000`):

```bash
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K3.1-Pro-CYBER-JANGT",
    "messages": [{"role": "user", "content": "Implement a lock-free MPSC ring buffer in C++20."}],
    "max_tokens": 1024,
    "temperature": 0.0,
    "stream": true,
    "chat_template_kwargs": {"thinking": false}
  }'
```

For extended XTML reasoning (`low`, `high`, `max` — streams `reasoning_content` and `content` deltas separately):

```bash
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K3.1-Pro-CYBER-JANGT",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) + sqrt(3) is irrational."}],
    "max_tokens": 2048,
    "temperature": 0.6,
    "top_p": 0.95,
    "frequency_penalty": 0.05,
    "reasoning_effort": "high",
    "stream": true
  }'
```

Optional per-request JSON fields:

| Field | Default | Description |
|---|---|---|
| `use_dflash` | `true` | Enable `DFlash2` speculative decoding (`false` runs Pure AR) |
| `adaptive_dflash` | `true` | Confidence-scheduled adaptive verify width (`K ∈ {2..5}`) |
| `copy_draft` | `true` | Deterministic 4-gram suffix copy drafting (`COPY=1`) on `B=1` |
| `reasoning_effort` | `"max"` (when `thinking: true`) | `"none"`, `"low"`, `"high"`, or `"max"` |
| `frequency_penalty` | `0.0` | Recommended `0.05` when running `temperature >= 0.6` long reasoning |

## License

Apache License 2.0 (`LICENSE`). Model weights are governed by the license in [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT).
