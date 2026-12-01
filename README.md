# Kimi-K3.1-Pro-CYBER-JANGT — 4× NVIDIA DGX Spark (`SM12.1a`) Runtime

Standalone SGLang runtime overlay for serving **[`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT)** (`405.93 GB`, 93 layers, Full Vision `MoonViT-V2`, bundled `dflash2/` speculative drafter) across **4× NVIDIA DGX Spark (`GB10`, `SM12.1a`, `128 GB` unified LPDDR5X each)** over a switchless **200GbE ConnectX-7** clockwise 1-hop ring.

## Hardware & Software Requirements

- **Nodes:** 4× NVIDIA DGX Spark (`aarch64`, Grace + GB10 `SM12.1a`, 128 GB UMA per node)
- **Interconnect:** Switchless 4-HCA 200GbE ConnectX-7 ring (`rk2 -> rk3 -> rk4 -> rk1`)
- **Base Container:** `lmsysorg/sglang:hy4`
- **Model Weights:** `dealignai/Kimi-K3.1-Pro-CYBER-JANGT` synced identically to `${HOME}/models/Kimi-K3.1-Pro-CYBER-JANGT` on all 4 nodes (including `dflash2/`)

## Quick Start

```bash
git clone https://github.com/jjang-ai/kimi-k3.1-dealign-dgx-spark.git
cd kimi-k3.1-dealign-dgx-spark

# 1. Interactive Single-Stream + Adaptive DFlash2 + Full Vision (DEFAULT)
bash scripts/launch_kimi_spark.sh start 4x-kimi-dflash2-vl

# 2. Interactive Single-Stream + DFlash2 (Text-Only, Maximum Speculative Context)
bash scripts/launch_kimi_spark.sh start 4x-kimi-dflash2-text

# 3. High-Concurrency Pure Autoregressive + Full Vision (Up to 256K FP8 KV Context)
bash scripts/launch_kimi_spark.sh start 4x-kimi-ar-vl

# 4. Strict Native Q8/Q6 Precision Mode
KIMI_ONLINE_NVFP4=0 bash scripts/launch_kimi_spark.sh start 4x-kimi-dflash2-vl

# Check cluster status or stop all ranks
bash scripts/launch_kimi_spark.sh status
bash scripts/launch_kimi_spark.sh stop
```

## OpenAI-Compatible API Usage

By default the HTTP endpoint listens on the ring head node (`http://10.10.100.2:8000/v1`):

```bash
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kimi-k3.1-pro-cyber-jangt",
    "messages": [{"role": "user", "content": "Implement a lock-free MPSC ring buffer in C++20."}],
    "max_tokens": 1024,
    "temperature": 0.0,
    "chat_template_kwargs": {"thinking": false}
  }'
```

For extended reasoning (`low`, `high`, `max`):

```json
{
  "temperature": 0.6,
  "top_p": 0.95,
  "presence_penalty": 0.2,
  "chat_template_kwargs": {"thinking": true, "thinking_effort": "high"}
}
```

## Configuration Overrides

All parameters in `scripts/launch_kimi_spark.sh` can be overridden via environment variables:

| Variable | Default | Description |
|---|---|---|
| `HOSTS` | `"rk2 rk3 rk4 rk1"` | Clockwise 1-hop 200GbE ring host order |
| `MODEL_HOST` | `${HOME}/models/Kimi-K3.1-Pro-CYBER-JANGT` | Local path to model bundle on each node |
| `DFLASH_DRAFT_TOKENS` | `5` | Draft block width (`5`..`8`) |
| `RAGGED_VERIFY_MODE` | `static` | `static` or `compact` confidence-scheduled verify |
| `KIMI_ONLINE_NVFP4` | `all` | `all`, `attn`, or `0` (native Q8/Q6) |
| `CTX_OVERRIDE` | Profile default | Override `--context-length` |
| `MAXREQ_OVERRIDE` | `1` (`dflash2`) / `8` (`ar`) | Max concurrent running requests |

## License

Apache License 2.0 (`LICENSE`). Model weights are governed by the license in [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT).
