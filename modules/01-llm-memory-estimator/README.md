# 01 · LLM GPU memory & KV-cache estimator

**Question it answers:** *Will this model fit on this GPU, and how many concurrent
requests can it actually serve at my context length?*

Most "will it fit" checks stop at `params × bytes`. In production the binding
constraint is usually the **KV cache**, because it grows with
`batch × context_length` and decides your real concurrency, and therefore your
cost per token.

## Memory model

Per GPU, with tensor-parallel degree `tp`:

```
weights   = params × bytes(weight_dtype) / tp
kv/token  = 2 × layers × kv_heads × head_dim × bytes(kv_dtype) / tp
budget    = gpu_mem × gpu_memory_utilization − weights − runtime_overhead
max_seqs  = ⌊ budget / (kv/token × context_len) ⌋
```

This matches how paged-attention engines such as vLLM size the KV-cache pool:
weights load first, a slice is reserved for activations, CUDA graphs and the
CUDA context, and the rest becomes KV blocks.

The model accounts for:
- **GQA/MQA**: uses `kv_heads`, not `attn_heads`. This is why Llama-3 8B needs
  128 KiB/token instead of 512 KiB.
- **Tensor parallelism**: KV heads shard across ranks and are replicated when
  `tp > kv_heads`.
- **Quantization**: separate dtypes for weights (`int4`/`fp8`/`bf16`) and the KV
  cache (`fp8` KV halves cache memory).

## Usage

```bash
python memest.py --model llama-3.1-8b --gpu a100-80 --context 8192
```
```
llama-3.1-8b on a100-80 (tp=1)
  weights / GPU        :    14.96 GiB
  KV cache / token     :    128.0 KiB
  KV cache / sequence  :     1.00 GiB
  KV budget / GPU      :    55.54 GiB
  max tokens in cache  :  455,007
  max concurrent seqs  :       55
```

Find the smallest TP degree for each GPU type:

```bash
python memest.py --model llama-3.1-70b --sweep --context 8192
```
```
gpu         min tp  max seqs
t4               -         0
a10g             8        11
l4               8        11
a100-40          4         2
l40s             4        14
a100-80          2         3
h100-80          2         3
h200             2        47
b200             1        11
```

## Takeaways
- A 70B model at TP=2 on H100s fits, but only serves **3** concurrent 8k-token
  requests. That is technically deployable and practically useless. Use TP=4 or
  fp8 KV.
- H200's extra 61 GiB goes almost entirely to KV cache, which gives about 15× the
  concurrency of an H100 at the same TP. For long-context serving, memory
  capacity matters more than FLOPs.
- `--kv-dtype fp8` doubles concurrency for a small accuracy cost. It is usually
  the cheapest capacity win available.

## Limitations
These are estimates. Activation peaks, CUDA-graph capture, the vocab/logits
buffer and allocator fragmentation are folded into a flat `overhead_gib`
(default 1.5 GiB). Validate against `nvidia-smi` and the engine's reported
KV-cache size before you commit to capacity numbers.
