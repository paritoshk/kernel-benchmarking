# Kernel Benchmark Analysis

## TL;DR
**SDPA achieves 234 TFLOPS (7.7x faster) at seq=4096 vs 30 TFLOPS for standard attention.**

---

## Key Findings

| Metric | Standard | SDPA | Delta |
|--------|----------|------|-------|
| Peak TFLOPS | 32 | 234 | **+7.3x** |
| Latency @4096 | 9.2ms | 1.2ms | **-87%** |
| Memory @4096 | 4.1GB | 0.16GB | **-96%** |

---

## Scaling Behavior

```
Seq Length    Standard    SDPA      Speedup
   512         26 TF      84 TF       3.2x
  1024         32 TF     144 TF       4.4x
  2048         32 TF     209 TF       6.5x
  4096         30 TF     234 TF       7.7x  ← Peak
```

**Insight**: Speedup increases with sequence length due to SDPA's O(N) memory vs O(N²).

---

## Visualizations

![Pareto Frontier](results/analysis/pareto_frontier.png)
*SDPA dominates the throughput-memory frontier.*

![Scaling Heatmap](results/analysis/scaling_heatmap.png)
*Joint seq × batch scaling shows SDPA maintains efficiency.*

![Efficiency](results/analysis/efficiency_distribution.png)
*SDPA reaches 24% of H100 peak (vs 3% for standard).*

---

## Why SDPA Wins

**Same math, radically different memory access.**

### Standard PyTorch
```python
scores = Q @ K.T / sqrt(d)  # Materializes full NxN matrix in HBM
attn = softmax(scores)       # HBM read/write
output = attn @ V            # Another HBM round-trip
```
→ **3 kernel launches, O(N²) memory, slow HBM access**

### SDPA (Flash Attention backend)
```python
output = F.scaled_dot_product_attention(Q, K, V)  # Fused kernel
```
→ **1 kernel, O(N) memory, fast SRAM tiling**

| Factor | Standard | SDPA |
|--------|----------|------|
| Memory complexity | O(N²) | O(N) |
| Kernel launches | 3 | 1 |
| Memory tier | HBM (2 TB/s) | SRAM (33 TB/s) |

**Result**: Same computation, 7.7x faster by keeping data in fast on-chip SRAM.

---

## Recommendations

1. **Always use SDPA** - 7.7x faster, 96% less memory
2. **Increase batch at long seqs** - Better hardware utilization
3. **FP16 sufficient** - No precision loss observed
