# KernelBench Integration Quick Start

## Prerequisites
- SSH access configured: `~/.ssh/config` has `lambda-kernelbench` alias
- API keys in remote environment (OPENAI_API_KEY, ANTHROPIC_API_KEY)
- H100 GPU available

## 🚀 Step-by-Step Execution

### Step 1: Setup Remote Environment (5 min)
```bash
# Run full setup on H100 machine
bash scripts/remote_setup.sh
```

**This does:**
- Clones KernelBench
- Installs dependencies (triton, openai, anthropic)
- Downloads baseline dataset
- Verifies GPU and API keys
- Tests with sample problem

**Expected output:**
```
✓ NVIDIA H100 PCIe detected
✓ OPENAI_API_KEY set (51 chars)
✓ ANTHROPIC_API_KEY set (108 chars)
✓ Dataset downloaded
✓ Test problem passed
```

---

### Step 2: Sync Problem Definitions (1 min)
```bash
# Upload our 5 custom problems to remote
bash scripts/sync_to_remote.sh
```

**This uploads:**
- Custom benchmark code (benchmarks/)
- 5 new problem definitions (kernelbench_problems/level_4_problems.json)
- Scripts and configs

---

### Step 3: Run Parallel LLM Experiments (2-3 hours)
```bash
# Generate + evaluate with 3 LLMs in parallel
bash scripts/run_parallel_experiments.sh
```

**This launches 45 jobs in parallel:**
- 5 problems × 3 models × 3 samples = 45 generations
- Models: GPT-4 Turbo, Claude Opus 4, Claude Sonnet 3.5
- Each generates Triton kernel code
- Evaluates correctness + performance on H100

**Progress tracking:**
```bash
# SSH in and monitor
ssh lambda-kernelbench "tail -f ~/kernelbench-workspace/KernelBench/experiments/*.log"
```

**Expected duration:**
- Generation: ~30-45 min (parallel API calls)
- Evaluation: ~60-90 min (sequential on GPU)
- Total: ~2-3 hours

---

### Step 4: Sync Results Back (2 min)
```bash
# Download all results to local
bash scripts/sync_from_remote.sh
```

**Downloads:**
- Generated code: `results/generations/`
- Evaluation metrics: `results/kernelbench/`
- Logs and analysis: `results/experiments/`

---

### Step 5: Generate Comparative Analysis (30 min)
```bash
# Compare LLM vs expert implementations
python scripts/analyze_llm_vs_expert.py \
    --kernelbench-results results/kernelbench/ \
    --expert-results results/attention/ \
    --output results/final_analysis/
```

**Generates:**
- Performance comparison tables
- Pass@k correctness curves
- Fast_p speedup distributions
- Winner analysis by problem
- Cost-benefit analysis

---

## 📊 What Gets Measured

### Per Problem, Per Model:
| Metric | Description |
|--------|-------------|
| **pass@3** | Did any of 3 samples produce correct output? |
| **fast_1.0** | % samples correct AND ≥1.0× baseline speed |
| **fast_1.5** | % samples correct AND ≥1.5× baseline speed |
| **avg_speedup** | Mean speedup of correct samples |
| **best_speedup** | Best sample speedup |
| **cost** | API tokens × price |

### Overall:
- Which model wins on each problem?
- Which problems stump all LLMs?
- LLM vs expert performance gap
- Cost per successful kernel

---

## 🎯 Expected Results

### Hypothesis:
| Problem | Expert (TFLOPS) | GPT-4 | Claude Opus | Winner |
|---------|-----------------|-------|-------------|--------|
| Flash Attention | 234 | ~150? | ~180? | Expert |
| Fused Linear+GELU | ? | ? | ? | ? |
| Strided GEMM | ? | ? | ? | ? |
| LayerNorm | ? | ? | ? | ? |
| Sparse Attention | ? | ? | ? | ? |

### Research Questions:
1. Can LLMs write production-grade kernels?
2. Where do they fail? (architecture understanding? numerical issues?)
3. Is LLM generation cost-effective vs hiring experts?
4. Which LLM is best for kernel optimization?

---

## 🛠️ Troubleshooting

### API Rate Limits:
```bash
# Edit run_parallel_experiments.sh, increase sleep
sleep 5  # between API calls
```

### Out of Memory:
```bash
# Reduce batch size in test configs
# Edit kernelbench_problems/level_4_problems.json
"batch_size": 1  # instead of 4
```

### Generation Hangs:
```bash
# Check remote processes
ssh lambda-kernelbench "ps aux | grep python"

# Kill stuck jobs
ssh lambda-kernelbench "pkill -f generate_samples"
```

---

## 📁 Final File Structure

```
results/
├── kernelbench/
│   ├── exp_20250115_143022/     # Experiment ID
│   │   ├── gpt-4-turbo/
│   │   │   ├── problem_1_metrics.json
│   │   │   ├── problem_2_metrics.json
│   │   │   └── summary.json
│   │   ├── claude-opus-4/
│   │   └── claude-sonnet-3.5/
│   └── comparison_summary.csv
├── generations/
│   ├── gpt-4-turbo/
│   │   ├── problem_1_sample_0.py
│   │   ├── problem_1_sample_1.py
│   │   └── ...
│   └── ...
└── final_analysis/
    ├── llm_vs_expert_comparison.csv
    ├── pass_at_k_curves.png
    ├── speedup_distribution.png
    └── ANALYSIS_REPORT.md
```

---

## ⏱️ Total Timeline

| Phase | Duration | Hands-On | Cost |
|-------|----------|----------|------|
| Setup | 5 min | ✅ Yes | $0 |
| Sync | 1 min | ✅ Yes | $0 |
| Experiments | 2-3 hours | ❌ Background | $15-20 |
| Download | 2 min | ✅ Yes | $0 |
| Analysis | 30 min | ✅ Yes | $0 |
| **TOTAL** | **~3.5 hours** | **~40 min** | **$15-20** |

---

## 🚦 Execute Now

```bash
# All-in-one command sequence:
bash scripts/remote_setup.sh && \
bash scripts/sync_to_remote.sh && \
bash scripts/run_parallel_experiments.sh && \
bash scripts/sync_from_remote.sh && \
python scripts/analyze_llm_vs_expert.py
```

Or run step-by-step as documented above.

**Ready? Start with:**
```bash
bash scripts/remote_setup.sh
```
