# KernelBench Evaluation Results

## H100 Level 1 Evaluation Summary

### CUDA Backend
- **Model**: Claude Sonnet 4 (`claude-sonnet-4-20250514`)
- **Problems Evaluated**: 99/100
- **Compiled**: 84/99 (85%)
- **Correct**: 49/99 (49%)
- **Pass Rate**: 49%

### Triton Backend
- **Model**: Claude Sonnet 4 (`claude-sonnet-4-20250514`)
- **Problems Evaluated**: 100/100
- **Compiled**: 0/100 (0%)
- **Correct**: 0/100 (0%)
- **Pass Rate**: 0%
- **Error**: `@jit functions should be defined in a Python file`

## Analysis

### CUDA Backend Results
**Strengths:**
- 85% compilation rate shows LLM can generate valid CUDA C++ code
- 49% correctness on compiled kernels
- Successfully handles complex memory management and kernel launches

**Issues:**
- ~15% fail to compile (syntax errors, missing headers, type mismatches)
- ~36% of compiled kernels fail correctness checks (logic errors, race conditions)

### Triton Backend Results
**Critical Issue:**
All Triton kernels failed due to LLM generating inline code using `exec()` or string evaluation, but Triton's `@jit` decorator requires functions to be defined in actual Python files, not dynamically evaluated code.

**Fix Required:**
Modify prompt to generate file-based Triton kernels or use a differenteval strategy that writes generated code to files before importing.

## Files
- `cuda_eval_results.json` - Full CUDA evaluation results (99 problems)
- `triton_eval_results.json` - Full Triton evaluation results (100 problems)
- `cuda_eval_partial.json` - Partial CUDA results from earlier run (18 problems)
