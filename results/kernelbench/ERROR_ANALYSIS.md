# KernelBench Error Analysis

## Logic Error Breakdown

### CUDA Backend
- **Total Logic Errors**: 35/84 compiled kernels (42%)
- **Common Issues**:
  - Output mismatch (numerical precision)
  - Average max difference: ~20
  - Examples: Problems 13 (diff: 69.4), 50 (diff: 4.1), 44 (diff: 0.48)

### Triton Backend  
- **Total Logic Errors**: 66/98 compiled kernels (67%)
- **Common Issues**:
  - Output mismatch (numerical precision)
  - Average max difference: ~400 (much higher than CUDA)
  - Examples: Problems 4 (diff: 2044), 6 (diff: 556), 2 (diff: 1.5)

## Root Causes

### 1. Numerical Precision Issues (Most Common)
- **Symptom**: Output mismatch with moderate to large differences
- **Cause**: LLM uses wrong dtype, incorrect casting, or accumulation errors
- **CUDA vs Triton**: Triton has larger errors → suggests block reduction bugs

### 2. Tensor Indexing Errors
- **Symptom**: Completely wrong outputs or crashes
- **Cause**: Off-by-one errors, wrong stride calculations, boundary conditions
- **Evidence**: Some problems have "Unknown" correctness issues

### 3. Reduction Operation Bugs
- **Symptom**: Very large differences (>100)
- **Cause**: Incorrect tiling/blocking in reductions, missing synchronization
- **Triton Impact**: Higher due to manual SRAM management

## Comparison: CUDA vs Triton

| Metric | CUDA | Triton |
|--------|------|--------|
| **Compile Rate** | 85% | 99% |
| **Correctness** | 49% | 32% |
| **Logic Error Rate** | 42% | 67% |
| **Avg Error Magnitude** | ~20 | ~400 |

**Insight**: Triton compiles better (cleaner syntax checking) but produces more incorrect kernels. CUDA kernels that compile are more likely to be correct.

## Why Triton Has More Logic Errors

1. **Manual Memory Management**: SRAM tiling requires careful bounds checking
2. **Synchronization**: `tl.dot()` and reduction ops need proper barriers
3. **Type Handling**: Triton's type system less forgiving than CUDA's implicit casts
4. **LLM Training Data**: Likely less Triton code in training data vs CUDA

## Recommendations

1. **For CUDA**: Focus on improving compilation (add better error handling)
2. **For Triton**: Add validation prompts for numerical correctness
3. **Both**: Include test cases in prompt to guide LLM toward correct solutions
