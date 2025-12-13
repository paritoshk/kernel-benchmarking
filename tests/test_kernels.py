"""
Correctness tests for kernel implementations.
Verifies all implementations produce identical outputs within tolerance.
"""
import pytest
import torch


# Skip if CUDA not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


class TestAttentionCorrectness:
    """Test attention implementations produce correct outputs."""
    
    @pytest.fixture
    def attention_inputs(self):
        """Create standard attention inputs."""
        torch.manual_seed(42)
        batch, heads, seq_len, head_dim = 2, 4, 128, 64
        
        q = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        k = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        v = torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        
        return q, k, v
    
    def test_standard_vs_sdpa(self, attention_inputs):
        """Standard attention should match SDPA output."""
        from benchmarks.attention.standard_pytorch import standard_attention
        from benchmarks.attention.sdpa import sdpa_attention
        
        q, k, v = attention_inputs
        
        out_standard = standard_attention(q, k, v, causal=False)
        out_sdpa = sdpa_attention(q, k, v, causal=False)
        
        # Allow some tolerance for numerical differences
        torch.testing.assert_close(out_standard, out_sdpa, rtol=1e-2, atol=1e-2)
    
    def test_standard_vs_flash(self, attention_inputs):
        """Standard attention should match Flash Attention output."""
        from benchmarks.attention.standard_pytorch import standard_attention
        from benchmarks.attention.flash_attention import flash_attention_2, is_flash_attn_available
        
        if not is_flash_attn_available():
            pytest.skip("Flash Attention not installed")
        
        q, k, v = attention_inputs
        
        out_standard = standard_attention(q, k, v, causal=False)
        out_flash = flash_attention_2(q, k, v, causal=False)
        
        torch.testing.assert_close(out_standard, out_flash, rtol=1e-2, atol=1e-2)
    
    def test_causal_masking(self, attention_inputs):
        """Test causal masking works correctly."""
        from benchmarks.attention.standard_pytorch import standard_attention
        from benchmarks.attention.sdpa import sdpa_attention
        
        q, k, v = attention_inputs
        
        out_standard = standard_attention(q, k, v, causal=True)
        out_sdpa = sdpa_attention(q, k, v, causal=True)
        
        torch.testing.assert_close(out_standard, out_sdpa, rtol=1e-2, atol=1e-2)


class TestGEMMCorrectness:
    """Test GEMM implementations produce correct outputs."""
    
    @pytest.fixture
    def gemm_inputs(self):
        """Create standard GEMM inputs."""
        torch.manual_seed(42)
        m, k, n = 256, 256, 256
        
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        
        return a, b
    
    def test_pytorch_vs_triton(self, gemm_inputs):
        """PyTorch matmul should match Triton output."""
        from benchmarks.gemm.pytorch_matmul import pytorch_matmul
        from benchmarks.gemm.triton_gemm import triton_matmul
        
        a, b = gemm_inputs
        
        out_pytorch = pytorch_matmul(a, b)
        out_triton = triton_matmul(a, b)
        
        torch.testing.assert_close(out_pytorch, out_triton, rtol=1e-2, atol=1e-2)
    
    def test_pytorch_vs_compile(self, gemm_inputs):
        """PyTorch matmul should match torch.compile output."""
        from benchmarks.gemm.pytorch_matmul import pytorch_matmul
        from benchmarks.gemm.torch_compile import compiled_matmul_default
        
        a, b = gemm_inputs
        
        out_pytorch = pytorch_matmul(a, b)
        out_compile = compiled_matmul_default(a, b)
        
        torch.testing.assert_close(out_pytorch, out_compile, rtol=1e-3, atol=1e-3)


class TestBenchmarkInfrastructure:
    """Test benchmark infrastructure works correctly."""
    
    def test_attention_benchmark_runs(self):
        """Attention benchmark should run without errors."""
        from benchmarks.attention import AttentionBenchmark
        
        benchmark = AttentionBenchmark(
            seq_lengths=[64],
            batch_sizes=[1],
            head_dims=[32],
            num_heads=[2],
            dtypes=["float16"],
            warmup_runs=1,
            benchmark_runs=2,
        )
        
        results = benchmark.run_all()
        assert len(results) > 0
        assert results[0].throughput_tflops > 0
    
    def test_gemm_benchmark_runs(self):
        """GEMM benchmark should run without errors."""
        from benchmarks.gemm import GEMMBenchmark
        
        benchmark = GEMMBenchmark(
            matrix_sizes=[[256, 256, 256]],
            batch_sizes=[1],
            dtypes=["float16"],
            warmup_runs=1,
            benchmark_runs=2,
        )
        
        results = benchmark.run_all()
        assert len(results) > 0
        assert results[0].throughput_tflops > 0
