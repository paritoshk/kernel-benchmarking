"""
Correctness tests for kernel implementations.
Verifies all implementations produce identical outputs within tolerance.
"""

import pytest
import torch


# Skip if CUDA not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


class TestAttentionCorrectness:
    """Test attention implementations produce correct outputs."""

    @pytest.fixture
    def attention_inputs(self):
        """Create standard attention inputs."""
        torch.manual_seed(42)
        batch, heads, seq_len, head_dim = 2, 4, 128, 64

        q = torch.randn(
            batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16
        )
        k = torch.randn(
            batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16
        )
        v = torch.randn(
            batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16
        )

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
        from benchmarks.attention.flash_attention import (
            flash_attention_2,
            is_flash_attn_available,
        )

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


class TestSparseFeatureAnalysis:
    """Tests for SAE-inspired sparse feature analysis."""

    @pytest.fixture
    def uniform_attention(self):
        """Create uniform attention (high entropy, low sparsity)."""
        seq_len = 64
        attn = torch.ones(2, 4, seq_len, seq_len, device="cuda") / seq_len
        return attn

    @pytest.fixture
    def sparse_attention(self):
        """Create sparse attention (low entropy, high sparsity)."""
        seq_len = 64
        attn = torch.zeros(2, 4, seq_len, seq_len, device="cuda")
        # Each query attends to only 1 position
        for i in range(seq_len):
            attn[:, :, i, i] = 1.0
        return attn

    def test_sparsity_uniform(self, uniform_attention):
        """Uniform attention should have high entropy and low L0."""
        from benchmarks.analysis import compute_attention_sparsity

        metrics = compute_attention_sparsity(uniform_attention, threshold=0.01)

        # Uniform should have high entropy (close to 1)
        assert metrics["entropy"] > 0.9
        # All positions above threshold
        assert metrics["l0_ratio"] > 0.9

    def test_sparsity_peaked(self, sparse_attention):
        """Peaked attention should have low entropy and high L0."""
        from benchmarks.analysis import compute_attention_sparsity

        metrics = compute_attention_sparsity(sparse_attention, threshold=0.01)

        # Sparse should have low entropy (close to 0)
        assert metrics["entropy"] < 0.1
        # Only ~1 position per query above threshold
        assert metrics["l0"] < 2.0

    def test_feature_extraction(self, uniform_attention):
        """SVD feature extraction should work."""
        from benchmarks.analysis import extract_sparse_features

        result = extract_sparse_features(uniform_attention, k=8)

        assert result["features"] is not None
        assert result["features"].shape[0] == 8
        assert 0 <= result["explained_variance"] <= 1


class TestSimilarityMetrics:
    """Tests for kernel output similarity metrics."""

    @pytest.fixture
    def identical_outputs(self):
        """Create identical tensors."""
        out = torch.randn(8, 16, 64, device="cuda", dtype=torch.float16)
        return out, out.clone()

    @pytest.fixture
    def different_outputs(self):
        """Create different tensors."""
        out1 = torch.randn(8, 16, 64, device="cuda", dtype=torch.float16)
        out2 = torch.randn(8, 16, 64, device="cuda", dtype=torch.float16)
        return out1, out2

    def test_identical_similarity(self, identical_outputs):
        """Identical outputs should have perfect similarity."""
        from benchmarks.analysis import compute_kernel_similarity

        out1, out2 = identical_outputs
        metrics = compute_kernel_similarity(out1, out2)

        assert metrics["mse"] < 1e-10
        assert metrics["cosine_similarity"] > 0.999
        assert metrics["max_abs_error"] < 1e-6

    def test_different_similarity(self, different_outputs):
        """Different outputs should have imperfect similarity."""
        from benchmarks.analysis import compute_kernel_similarity

        out1, out2 = different_outputs
        metrics = compute_kernel_similarity(out1, out2)

        assert metrics["mse"] > 0
        assert metrics["cosine_similarity"] < 0.99

    def test_numerical_equivalence(self, identical_outputs):
        """Test numerical equivalence checker."""
        from benchmarks.analysis.similarity import compute_numerical_equivalence_score

        out1, out2 = identical_outputs
        result = compute_numerical_equivalence_score(out1, out2)

        assert result["is_equivalent"] is True
        assert result["fraction_equivalent"] > 0.999


class TestParetoAnalysis:
    """Tests for Pareto frontier analysis."""

    def test_pareto_frontier_simple(self):
        """Test Pareto frontier with clear ordering."""
        from benchmarks.analysis import compute_pareto_frontier

        # Points: (impl, config, throughput, memory)
        # Point A: high throughput (100), low memory (1) - Pareto optimal
        # Point B: low throughput (50), high memory (2) - dominated
        # Point C: medium (80), medium (1.5) - dominated by A
        points = [
            ("A", "", 100, 1),
            ("B", "", 50, 2),
            ("C", "", 80, 1.5),
        ]

        result = compute_pareto_frontier(points, maximize_obj1=True, minimize_obj2=True)

        # A should be Pareto optimal
        assert result[0].is_pareto_optimal is True
        # B should be dominated (lower throughput AND higher memory)
        assert result[1].is_pareto_optimal is False
        # C should be dominated by A
        assert result[2].is_pareto_optimal is False

    def test_pareto_frontier_multiple_optimal(self):
        """Test Pareto frontier with multiple optimal points."""
        from benchmarks.analysis import compute_pareto_frontier

        # A: high throughput, high memory - optimal
        # B: low throughput, low memory - also optimal (trade-off)
        points = [
            ("A", "", 100, 5),
            ("B", "", 50, 1),
        ]

        result = compute_pareto_frontier(points, maximize_obj1=True, minimize_obj2=True)

        # Both should be Pareto optimal (neither dominates the other)
        assert result[0].is_pareto_optimal is True
        assert result[1].is_pareto_optimal is True

    def test_find_pareto_optimal_dict(self):
        """Test find_pareto_optimal with dict results."""
        from benchmarks.analysis import find_pareto_optimal

        results = [
            {
                "implementation": "fast",
                "throughput_tflops": 100,
                "memory_allocated_gb": 1,
            },
            {
                "implementation": "slow",
                "throughput_tflops": 50,
                "memory_allocated_gb": 2,
            },
        ]

        with_pareto = find_pareto_optimal(results)

        assert with_pareto[0]["pareto_optimal"] is True
        assert with_pareto[1]["pareto_optimal"] is False
