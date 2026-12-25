"""Tests for op-family alignment in ``cta.analysis.alignment``."""

from __future__ import annotations

import polars as pl
import pytest

from cta.analysis import alignment


def test_normalize_signature_preserves_anonymous_namespace_kernels() -> None:
    vectorized = alignment.normalize_signature(
        "void at::native::(anonymous namespace)::"
        "vectorized_elementwise_kernel<4, std::array<int, 2>>(int, float*)"
    )
    reduce = alignment.normalize_signature(
        "void at::native::(anonymous namespace)::"
        "reduce_kernel<128, std::pair<int, float>>(int, float*)"
    )

    assert (
        vectorized
        == "at::native::(anonymous namespace)::vectorized_elementwise_kernel"
    )
    assert reduce == "at::native::(anonymous namespace)::reduce_kernel"
    assert vectorized != reduce


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "void (anonymous namespace)::kernel<int>(int)",
            "(anonymous namespace)::kernel",
        ),
        (
            "void a::(anonymous namespace)::b::(anonymous namespace)::kernel"
            "<int>((anonymous namespace)::Params*)",
            "a::(anonymous namespace)::b::(anonymous namespace)::kernel",
        ),
        (
            "void a::kernel((anonymous namespace)::Params*)",
            "a::kernel",
        ),
    ],
)
def test_normalize_signature_skips_every_anonymous_namespace(
    name: str, expected: str
) -> None:
    assert alignment.normalize_signature(name) == expected


def test_normalize_signature_strips_nested_templates_and_parameters() -> None:
    signature = alignment.normalize_signature(
        "void compute::kernel<std::pair<int, std::vector<float>>>("
        "std::function<void(int)>, int)"
    )

    assert signature == "compute::kernel"


def test_enrich_ops_df_keeps_anonymous_namespace_kernels_distinct() -> None:
    ops = pl.DataFrame(
        {
            "name": [
                "void at::native::(anonymous namespace)::"
                "vectorized_elementwise_kernel<4>(int, float*)",
                "void at::native::(anonymous namespace)::"
                "reduce_kernel<128, float>(int, float*)",
            ]
        }
    )

    enriched = alignment.enrich_ops_df(ops)

    assert enriched["canonical_name"].to_list() == [
        "at::native::(anonymous namespace)::vectorized_elementwise_kernel",
        "at::native::(anonymous namespace)::reduce_kernel",
    ]


def test_enrich_ops_df_matches_op_family_expr() -> None:
    sample_names = [
        "ncclKernel_AllReduce_RING",
        "ncclAllGather",
        "c10d::reduce_scatter_",
        "all_to_all_v",
        "ncclBroadcast",
        "ncclSend",
        "flash_fwd_kernel",
        "cudnn_conv2d_fprop",
        "ampere_sgemm_128x128",
        "rmsnorm_fwd",
        "softmax_warp_forward",
        "Memcpy HtoD",
        "Memcpy DtoH",
        "Memcpy DtoD",
        "cudaMemsetAsync",
        "embedding_gather",
        "triton_red_fused_sum",
        "vectorized_elementwise_gelu",
        "mystery_custom_op",
    ] * 10
    df = pl.DataFrame({"name": sample_names})
    enriched = alignment.enrich_ops_df(df)
    expected = df.select(alignment.op_family_expr("name").alias("op_family"))[
        "op_family"
    ]
    assert enriched["op_family"].to_list() == expected.to_list()
