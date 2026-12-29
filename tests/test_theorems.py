"""Pytest wrapper for Appendix A numerical verification checks."""

from verification.verify_theorems import (
    verify_proposition_a5 as test_proposition_a5_polarization_spline_error_bound,
    verify_proposition_a6 as test_proposition_a6_zerograd_lora_swiglu_and_silu_tail,
    verify_theorem_a1 as test_theorem_a1_parallel_splicing_and_perturbation_bound,
    verify_theorem_a2 as test_theorem_a2_snap_margin_and_softmax_leakage,
    verify_theorem_a3 as test_theorem_a3_one_bit_detour_astar_equivalence,
    verify_theorem_a4 as test_theorem_a4_monotone_unary_gradients,
)
