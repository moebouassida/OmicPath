"""
tests/test_explainer.py
────────────────────────
Tests for LLM explainer — mocks LLM calls so no real API needed.
"""
import json
import pytest
from unittest.mock import patch, MagicMock


MOCK_PATHWAY_RESPONSE = json.dumps({
    "HALLMARK_ADIPOGENESIS": -1.2,
    "HALLMARK_ALLOGRAFT_REJECTION": 0.5,
    "HALLMARK_ANDROGEN_RESPONSE": -0.8,
    "HALLMARK_ANGIOGENESIS": 1.1,
    "HALLMARK_APICAL_JUNCTION": 0.3,
    "HALLMARK_APOPTOSIS": -0.5,
    "HALLMARK_BILE_ACID_METABOLISM": 0.2,
    "HALLMARK_CHOLESTEROL_HOMEOSTASIS": -0.3,
    "HALLMARK_COAGULATION": 0.7,
    "HALLMARK_COMPLEMENT": 0.4,
    "HALLMARK_DNA_REPAIR": -1.5,
    "HALLMARK_E2F_TARGETS": 2.1,
    "HALLMARK_EARLY_ESTROGEN_RESPONSE": 1.8,
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": -0.9,
    "HALLMARK_ESTROGEN_RESPONSE_EARLY": 1.9,
    "HALLMARK_ESTROGEN_RESPONSE_LATE": 1.7,
    "HALLMARK_FATTY_ACID_METABOLISM": -0.4,
    "HALLMARK_G2M_CHECKPOINT": 2.0,
    "HALLMARK_GLYCOLYSIS": 0.6,
    "HALLMARK_HEDGEHOG_SIGNALING": -0.2,
    "HALLMARK_HEME_METABOLISM": 0.1,
    "HALLMARK_HYPOXIA": 0.8,
    "HALLMARK_IL2_STAT5_SIGNALING": 0.3,
    "HALLMARK_IL6_JAK_STAT3_SIGNALING": 0.5,
    "HALLMARK_INFLAMMATORY_RESPONSE": -0.6,
    "HALLMARK_INTERFERON_ALPHA_RESPONSE": -0.7,
    "HALLMARK_INTERFERON_GAMMA_RESPONSE": -0.8,
    "HALLMARK_KRAS_SIGNALING_DN": 0.2,
    "HALLMARK_KRAS_SIGNALING_UP": 0.4,
    "HALLMARK_LATE_ESTROGEN_RESPONSE": 1.6,
    "HALLMARK_MITOTIC_SPINDLE": 1.9,
    "HALLMARK_MTORC1_SIGNALING": 1.2,
    "HALLMARK_MYC_TARGETS_V1": 1.8,
    "HALLMARK_MYC_TARGETS_V2": 1.5,
    "HALLMARK_MYOGENESIS": -1.0,
    "HALLMARK_NOTCH_SIGNALING": 0.3,
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION": -0.5,
    "HALLMARK_P53_PATHWAY": -1.2,
    "HALLMARK_PANCREAS_BETA_CELLS": -0.3,
    "HALLMARK_PEROXISOME": -0.4,
    "HALLMARK_PI3K_AKT_MTOR_SIGNALING": 1.1,
    "HALLMARK_PROTEIN_SECRETION": 0.6,
    "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY": 0.2,
    "HALLMARK_SPERMATOGENESIS": -1.5,
    "HALLMARK_TGF_BETA_SIGNALING": 0.4,
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB": -0.3,
    "HALLMARK_UNFOLDED_PROTEIN_RESPONSE": 0.8,
    "HALLMARK_UV_RESPONSE_DN": 0.1,
    "HALLMARK_UV_RESPONSE_UP": -0.2,
    "HALLMARK_WNT_BETA_CATENIN_SIGNALING": 0.5,
})

MOCK_PREDICTION = {
    "patient_id":    "TEST-001",
    "risk_score":    0.82,
    "risk_group":    "High",
    "pam50_subtype": "Basal",
    "pam50_probs":   {"Luminal_A": 0.05, "Luminal_B": 0.05,
                       "HER2": 0.1, "Basal": 0.75, "Normal": 0.05},
    "tp53_mutated":  True,
    "tp53_prob":     0.87,
    "n_patches":     2048,
}

MOCK_EXPLANATION = """SUMMARY:
This patient shows high-risk features consistent with triple-negative/basal-like breast cancer.

RISK_RATIONALE:
High proliferation markers and TP53 mutation indicate aggressive tumor biology.

SUBTYPE_NOTES:
Basal-like subtype typically lacks hormone receptor expression and HER2 amplification.

TP53_NOTES:
TP53 mutation detected with high confidence, associated with genomic instability.

RECOMMENDATIONS:
Consider platinum-based chemotherapy given TNBC status. Refer to genetics counseling."""


class TestExplainerInit:
    def test_ollama_backend_init(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama", model="qwen2.5:7b-instruct")
        assert exp.backend == "ollama"
        assert exp.model   == "qwen2.5:7b-instruct"

    def test_groq_backend_init(self):
        from src.explainer import Explainer
        exp = Explainer(backend="groq", api_key="test_key_1234567890123456789012345678")
        assert exp.backend == "groq"

    def test_invalid_backend_raises(self):
        from src.explainer import Explainer
        with pytest.raises(ValueError, match="Unknown backend"):
            Explainer(backend="openai")

    def test_groq_without_key_raises(self):
        from src.explainer import Explainer
        import os
        old = os.environ.pop("GROQ_API_KEY", None)
        try:
            with pytest.raises(ValueError, match="GROQ_API_KEY"):
                Explainer(backend="groq")
        finally:
            if old:
                os.environ["GROQ_API_KEY"] = old


class TestNLToPathways:
    def test_returns_50_pathways(self):
        from src.explainer import Explainer, HALLMARK_PATHWAYS
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=MOCK_PATHWAY_RESPONSE):
            scores = exp.nl_to_pathways("ER positive, low Ki67")
        assert len(scores) == 50
        assert set(scores.keys()) == set(HALLMARK_PATHWAYS)

    def test_scores_are_floats(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=MOCK_PATHWAY_RESPONSE):
            scores = exp.nl_to_pathways("ER positive")
        for k, v in scores.items():
            assert isinstance(v, float), f"{k} is not float: {type(v)}"

    def test_scores_clamped_to_range(self):
        from src.explainer import Explainer, HALLMARK_PATHWAYS
        # Return values outside [-3, 3]
        extreme = {p: 100.0 for p in HALLMARK_PATHWAYS}
        exp     = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=json.dumps(extreme)):
            scores = exp.nl_to_pathways("test")
        assert all(v <= 3.0 for v in scores.values())

    def test_handles_invalid_json(self):
        from src.explainer import Explainer, HALLMARK_PATHWAYS
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value="not valid json at all"):
            scores = exp.nl_to_pathways("test")
        # Should return zeros instead of crashing
        assert len(scores) == 50
        assert all(v == 0.0 for v in scores.values())

    def test_handles_missing_pathways(self):
        from src.explainer import Explainer
        # Only return 10 pathways
        partial = json.dumps({"HALLMARK_ADIPOGENESIS": 1.0, "HALLMARK_APOPTOSIS": -0.5})
        exp     = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=partial):
            scores = exp.nl_to_pathways("test")
        assert len(scores) == 50  # Missing ones filled with 0

    def test_handles_markdown_fences(self):
        from src.explainer import Explainer, HALLMARK_PATHWAYS
        # LLM sometimes wraps JSON in ```json ... ```
        wrapped = f"```json\n{MOCK_PATHWAY_RESPONSE}\n```"
        exp     = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=wrapped):
            scores = exp.nl_to_pathways("test")
        assert len(scores) == 50


class TestExplain:
    def test_returns_all_sections(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=MOCK_EXPLANATION):
            result = exp.explain(MOCK_PREDICTION)
        for key in ["summary", "risk_rationale", "subtype_notes",
                    "tp53_notes", "recommendations", "disclaimer"]:
            assert key in result, f"Missing section: {key}"

    def test_disclaimer_always_present(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=""):
            result = exp.explain(MOCK_PREDICTION)
        assert len(result["disclaimer"]) > 0
        assert "research" in result["disclaimer"].lower()

    def test_handles_llm_failure(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=""):
            result = exp.explain(MOCK_PREDICTION)
        assert "unavailable" in result["summary"].lower() or result["summary"] == ""

    def test_sections_are_strings(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=MOCK_EXPLANATION):
            result = exp.explain(MOCK_PREDICTION)
        for k, v in result.items():
            assert isinstance(v, str), f"Section {k} is not string: {type(v)}"

    def test_with_rna_description(self):
        from src.explainer import Explainer
        exp = Explainer(backend="ollama")
        with patch.object(exp, "_call", return_value=MOCK_EXPLANATION) as mock_call:
            exp.explain(MOCK_PREDICTION, rna_description="ER positive, high Ki67")
        # RNA description should be included in the prompt
        call_args = mock_call.call_args[0][0]
        assert "ER positive" in call_args