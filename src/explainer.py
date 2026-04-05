"""
src/explainer.py
─────────────────
LLM-powered explainer for OmicPath predictions.

Supports three backends:
    - Ollama      (local, qwen2.5:7b-instruct)          — local dev
    - Groq        (remote, llama-3.3-70b)               — fallback
    - OpenRouter  (remote, gemini-2.0-flash / llama-3.3) — production

Also handles:
    - Natural language RNA → 50 pathway scores
    - Clinical report generation
    - Treatment context suggestions

USAGE:
    explainer = Explainer(backend="ollama")        # local
    explainer = Explainer(backend="groq")          # fallback
    explainer = Explainer(backend="openrouter")    # production

    # Natural language RNA
    scores = explainer.nl_to_pathways(
        "ER positive, low Ki67, immune desert, no HER2 amplification"
    )

    # Clinical explanation
    report = explainer.explain(prediction, patient_context)
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

PAM50_DESCRIPTIONS = {
    "Luminal_A": "hormone receptor-positive, low proliferation, best prognosis",
    "Luminal_B": "hormone receptor-positive, higher proliferation, intermediate prognosis",
    "HER2": "HER2-enriched, aggressive, responds to HER2-targeted therapy",
    "Basal": "triple-negative-like, aggressive, limited targeted therapy options",
    "Normal": "normal breast-like, rare, generally good prognosis",
}

HALLMARK_PATHWAYS = [
    "HALLMARK_ADIPOGENESIS",
    "HALLMARK_ALLOGRAFT_REJECTION",
    "HALLMARK_ANDROGEN_RESPONSE",
    "HALLMARK_ANGIOGENESIS",
    "HALLMARK_APICAL_JUNCTION",
    "HALLMARK_APOPTOSIS",
    "HALLMARK_BILE_ACID_METABOLISM",
    "HALLMARK_CHOLESTEROL_HOMEOSTASIS",
    "HALLMARK_COAGULATION",
    "HALLMARK_COMPLEMENT",
    "HALLMARK_DNA_REPAIR",
    "HALLMARK_E2F_TARGETS",
    "HALLMARK_EARLY_ESTROGEN_RESPONSE",
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
    "HALLMARK_ESTROGEN_RESPONSE_EARLY",
    "HALLMARK_ESTROGEN_RESPONSE_LATE",
    "HALLMARK_FATTY_ACID_METABOLISM",
    "HALLMARK_G2M_CHECKPOINT",
    "HALLMARK_GLYCOLYSIS",
    "HALLMARK_HEDGEHOG_SIGNALING",
    "HALLMARK_HEME_METABOLISM",
    "HALLMARK_HYPOXIA",
    "HALLMARK_IL2_STAT5_SIGNALING",
    "HALLMARK_IL6_JAK_STAT3_SIGNALING",
    "HALLMARK_INFLAMMATORY_RESPONSE",
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "HALLMARK_KRAS_SIGNALING_DN",
    "HALLMARK_KRAS_SIGNALING_UP",
    "HALLMARK_LATE_ESTROGEN_RESPONSE",
    "HALLMARK_MITOTIC_SPINDLE",
    "HALLMARK_MTORC1_SIGNALING",
    "HALLMARK_MYC_TARGETS_V1",
    "HALLMARK_MYC_TARGETS_V2",
    "HALLMARK_MYOGENESIS",
    "HALLMARK_NOTCH_SIGNALING",
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
    "HALLMARK_P53_PATHWAY",
    "HALLMARK_PANCREAS_BETA_CELLS",
    "HALLMARK_PEROXISOME",
    "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
    "HALLMARK_PROTEIN_SECRETION",
    "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY",
    "HALLMARK_SPERMATOGENESIS",
    "HALLMARK_TGF_BETA_SIGNALING",
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
    "HALLMARK_UNFOLDED_PROTEIN_RESPONSE",
    "HALLMARK_UV_RESPONSE_DN",
    "HALLMARK_UV_RESPONSE_UP",
    "HALLMARK_WNT_BETA_CATENIN_SIGNALING",
]


class Explainer:
    """
    LLM explainer supporting Claude (Anthropic), Groq, and OpenRouter backends.
    """

    def __init__(
        self,
        backend: str = "claude",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str = "http://localhost:11434",
        timeout: int = 300,
    ):
        self.backend = backend
        self.timeout = timeout
        self.base_url = base_url

        if backend == "claude":
            self.model = model or "claude-sonnet-4-5-20251001"
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if not self.api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            self._client = None
        elif backend == "groq":
            self.model = model or "llama-3.3-70b-versatile"
            self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
            if not self.api_key:
                raise ValueError("GROQ_API_KEY not set")
            self._client = None
        elif backend == "openrouter":
            self.model = model or "google/gemini-2.0-flash-001"
            self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
            if not self.api_key:
                raise ValueError("OPENROUTER_API_KEY not set")
            self._client = None
        else:
            raise ValueError(
                f"Unknown backend: {backend}. Use 'claude', 'groq', or 'openrouter'"
            )

        logger.info(f"Explainer initialized: backend={backend}, model={self.model}")

    def _call_ollama(self, prompt: str, system: str = "") -> str:
        """Call local Ollama API."""
        import requests

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 1024},
        }
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()["response"].strip()
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            return ""

    def _call_claude(
        self, prompt: str, system: str = "", max_tokens: int = 1024
    ) -> str:
        """Call Anthropic Claude API."""
        try:
            import anthropic

            if self._client is None:
                self._client = anthropic.Anthropic(api_key=self.api_key)
            kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            resp = self._client.messages.create(**kwargs)
            return resp.content[0].text.strip()
        except Exception as e:
            logger.error(f"Claude call failed: {e}")
            return ""

    def _call_groq(self, prompt: str, system: str = "", max_tokens: int = 1024) -> str:
        """Call Groq API."""
        try:
            from groq import Groq

            if self._client is None:
                self._client = Groq(api_key=self.api_key)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Groq call failed: {e}")
            return ""

    def _call_openrouter(
        self, prompt: str, system: str = "", max_tokens: int = 1024
    ) -> str:
        """Call OpenRouter API (OpenAI-compatible endpoint)."""
        import requests

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/moebouassida/omicpath",
                    "X-Title": "OmicPath",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": max_tokens,
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"OpenRouter call failed: {e}")
            return ""

    def _call(self, prompt: str, system: str = "", max_tokens: int = 1024) -> str:
        if self.backend == "claude":
            return self._call_claude(prompt, system, max_tokens)
        if self.backend == "openrouter":
            return self._call_openrouter(prompt, system, max_tokens)
        if self.backend == "groq":
            return self._call_groq(prompt, system, max_tokens)
        return self._call_ollama(prompt, system)

    def nl_to_pathways(self, description: str) -> dict[str, float]:
        """
        Convert natural language RNA description to 50 pathway activity scores.

        Example input:
            "ER positive, low Ki67, immune desert, no HER2, high proliferation"

        Returns:
            dict mapping pathway name → z-score (float, typically -3 to +3)
        """
        system = (
            "You are a computational oncology expert. "
            "Convert clinical/molecular descriptions into pathway activity scores. "
            "Return ONLY valid JSON, no explanation, no markdown."
        )

        pathway_list = "\n".join(HALLMARK_PATHWAYS)
        prompt = f"""Given this breast cancer molecular description:
"{description}"

Estimate the activity score for each of the following 50 Hallmark pathways.
Scores should be z-scores (standardized): typically between -3 and +3.
- Positive = pathway is active/upregulated
- Negative = pathway is inactive/downregulated
- 0 = average/unknown

Return ONLY a JSON object with exactly these 50 keys and float values:
{pathway_list}

JSON only, no other text:"""

        raw = self._call(prompt, system, max_tokens=2048)

        # Parse JSON — strip any markdown fences
        raw = re.sub(r"```json|```", "", raw).strip()
        try:
            scores = json.loads(raw)
            # Validate all 50 pathways present
            missing = [p for p in HALLMARK_PATHWAYS if p not in scores]
            if missing:
                logger.warning(f"Missing {len(missing)} pathways, filling with 0")
                for p in missing:
                    scores[p] = 0.0
            # Clamp to [-3, 3]
            scores = {k: float(max(-3.0, min(3.0, v))) for k, v in scores.items()}
            return scores
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse pathway JSON: {e}\nRaw: {raw[:200]}")
            return {p: 0.0 for p in HALLMARK_PATHWAYS}

    @staticmethod
    def _tissue_observations(
        prediction: dict, coords, slide_dims, svs_path=None
    ) -> str:
        """
        Read pixel statistics from the top-attended patches directly from the SVS.
        Derives tissue-level observations: cellularity, nuclear density,
        stromal vs epithelial ratio, pigmentation — all from H&E color analysis.

        H&E color interpretation:
          - High blue/purple (hematoxylin) = dense nuclei, high cellularity
          - High pink (eosin)              = cytoplasm/stroma
          - Low saturation                 = background/necrosis
          - High red channel relative      = eosinophilic stroma
        """
        import numpy as np

        if svs_path is None or coords is None:
            return ""

        try:
            import openslide
            from PIL import Image

            attn = np.array(prediction.get("attn_weights", []), dtype=np.float32)
            if len(attn) < 10:
                return ""

            coords_arr = np.array(coords, dtype=np.int32).reshape(-1, 4)
            n = min(len(attn), len(coords_arr))
            attn = attn[:n]

            # Get top-20 and bottom-20 patches by attention
            top_idx = np.argsort(attn)[::-1][:20]
            bot_idx = np.argsort(attn)[:20]

            slide = openslide.OpenSlide(str(svs_path))

            def _patch_stats(idx_list):
                """Read patches and return mean RGB stats."""
                all_r, all_g, all_b = [], [], []
                for i in idx_list:
                    x, y, w, h = (
                        int(coords_arr[i][0]),
                        int(coords_arr[i][1]),
                        int(coords_arr[i][2]),
                        int(coords_arr[i][3]),
                    )
                    try:
                        patch = slide.read_region((x, y), 0, (w, h)).convert("RGB")
                        arr = np.array(patch, dtype=np.float32)
                        # Exclude near-white background pixels
                        mask = ~(
                            (arr[:, :, 0] > 230)
                            & (arr[:, :, 1] > 230)
                            & (arr[:, :, 2] > 230)
                        )
                        if mask.sum() < 100:
                            continue
                        all_r.append(arr[:, :, 0][mask].mean())
                        all_g.append(arr[:, :, 1][mask].mean())
                        all_b.append(arr[:, :, 2][mask].mean())
                    except Exception:
                        continue
                if not all_r:
                    return None
                return {
                    "r": float(np.mean(all_r)),
                    "g": float(np.mean(all_g)),
                    "b": float(np.mean(all_b)),
                }

            top_stats = _patch_stats(top_idx)
            bot_stats = _patch_stats(bot_idx)
            slide.close()

            if top_stats is None:
                return ""

            lines = []

            # Interpret top-attended patch tissue character
            r, g, b = top_stats["r"], top_stats["g"], top_stats["b"]

            # H&E interpretation:
            # Hematoxylin (nuclei)  → blue-purple: high B, low G relative to R
            # Eosin (cytoplasm)     → pink:        high R, moderate B, low G
            # Background/necrosis  → white/pale:  all channels high + low saturation
            # Key: green channel is suppressed in both H and E — low G = real tissue
            # High R + low G + high B = purple (nuclear) → dense tumor
            # High R + low G + low B  = pink (eosin)     → stromal/cytoplasmic
            # Low saturation overall  = background or necrosis

            saturation = r - g  # G is suppressed in stained tissue; high = more stained
            purple_score = b - g  # high = hematoxylin (nuclei)
            pink_score = r - b  # high = eosin (stroma/cytoplasm)
            brightness = (r + g + b) / 3

            if saturation < 20:
                nuclear_char = (
                    "low tissue staining (background, necrosis, or artifact regions)"
                )
            elif purple_score > 20:
                nuclear_char = "high nuclear density (hematoxylin-rich, densely packed tumor cell nuclei)"
            elif pink_score > 30:
                nuclear_char = "predominantly eosinophilic stroma (pink cytoplasm/connective tissue, low nuclear density)"
            else:
                nuclear_char = (
                    "mixed epithelial and stromal components (moderate nuclear density)"
                )

            if brightness < 150:
                density_char = "highly cellular, dense tissue"
            elif brightness < 185:
                density_char = "moderately cellular tissue"
            else:
                density_char = "loose or pale tissue architecture (possibly stromal or low-cellularity regions)"

            lines.append(f"- High-attention regions show {nuclear_char}")
            lines.append(
                f"- Tissue density in attended regions: {density_char} "
                f"(mean RGB: {r:.0f}, {g:.0f}, {b:.0f})"
            )

            # Compare high vs low attention tissue character
            if bot_stats is not None:
                r2, g2, b2 = bot_stats["r"], bot_stats["g"], bot_stats["b"]
                bright2 = (r2 + g2 + b2) / 3
                if brightness < bright2 - 15:
                    lines.append(
                        "- Low-attention regions are notably paler/less cellular "
                        "— model correctly deprioritizing stromal/background areas"
                    )
                elif brightness > bright2 + 15:
                    lines.append(
                        "- Low-attention regions are denser than high-attention areas "
                        "— model focusing on specific architectural patterns over bulk cellularity"
                    )
                else:
                    lines.append(
                        "- Similar tissue density across high and low attention regions "
                        "— prediction driven by subtle morphological features"
                    )

            return "\n".join(lines)

        except Exception as e:
            logger.debug(f"[tissue_obs] skipped: {e}")
            return ""

    @staticmethod
    def _attention_summary(prediction: dict, coords=None, slide_dims=None) -> str:
        """
        Derive human-readable XAI statistics from ABMIL attention weights.
        Returns a string ready to inject into the LLM prompt.
        """
        import numpy as np

        attn = prediction.get("attn_weights", [])
        if not attn or len(attn) < 10:
            return ""

        attn = np.array(attn, dtype=np.float32)
        attn_norm = attn / (attn.sum() + 1e-8)

        # Entropy — how focused vs diffuse is the attention
        entropy = float(-np.sum(attn_norm * np.log(attn_norm + 1e-8)))
        max_entropy = float(np.log(len(attn)))
        focus_pct = round((1 - entropy / max_entropy) * 100, 1)

        # Top-k patch concentration
        top10_pct = round(float(np.sort(attn_norm)[::-1][:10].sum()) * 100, 1)
        top50_pct = round(float(np.sort(attn_norm)[::-1][:50].sum()) * 100, 1)

        # Attention percentile breakdown
        high_attn = round(
            float((attn_norm > np.percentile(attn_norm, 90)).mean()) * 100, 1
        )
        med_attn = round(
            float(
                (
                    (attn_norm > np.percentile(attn_norm, 50))
                    & (attn_norm <= np.percentile(attn_norm, 90))
                ).mean()
            )
            * 100,
            1,
        )
        low_attn = round(100 - high_attn - med_attn, 1)

        lines = [
            f"- Attention focus score: {focus_pct}% "
            f"({'highly focused' if focus_pct > 70 else 'moderately focused' if focus_pct > 40 else 'diffuse — signal spread across slide'})",
            f"- Top 10 patches carry {top10_pct}% of total attention weight",
            f"- Top 50 patches carry {top50_pct}% of total attention weight",
            f"- Attention distribution: {high_attn}% high / {med_attn}% medium / {low_attn}% low attention patches",
        ]

        # Spatial distribution if coords available
        if coords is not None and slide_dims is not None:
            coords_arr = np.array(coords, dtype=np.float32).reshape(-1, 4)
            sw, sh = slide_dims
            cx = (coords_arr[:, 0] + coords_arr[:, 2] / 2) / sw
            cy = (coords_arr[:, 1] + coords_arr[:, 3] / 2) / sh
            n = min(len(attn), len(cx))
            w = attn[:n] / (attn[:n].sum() + 1e-8)

            # Weighted centroid
            mean_x = float(np.sum(cx[:n] * w))
            mean_y = float(np.sum(cy[:n] * w))
            h_loc = "left" if mean_x < 0.4 else "right" if mean_x > 0.6 else "central"
            v_loc = "upper" if mean_y < 0.4 else "lower" if mean_y > 0.6 else "mid"

            # Spread — are hotspots clustered or scattered?
            top_idx = np.argsort(attn[:n])[::-1][:50]
            spread_x = float(np.std(cx[top_idx]))
            spread_y = float(np.std(cy[top_idx]))
            spread = (spread_x + spread_y) / 2
            cluster_desc = (
                "tightly clustered"
                if spread < 0.1
                else "moderately clustered"
                if spread < 0.2
                else "widely scattered across slide"
            )

            lines.append(
                f"- Attention hotspots: {cluster_desc} in {v_loc}-{h_loc} region "
                f"(centroid: {mean_x:.2f}, {mean_y:.2f}; spread σ={spread:.2f})"
            )

        return "\n".join(lines)

    def explain(
        self,
        prediction: dict,
        rna_description: str = "",
        patient_context: str = "",
        coords=None,
        slide_dims=None,
        svs_path=None,
    ) -> dict[str, str]:
        """
        Generate clinical explanation for OmicPath prediction.

        Parameters
        ----------
        prediction : dict from predict.py
            {risk_score, risk_group, pam50_subtype, pam50_probs,
             tp53_mutated, tp53_prob, n_patches}
        rna_description : str
            Natural language RNA description if provided
        patient_context : str
            Optional clinical context (age, stage, etc.)

        Returns
        -------
        dict with keys:
            summary        : 2-3 sentence plain English summary
            risk_rationale : why the model assigned this risk level
            subtype_notes  : clinical notes on predicted subtype
            tp53_notes     : clinical notes on TP53 status
            recommendations: suggested clinical considerations
            disclaimer     : standard medical disclaimer
        """
        pam50 = prediction["pam50_subtype"]
        risk_score = prediction["risk_score"]
        risk_group = prediction.get("risk_group", "Unknown")
        tp53 = prediction["tp53_mutated"]
        tp53_prob = prediction["tp53_prob"]
        pam50_desc = PAM50_DESCRIPTIONS.get(pam50, "")

        xai_summary = self._attention_summary(prediction, coords, slide_dims)
        tissue_obs = self._tissue_observations(prediction, coords, slide_dims, svs_path)

        system = (
            "You are an expert oncologist and computational pathologist. "
            "Provide clear, evidence-based clinical interpretations of AI model predictions. "
            "Always include appropriate uncertainty and recommend specialist consultation. "
            "Be concise but thorough. Never make definitive diagnoses."
        )

        prompt = f"""An AI model (OmicPath) analyzed a breast cancer patient's whole slide image and RNA expression data.

PREDICTION RESULTS:
- Risk score: {risk_score:.4f} ({risk_group} risk group)
- PAM50 molecular subtype: {pam50} ({pam50_desc})
  Confidence: {prediction['pam50_probs'].get(pam50, 0):.1%}
- TP53 mutation: {"Detected" if tp53 else "Not detected"} (probability: {tp53_prob:.1%})
- Tissue patches analyzed: {prediction.get('n_patches', 'N/A')}
{f"- RNA/molecular description: {rna_description}" if rna_description else ""}
{f"- Patient context: {patient_context}" if patient_context else ""}
{chr(10) + "ATTENTION HEATMAP ANALYSIS (spatial regions driving the prediction — higher focus = model more certain about specific tissue regions, lower focus = signal distributed across slide):" + chr(10) + xai_summary if xai_summary else ""}
{chr(10) + "HISTOLOGICAL TISSUE OBSERVATIONS (from pixel analysis of top-attended H&E patches):" + chr(10) + tissue_obs if tissue_obs else ""}

Return ONLY a JSON object with exactly these 5 keys (no markdown, no extra text):
{{
  "summary": "2-3 sentence plain English summary for a clinician",
  "risk_rationale": "Why this risk level was assigned — reference attention focus, spatial distribution, and tissue observations if provided",
  "subtype_notes": "Clinical significance of {pam50} subtype — reference any observed tissue characteristics",
  "tp53_notes": "Clinical significance of TP53 {'mutation' if tp53 else 'wild-type'} status",
  "recommendations": "3-4 specific clinical considerations or next steps"
}}

JSON only. No preamble. No markdown fences."""

        raw = self._call(prompt, system)

        result = {
            "summary": "",
            "risk_rationale": "",
            "subtype_notes": "",
            "tp53_notes": "",
            "recommendations": "",
            "disclaimer": (
                "⚠️ This AI prediction is for research purposes only and does not constitute "
                "medical advice. All clinical decisions must be made by qualified healthcare "
                "professionals with full patient assessment."
            ),
        }

        if not raw:
            result["summary"] = "Explanation unavailable — LLM service not responding."
            return result

        # Parse JSON — strip markdown fences, handle double-encoding
        try:
            cleaned = re.sub(r"```json|```", "", raw).strip()
            parsed = json.loads(cleaned)

            keys = [
                "summary",
                "risk_rationale",
                "subtype_notes",
                "tp53_notes",
                "recommendations",
            ]

            # Handle case where LLM stuffed entire JSON into one field
            for field in list(parsed.keys()):
                val = parsed[field]
                if isinstance(val, str) and val.strip().startswith("{"):
                    try:
                        inner = json.loads(val)
                        if isinstance(inner, dict) and any(k in inner for k in keys):
                            parsed = inner
                            break
                    except Exception:
                        pass

            for key in keys:
                if key in parsed and parsed[key]:
                    result[key] = str(parsed[key]).strip()

            # If still all empty, show raw
            if not any(result[k] for k in keys):
                result["summary"] = cleaned[:800]

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"JSON parse failed: {e}. Raw: {raw[:200]}")
            result["summary"] = raw[:800].strip()

        return result

    def health_check(self) -> bool:
        """Check if LLM backend is reachable."""
        try:
            resp = self._call("Reply with just the word: OK")
            return "ok" in resp.lower()
        except Exception:
            return False
