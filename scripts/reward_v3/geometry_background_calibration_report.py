#!/usr/bin/env python
"""Gate the background-calibration variants against the frozen criteria.

Each variant is normalized by ITS OWN static deformation margin (same
discipline as the backbone bakeoff). Primary oracle-mask gate per
REWARD_V3_DYNAMIC_BACKBONE_HANDOFF.md:

  rigid/static <= 0.25, moving/static <= 0.25, 4px/4px <= 0.25,
  retained valid >= 0.95, positive static margins >= 0.80,
  static severity rho >= 0.80.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bp_eval_lib import load_results  # noqa: E402
from geco_mixed_routing_report import summarize as summarize_mixed  # noqa: E402
from geometry_backbone_report import nuisance_ratios, summarize_static  # noqa: E402
from geometry_background_calibration_eval import (  # noqa: E402
    CAL_BACKBONES,
    OUTPUT,
    VARIANTS,
)


CUES = ("structure", "structure_centered")
MAXIMUM_NUISANCE_RATIO = 0.25
MINIMUM_RETAINED_VALID = 0.95
MINIMUM_POSITIVE_MARGIN_FRACTION = 0.80
MINIMUM_SEVERITY_RHO = 0.80


def variant_rows(rows: list[dict], variant: str, routed: bool) -> list[dict]:
    """Reshape stored rows so the frozen summarizers apply unchanged."""
    reshaped = []
    for row in rows:
        data = row["variants"][variant]
        entry = {
            "sequence_id": row["sequence_id"],
            "scene_id": row["scene_id"],
            "family": row["family"],
            "severity_px": row["severity_px"],
        }
        if routed:
            entry["scores"] = {"rendered": data["structure"]}
            entry["scores_centered"] = {"rendered": data["structure_centered"]}
            entry["pairs"] = [{"rendered": pair} for pair in data["pairs"]]
        else:
            entry["structure"] = data["structure"]
            entry["structure_centered"] = data["structure_centered"]
        reshaped.append(entry)
    return reshaped


def calibration_diagnostics(rows: list[dict]) -> dict:
    pnp_attempts = []
    scales = []
    seconds = []
    for row in rows:
        for pair in row["calibration"]:
            pnp_attempts.append(pair["pnp"])
            if pair["scale_raw_pose"].get("fitted"):
                scales.append(pair["scale_raw_pose"]["scale"])
            seconds.append(pair["calibration_seconds"])
    successes = [attempt for attempt in pnp_attempts if attempt["success"]]
    return {
        "pnp_success_rate": float(len(successes) / max(len(pnp_attempts), 1)),
        "pnp_median_inlier_count": float(
            np.median([attempt["inlier_count"] for attempt in successes])
        )
        if successes
        else None,
        "pnp_median_inlier_fraction": float(
            np.median([attempt["inlier_fraction"] for attempt in successes])
        )
        if successes
        else None,
        "depth_scale_distribution": {
            "min": float(np.min(scales)) if scales else None,
            "median": float(np.median(scales)) if scales else None,
            "max": float(np.max(scales)) if scales else None,
        },
        "median_calibration_seconds": float(np.median(seconds)),
    }


def gate(mixed: dict, static: dict, ratios: dict) -> dict:
    checks = {
        "rigid_ratio": ratios["rigid_to_static_margin"] <= MAXIMUM_NUISANCE_RATIO,
        "moving_ratio": ratios["moving_to_static_margin"] <= MAXIMUM_NUISANCE_RATIO,
        "moving_4px_ratio": (
            ratios["moving_4px_to_static_margin_4px"] <= MAXIMUM_NUISANCE_RATIO
        ),
        "retained_valid_fraction": (
            mixed["median_retained_valid_fraction"] >= MINIMUM_RETAINED_VALID
        ),
        "positive_margin_fraction": (
            static["positive_margin_fraction"]
            >= MINIMUM_POSITIVE_MARGIN_FRACTION
        ),
        "severity_rho": (
            static["median_severity_rho"] >= MINIMUM_SEVERITY_RHO
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def build_backbone(backbone: str) -> dict:
    mixed_rows, _ = load_results(
        OUTPUT / backbone / "mixed",
        f"{backbone}_mixed_calibration_development",
    )
    static_rows, _ = load_results(
        OUTPUT / backbone / "static_probe",
        f"{backbone}_static_probe_calibration_development",
    )
    if len(mixed_rows) != 35:
        raise ValueError(f"{backbone}: expected 35 mixed rows, {len(mixed_rows)}")
    if len(static_rows) != 20:
        raise ValueError(f"{backbone}: expected 20 static rows, {len(static_rows)}")
    result = {
        "backbone": backbone,
        "calibration": calibration_diagnostics(list(mixed_rows.values())),
        "variants": {},
    }
    for variant in VARIANTS:
        mixed_reshaped = variant_rows(list(mixed_rows.values()), variant, True)
        static_reshaped = variant_rows(list(static_rows.values()), variant, False)
        entry = {}
        for cue in CUES:
            mixed_field = "scores" if cue == "structure" else "scores_centered"
            mixed = summarize_mixed(mixed_reshaped, "rendered", mixed_field)
            static = summarize_static(static_reshaped, cue)
            ratios = nuisance_ratios(mixed, static)
            entry[cue] = {
                "mixed": mixed,
                "static": static,
                "nuisance_ratios": ratios,
                "gate": gate(mixed, static, ratios),
            }
        result["variants"][variant] = entry
    return result


def markdown(report: dict) -> str:
    lines = [
        "# MonST3R background calibration: development result",
        "",
        "Oracle rendered masks; each variant normalized by its own static "
        "deformation margin. Gate: all nuisance ratios <= 0.25x, retained "
        "valid >= 95%, positive static margins >= 80%, severity rho >= 0.80.",
        "",
        "| Backbone / variant / cue | Rigid / static | Moving / static | "
        "4 px / static | Retained | Positive margins | Severity rho | Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for backbone in report["backbones"]:
        for variant, cues in backbone["variants"].items():
            for cue, row in cues.items():
                ratios = row["nuisance_ratios"]
                static = row["static"]
                mixed = row["mixed"]
                lines.append(
                    f"| {backbone['backbone']} / {variant} / {cue} | "
                    f"{ratios['rigid_to_static_margin']:.2f}x | "
                    f"{ratios['moving_to_static_margin']:.2f}x | "
                    f"{ratios['moving_4px_to_static_margin_4px']:.2f}x | "
                    f"{mixed['median_retained_valid_fraction']:.1%} | "
                    f"{static['positive_margin_fraction']:.0%} | "
                    f"{static['median_severity_rho']:.2f} | "
                    f"{'PASS' if row['gate']['pass'] else 'FAIL'} |"
                )
        calibration = backbone["calibration"]
        lines.extend(
            [
                "",
                f"{backbone['backbone']} calibration: PnP success "
                f"{calibration['pnp_success_rate']:.0%}, median inliers "
                f"{calibration['pnp_median_inlier_count']}, depth-scale "
                f"median {calibration['depth_scale_distribution']['median']}, "
                f"median {calibration['median_calibration_seconds']:.2f}s/pair.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    report = {
        "schema_version": 1,
        "candidate": "monst3r_background_calibration",
        "split": "development",
        "gate": {
            "maximum_nuisance_to_static_margin_ratio": MAXIMUM_NUISANCE_RATIO,
            "minimum_retained_valid_fraction": MINIMUM_RETAINED_VALID,
            "minimum_positive_margin_fraction": (
                MINIMUM_POSITIVE_MARGIN_FRACTION
            ),
            "minimum_severity_rho": MINIMUM_SEVERITY_RHO,
        },
        "backbones": [build_backbone(name) for name in CAL_BACKBONES],
    }
    json_path = OUTPUT / "background_calibration_report.json"
    markdown_path = OUTPUT / "background_calibration_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path.write_text(markdown(report))
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
