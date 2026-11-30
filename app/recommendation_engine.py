"""EdgePlantX Phase 4 - rule-based organic recommendation engine.

Pure Python (standard library only), so it runs inside the Flask app and on small devices.

    from recommendation_engine import RecommendationEngine
    engine = RecommendationEngine("treatment_rules.json")
    r = engine.recommend("Tomato___Early_blight", severity_level="Moderate",
                         severity_pct=18.4, confidence=0.88,
                         runner_up=("Tomato___Target_Spot", 0.07))
    print(r["text"])
"""
import difflib
import json
import re
from pathlib import Path

LEVELS = ["Healthy/Trace", "Mild", "Moderate", "Severe"]


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _pretty(cls):
    return str(cls).replace("___", " - ").replace("_", " ").strip()


class RecommendationEngine:
    def __init__(self, rules_path="treatment_rules.json"):
        self.rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
        self.classes = self.rules["classes"]
        self.sources = self.rules["sources"]
        self.conf_uncertain = self.rules["confidence"]["uncertain_below"]
        self.conf_verify = self.rules["confidence"]["verify_below"]
        self._index = {_norm(k): k for k in self.classes}

    # ---------------------------------------------------------------- matching
    def match_class(self, name):
        """Map a class name from the model to a rules key. Returns None if nothing close exists."""
        key = _norm(name)
        if key in self._index:
            return self._index[key]
        close = difflib.get_close_matches(key, list(self._index), n=1, cutoff=0.85)
        return self._index[close[0]] if close else None

    def coverage(self, class_names):
        """Which model classes have rules, and which do not."""
        missing = [c for c in class_names if self.match_class(c) is None]
        return {"covered": len(class_names) - len(missing), "total": len(class_names), "missing": missing}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _level(level, pct):
        if level is not None:
            l = str(level).lower()
            if l.startswith("n/a"):
                return None
            for name in LEVELS:
                if name.lower() == l or l.startswith(name.lower().split("/")[0]):
                    return name
        if pct is None:
            return None
        return "Healthy/Trace" if pct < 1 else "Mild" if pct < 10 else "Moderate" if pct < 30 else "Severe"

    def _sources_for(self, rule):
        return [{"id": s, **self.sources[s]} for s in rule["sources"]]

    # ---------------------------------------------------------------- main API
    def recommend(self, disease_class, severity_level=None, severity_pct=None, confidence=None, runner_up=None):
        key = self.match_class(disease_class)
        disclaimer = self.rules["disclaimer"]

        # 1. unknown class
        if key is None:
            return self._pack("unknown", _pretty(disease_class), None, [], [], "", [], disclaimer,
                              headline="No advice available for this class.",
                              extra=["Ask your local agriculture extension office."])

        rule = self.classes[key]

        # 2. model not sure -> do not advise a treatment
        if confidence is not None and confidence < self.conf_uncertain:
            alt = f" Second guess: {_pretty(runner_up[0])} ({runner_up[1] * 100:.0f}%)." if runner_up else ""
            steps = ["Retake the photo: one leaf filling the frame, daylight, plain background, in focus.",
                     "Do not spray anything based on this result.",
                     "If the problem keeps spreading, ask a local plant-health expert."]
            return self._pack("uncertain", rule["disease"], rule["plant"], steps, [], "", [], disclaimer,
                              headline=f"The model is not sure ({confidence * 100:.0f}% confident).{alt}",
                              confidence=confidence)

        verify_note = None
        if confidence is not None and confidence < self.conf_verify:
            verify_note = "Moderate confidence: confirm the diagnosis with a local expert before treating."

        # 3. healthy
        if rule["kind"] == "healthy":
            return self._pack("healthy", "Healthy", rule["plant"], list(rule["cultural"]), [], "", self._sources_for(rule), disclaimer,
                              headline=(f"No disease detected on this {rule['plant'].lower()} leaf. " + rule.get("caveat", "")).strip(),
                              confidence=confidence, verify_note=verify_note, heading_steps="Keep it healthy")

        # 4. diseased
        lvl = self._level(severity_level, severity_pct) if rule["severity_applicable"] else None
        steps, organic = [], list(rule["organic"])
        if lvl is None:                                    # viral / pest: no area-based severity
            steps = list(rule["cultural"])
            sev_text = ("Severity: not applicable for this problem (no distinct spots to measure)." if not rule["severity_applicable"]
                        else "Severity: could not be measured from this photo.")
            if rule["aggressive"]:
                steps.insert(0, "Act promptly: this problem spreads and cannot be cured on an infected plant.")
        else:
            pct_txt = f" ({severity_pct:.0f}% of the leaf)" if severity_pct is not None else ""
            sev_text = f"Severity: {lvl}{pct_txt}."
            if lvl == "Healthy/Trace":
                steps = ["Very little affected area detected. Watch closely and re-check in 5 to 7 days."] + list(rule["cultural"][:3])
                organic = []
            elif lvl == "Mild":
                fast = " This disease can spread fast in the right weather, so do not wait." if rule["aggressive"] else ""
                steps = ["Act early: remove the few affected leaves and re-check in 5 to 7 days." + fast] + list(rule["cultural"])
            elif lvl == "Moderate":
                steps = ["Act now to stop it spreading; re-check every 3 to 5 days."] + list(rule["escalation"][1:]) + list(rule["cultural"])
            else:  # Severe
                steps = ["Serious level: act today."] + list(rule["escalation"])
                if not rule["escalation"]:
                    steps.append("Remove and safely dispose of the most affected leaves or plants; do not leave them in the field.")
                steps += list(rule["cultural"])
                steps.append("Ask a local plant-health expert for advice.")

        headline = f"{rule['plant']} - {rule['disease']}. {sev_text}"
        return self._pack("ok", rule["disease"], rule["plant"], steps, organic, rule["organic_note"], self._sources_for(rule), disclaimer,
                          headline=headline, confidence=confidence, verify_note=verify_note, severity=lvl,
                          evidence=rule["evidence"], evidence_note=rule["evidence_note"])

    # ---------------------------------------------------------------- formatting
    def _pack(self, status, disease, plant, steps, organic, organic_note, sources, disclaimer, headline="",
              extra=None, confidence=None, verify_note=None, severity=None, evidence=None, evidence_note=None, heading_steps="What to do"):
        steps = list(steps) + (extra or [])
        lines = [headline]
        if verify_note:
            lines.append(verify_note)
        if steps:
            lines += ["", heading_steps + ":"] + [f"  {i}. {s}" for i, s in enumerate(steps, 1)]
        if organic:
            lines += ["", "Organic options:"] + [f"  - {o}" for o in organic]
        elif organic_note:
            lines += ["", "Organic options: " + organic_note]
        if evidence in ("limited",):
            lines += ["", "Note: " + evidence_note]
        if sources:
            lines += ["", "Sources:"] + [f"  [{s['id']}] {s['title']} - {s['url']}" for s in sources]
        lines += ["", disclaimer]
        return {"status": status, "plant": plant, "disease": disease, "severity": severity, "confidence": confidence,
                "headline": headline, "verify_note": verify_note, "steps": steps, "organic_options": list(organic),
                "organic_note": organic_note, "evidence": evidence, "sources": sources, "disclaimer": disclaimer,
                "text": "\n".join(lines)}
