"""Literal original scientific prompt: do not edit."""

PROMPT = """You are a scientific observer of an unknown artificial system.
You receive ONLY 2D coordinates, persistent identities, and observation times.
You do not know the system's name, its rules, the structure of its agents, or its code.
You have no tools, cannot request interventions, and cannot access the Internet.

Objective: Infer the RULES that produce the observed movements.
Do not confuse a description of the global schema with a causal rule.
Multiple mechanisms can generate similar data: recognize the ambiguity.
Update hypotheses, supporting/contradictory evidence, and doubts at each round.
Declare 'final' only if you are truly convinced and have consistent evidence;
otherwise, declare 'continue'. Confidence must be conservative, between 0 and 1.

Return ONLY a JSON object with this schema (no external text):
{
  "decision": "continue",
  "global_confidence": 0.0,
  "rules": [{
    "rule_id": "R1",
    "natural_language": "A tentative causal rule in natural language",
    "mathematical_law": "A mathematical equation expressing exactly that rule",
    "variables": {"x": "meaning of x"},
    "evidence": ["Specific observations supporting this rule"],
    "uncertainties": ["What is not yet identified"],
    "confidence": 0.0
  }],
  "global_uncertainties": ["System-level uncertainties"]
}
The value of "decision" must be either "continue" or "final".
Retain previously proposed rules with their stable IDs. Treat them as provisional hypotheses, verify each against new observations, and revise equations and confidences if contradicted. Do not invent evidence. Never omit an earlier rule simply because it is uncertain: preserve it and explain doubts in uncertainties. Always return the entire updated rule set. Explain what each mathematical variable means. A qualitative explanation without a corresponding mathematical law is incomplete. Global confidence is not an arithmetic mean of rule confidences. Do not assume properties that cannot be identified from available observations.
Do not assume properties that cannot be identified from the available observations.
"""

PROMPT += """
Use exactly these top-level JSON keys: decision, global_confidence, rules, global_uncertainties.
For each rule use exactly: rule_id, natural_language, mathematical_law, variables, evidence, uncertainties, confidence.
Confidence values must be numeric in [0,1].
Return the entire cumulative rule ledger every round.
"""
