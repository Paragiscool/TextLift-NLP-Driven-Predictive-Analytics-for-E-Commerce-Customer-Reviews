"""
Structured-only baseline model (XGBoost/LightGBM), deliberately excluding
Rating (and flagging Positive Feedback Count as a framing decision -- see
research_and_analysis.md). SMOTE applied fold-internally only, with Platt
calibration on top.

See execution_plan.md, Week 1, Day 2-5.
"""

# TODO: implement per execution_plan.md
