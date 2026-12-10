"""Fold groups for the Table Transformer gate and chooser (train_tatr_select.py
and the experiments in train/experiments/)."""
import re


def fam(g):  # one report in several files (RP-61170-FR, RP-61170-FR_Kwale, ...) is one fold group
    m = re.match(r"brgm:(?:Rapport_)?(RP[-_]\d+)", g)
    return "brgm:" + m.group(1).replace("_", "-") if m else g
