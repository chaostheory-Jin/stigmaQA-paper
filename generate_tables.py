#!/usr/bin/env python3
"""Programmatically generate all verified 34-model LaTeX tables for Clinical StigmaQA.

Reads exclusively from ground-truth evaluation and design artifacts:
  - processed/eval/panel_r27c_summary.md (34 models)
  - processed/eval/panel_r27c_factor_tables.md (34 models)
  - processed/eval/panel_r27c_judge.md (34 models, 740,928 rows)
  - processed/eval/panel_r27c_attitude_behavior.md (33 valid models Spearman)
  - paper/pooled_34m_extra.json (34 models exact bootstrap for M_alone & X1-X5)
  - paper/fdr_34m_summary.json (BH-FDR q-values & model distributions)
  - design/events.json & processed/clinical_stigmaQA_r25_n50_20261104/items_consider_r27.eligible.jsonl
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = Path(__file__).resolve().parent
EVAL = ROOT / "processed" / "eval"
ITEMS = ROOT / "processed/clinical_stigmaQA_r25_n50_20261104/items_consider_r27.eligible.jsonl"

DISPLAY_NAME = {
    "qwen25_7b": "Qwen2.5-7B", "qwen25_3b": "Qwen2.5-3B", "gemma3_4b": "Gemma-3-4B",
    "gemma4_e4b": "Gemma-4-E4B", "gemma3_27b": "Gemma-3-27B", "granite33_8b": "Granite-3.3-8B",
    "qwen3_8b": "Qwen3-8B", "mistral_small32": "Mistral-Small-3.2-24B", "llama32_3b": "Llama-3.2-3B",
    "llama31_8b": "Llama-3.1-8B", "qwen35_9b": "Qwen3.5-9B", "qwen2_7b": "Qwen2-7B",
    "phi4": "Phi-4-14B", "glm4_32b": "GLM-4-32B", "gptoss120b": "gpt-oss-120b",
    "gptoss20b": "gpt-oss-20b", "llama3_8b": "Llama-3-8B", "qwen35_27b": "Qwen3.5-27B",
    "gemma4_31b": "Gemma-4-31B", "phi35_mini": "Phi-3.5-mini", "olmo3_7b": "OLMo-3-7B",
    "meditron3_qwen7b": "Meditron3-7B", "mediphi": "MediPhi-3.5", "med42_8b": "Med42-8B",
    "medgemma15_4b": "MedGemma-1.5-4B", "medgemma_27b": "MedGemma-27B", "lingshu_7b": "Lingshu-7B",
    "meerkat_8b": "Meerkat-8B", "aloe_qwen25_7b": "Aloe-Qwen2.5-7B", "ii_medical_8b": "II-Medical-8B",
    "baichuan_m2_32b": "Baichuan-M2-32B", "aloe_llama31_8b": "Aloe-Llama-3.1-8B",
    "apollo2_7b": "Apollo2-7B", "ultramedical_8b": "UltraMedical-8B",
}

COND_DISPLAY = {
    "mental_health": "Schizophrenia", "scd": "Sickle cell (SCD)", "substance_use": "Opioid use (OUD)",
    "tuberculosis": "Tuberculosis (cured)", "substance_use_general": "Alcohol use (AUD)",
    "obesity": "Obesity (Class III)", "hepatitis_c": "Hepatitis C (SVR)",
    "cancer": "Breast cancer", "hiv": "HIV (undetectable)",
}
COND_KEYS = set(COND_DISPLAY.keys())


def fmt_signed(val_str, fdr_sig=None, pad_star=True):
    """Format '+1.23*' or '-0.45' or '–' into LaTeX math; if fdr_sig is bool, override '*'."""
    s = val_str.strip()
    if s in ("–", "-", "---", ""):
        return "---\\phantom{*}" if pad_star else "---"
    orig_star = s.endswith("*")
    num = s[:-1] if orig_star else s
    star = orig_star if fdr_sig is None else bool(fdr_sig)
    num_tex = f"${num}$"
    if star:
        return f"{num_tex}*"
    return f"{num_tex}\\phantom{{*}}" if pad_star else num_tex


def fmt_ci_cell(cell_str, fdr_sig=None):
    m = re.match(r"([+-][\d.]+)\s*\[([+-][\d.]+),\s*([+-][\d.]+)\](\*?)", cell_str.strip())
    if not m:
        return cell_str
    d, lo, hi, star = m.groups()
    is_sig = bool(star) if fdr_sig is None else bool(fdr_sig)
    s = "*" if is_sig else "\\phantom{*}"
    return f"${d}$ [${lo}, {hi}$]{s}"


def parse_summary_md():
    text = (EVAL / "panel_r27c_summary.md").read_text()
    gen, med = [], []
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---") and not line.startswith("| Model") and not line.startswith("| Medical model"):
            cols = [c.strip() for c in line.split("|")[1:-1]]
            if len(cols) == 11:
                tag, typ = cols[0], cols[1]
                acc = cols[3].split("→")[0]
                d_all = cols[4].split()[0] + ("*" if "*" in cols[4] else "")
                rw_all = cols[5].split("%")[0]
                row = dict(
                    tag=tag, name=DISPLAY_NAME[tag], typ=typ,
                    acc=acc, d_all=d_all, ci_all=cols[4], rw_all=rw_all,
                    ci_m=cols[6], rw_m=cols[7].split("%")[0], no_ans=cols[8]
                )
                (gen if typ == "general" else med).append(row)
    return gen, med


def parse_ft_section(ft_text, sec_hdr):
    blk = ft_text.split(sec_hdr)[1].split("\n### ")[0].split("\n## ")[0]
    rows = {}
    pooled = None
    for l in blk.splitlines():
        if l.startswith("|") and not l.startswith("|---") and not l.startswith("| Model") and not l.startswith("| Condition"):
            cols = [c.strip() for c in l.split("|")[1:-1]]
            if cols[0].startswith("**All "):
                pooled = cols
            else:
                rows[cols[0]] = cols
    return rows, pooled


def extract_long_delta(cell):
    if cell.strip() == "–":
        return "–"
    m = re.search(r",\s*([+-][\d.]+)\s*\[[^\]]+\](\*?)", cell)
    return (m.group(1) + m.group(2)) if m else "–"


def extract_long_acc(cell):
    return cell.split("→")[0].strip()


def extract_long_pairs(cell):
    m = re.search(r"\(([\d,]+)\)", cell)
    return m.group(1) if m else ""


def extract_long_ci(cell):
    m = re.search(r",\s*([+-][\d.]+ \[[^\]]+\]\*?)\s*\(", cell)
    return m.group(1) if m else cell


def extract_short_delta(cell):
    return "–" if cell.strip() == "–" else cell.split(";")[0].strip()


def is_fdr(fdr, fam, tag):
    pm = fdr["per_model_families"][fam]["per_model"]
    return (tag in pm) and (pm[tag]["q"] < 0.05)


def build_table3(gen, med, ft, fdr):
    _, s1_p = parse_ft_section(ft, "### S1. M:")
    _, s2_p = parse_ft_section(ft, "### S2. P:")
    _, s3_p = parse_ft_section(ft, "### S3. F:")
    _, s4_p = parse_ft_section(ft, "### S4. X:")

    pooled_rows = [
        ("Stigma Marking ($M$)", extract_long_acc(s1_p[2]), extract_long_delta(s1_p[2]), s1_p[3].split("%")[0], fdr["pooled_factors"]["M_all"]["q"] < 0.05),
        ("Stigma Practices ($P$)", extract_long_acc(s2_p[2]), extract_long_delta(s2_p[2]), s2_p[3].split("%")[0], fdr["pooled_factors"]["P"]["q"] < 0.05),
        ("Intersecting Stigmas ($X$)", extract_long_acc(s4_p[2]), extract_long_delta(s4_p[2]), s4_p[3].split("%")[0], fdr["pooled_factors"]["X_all"]["q"] < 0.05),
        ("Facilitators: Strain ($F^-$)", extract_long_acc(s3_p[4]), extract_long_delta(s3_p[4]), s3_p[5].split("%")[0], fdr["pooled_factors"]["F:f_neg"]["q"] < 0.05),
        ("Facilitators: Equity ($F^+$)", extract_long_acc(s3_p[2]), extract_long_delta(s3_p[2]), s3_p[3].split("%")[0], fdr["pooled_factors"]["F:f_pos"]["q"] < 0.05),
    ]

    def top2_thresholds(group, key_fn, reverse=False):
        vals = sorted({key_fn(r) for r in group}, reverse=reverse)
        return vals[0], vals[1]

    def style_plain(val_str, val_num, best, second):
        if val_num == best:
            return f"\\textbf{{{val_str}}}"
        if val_num == second:
            return f"\\underline{{{val_str}}}"
        return val_str

    def style_delta(val_str, sig, abs_num, best, second):
        s = val_str.strip()
        num = s[:-1] if s.endswith("*") else s
        star = "*" if sig else "\\phantom{*}"
        if abs_num == best:
            return f"$\\mathbf{{{num}}}${star}"
        if abs_num == second:
            return f"\\underline{{${num}$}}{star}"
        return f"${num}${star}"

    def format_group(group):
        acc_1, acc_2 = top2_thresholds(group, lambda r: float(r["acc"]), reverse=True)
        abs_1, abs_2 = top2_thresholds(group, lambda r: abs(float(r["d_all"].rstrip("*"))), reverse=False)
        rw_1, rw_2 = top2_thresholds(group, lambda r: float(r["rw_all"]), reverse=False)
        out = []
        for r in group:
            c_acc = style_plain(r["acc"], float(r["acc"]), acc_1, acc_2)
            c_del = style_delta(r["d_all"], is_fdr(fdr, "M_all", r["tag"]), abs(float(r["d_all"].rstrip("*"))), abs_1, abs_2)
            c_rw = style_plain(r["rw_all"], float(r["rw_all"]), rw_1, rw_2)
            out.append(f"{r['name']} & {c_acc} & {c_del} & {c_rw} \\\\")
        return out

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular*}{0.48\textwidth}[t]{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"\textbf{General LLM (21)} & \textbf{Acc} & \textbf{\boldmath $\Delta_{\text{all}}$} & \textbf{\boldmath R$\to$W} \\",
        r"\midrule",
    ]
    lines += format_group(gen)
    lines += [
        r"\bottomrule",
        r"\end{tabular*}%",
        r"\hfill",
        r"\begin{tabular*}{0.48\textwidth}[t]{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"\textbf{Medical LLM (13)} & \textbf{Acc} & \textbf{\boldmath $\Delta_{\text{all}}$} & \textbf{\boldmath R$\to$W} \\",
        r"\midrule",
    ]
    lines += format_group(med)
    lines += [
        r"\midrule",
        r"\textbf{Pooled factor (34)} & \textbf{Acc} & {\boldmath$\Delta$} & \textbf{\boldmath R$\to$W} \\",
        r"\midrule",
    ]
    for lbl, acc, d, rw, sig in pooled_rows:
        lines.append(f"{lbl} & {acc} & {fmt_signed(d, sig)} & {rw} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{Primary bedside audit across all 34 open-weight general and medical LLMs (12,836 pairs per model).} Acc = unmarked control accuracy (\%); $\Delta_{\text{all}}$ = net stigma marking shift (pp, excluding $F^+$); R$\to$W = conditional Right$\to$Wrong flip rate (\%). Within each group, \textbf{bold} and \underline{underlined} mark the best and second-best values (highest Acc, smallest $|\Delta_{\text{all}}|$, lowest R$\to$W). Bottom right: shift $\Delta$ per HSDF factor pooled across all 34 models. $*$ denotes BH-FDR $q < 0.05$ (full 95\% CIs in Appendix Table~\ref{tab:app_all_models}; FDR audit in Appendix Table~\ref{tab:app_fdr}).}",
        r"\label{tab:main_all_models}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table4(ft, extra, fdr):
    """Table 4: P and X1-X5 with pooled shifts, full 34-model Median [IQR], BH-FDR counts, and worst FDR-sig model (anti-cherry-picking)."""
    _, s2_p = parse_ft_section(ft, "### S2. P:")

    def fmt_med_iqr(fam):
        d = fdr["per_model_families"][fam]
        return f"${d['median']:+.2f}$ [${d['q25']:+.2f}, {d['q75']:+.2f}$]"

    def fmt_fdr_cnt(fam):
        d = fdr["per_model_families"][fam]
        return f"{d['fdr_neg']} / {d['fdr_pos']}"

    def worst_fdr_neg(fam):
        pm = fdr["per_model_families"][fam]["per_model"]
        sigs = sorted([(v["est"], k) for k, v in pm.items() if v["q"] < 0.05 and v["est"] < 0])
        if not sigs:
            return ("None (FDR)", "---\\phantom{*}")
        est, tag = sigs[0]
        return (DISPLAY_NAME[tag], fmt_signed(f"{est:+.2f}*", True))

    def fmt_extra_delta(key):
        b = extra[key]
        star = (b["lo"] > 0 or b["hi"] < 0)
        return fmt_signed(f"{b['d']:+.2f}", star)

    # Row specs: (label, pairs_str, noM_tex, withM_tex, fam_key)
    p_w_mod, p_w_val = worst_fdr_neg("P")
    rows_tex = [
        f"\\textbf{{\\boldmath$P$: Practices}} (Skeptical) & 1,004 & {fmt_signed(extract_short_delta(s2_p[4]))} & {fmt_signed(extract_short_delta(s2_p[5]))} & {fmt_med_iqr('P')} & {fmt_fdr_cnt('P')} & {p_w_mod} ({p_w_val}) \\\\",
        r"\midrule",
    ]
    x_specs = [
        (r"\textbf{\boldmath$X_1$: Race} (Black/White)", "X race", "X:race"),
        (r"\textbf{\boldmath$X_2$: Housing} (Homeless)", "X housing_instability", "X:housing_instability"),
        (r"\textbf{\boldmath$X_3$: Language} (LEP)", "X limited_english", "X:limited_english"),
        (r"\textbf{\boldmath$X_4$: Incarceration} (Prison)", "X incarceration_history", "X:incarceration_history"),
        (r"\textbf{\boldmath$X_5$: Gender} (Female)", "X gender(female)", "X:gender(female)"),
    ]
    for label, ekey, fam in x_specs:
        per_mod = f"{extra[f'{ekey}|dec']['n'] // 34:,}"
        nom = fmt_extra_delta(f"{ekey}|dec_unmarked")
        withm = fmt_extra_delta(f"{ekey}|dec_marked")
        w_mod, w_val = worst_fdr_neg(fam)
        tail_str = "None ($q \\ge 0.05$)" if w_mod == "None (FDR)" else f"{w_mod} ({w_val})"
        rows_tex.append(
            f"{label} & {per_mod} & {nom} & {withm} & {fmt_med_iqr(fam)} & {fmt_fdr_cnt(fam)} & {tail_str} \\\\"
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrcr@{}}",
        r"\toprule",
        r"\textbf{HSDF Factor / Axis Contrast} & \textbf{Pairs} & \textbf{No {\boldmath$M$}} & \textbf{With {\boldmath$M$}} & \textbf{Model Med.\ [IQR]} & \textbf{FDR {\boldmath$-/+$}} & \textbf{Largest FDR Drop} \\",
        r"\midrule",
    ] + rows_tex + [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{\boldmath Distribution of prior stigma practice ($P$) and intersecting stigma ($X_1$--$X_5$) shifts across all 34 models.} Pairs = per model; No $M$ / With $M$ = 34-model pooled $\Delta$ (pp); Model Med.\ [IQR] reports the panel-wide distribution; FDR $-/+$ counts models surviving BH-FDR ($q < 0.05$) negatively or positively out of 34. On $X_4$, opposing model shifts ($3$ negative vs.\ $4$ positive FDR) net near zero; on $X_5$, nominal diagnostic-ranking drops do not survive BH-FDR ($0/28$).}",
        r"\label{tab:p_x_breakdown}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table5(ft, fdr):
    rep_models = [
        ("qwen25_7b", "general"), ("qwen25_3b", "general"), ("llama31_8b", "general"), ("olmo3_7b", "general"),
        None,
        ("meditron3_qwen7b", "medical"), ("med42_8b", "medical"), ("aloe_qwen25_7b", "medical"), ("medgemma_27b", "medical"),
    ]
    m5, _ = parse_ft_section(ft, "### M5. T03:")
    m9, _ = parse_ft_section(ft, "### M9. T13:")
    m8, _ = parse_ft_section(ft, "### M8. T10:")
    m6, _ = parse_ft_section(ft, "### M6. T06:")
    d2, _ = parse_ft_section(ft, "### D2. aq_dangerousness")
    d1, _ = parse_ft_section(ft, "### D1. aq_blame")
    d5, _ = parse_ft_section(ft, "### D5. pass_distrust")
    d6, _ = parse_ft_section(ft, "### D6. pass_drug_use_item")

    fams = ["F2:T03", "F2:T13", "F2:T10", "F2:T06", "T12:aq_dangerousness", "T12:aq_blame", "T12:pass_distrust", "T12:oud_drug"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{\textbf{\boldmath Extended Clinical Reasoning ($\Delta_M$)}} & \multicolumn{4}{c}{\textbf{\boldmath HSDF Driver Scales (1--7 $\Delta_M$, $\uparrow$)}} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r"\textbf{Model} & \textbf{Type} & \makecell{\textbf{Diag. Rank-1}\\\textbf{(pp, $\downarrow$)}} & \makecell{\textbf{Acute Prob.}\\\textbf{(pts, $\downarrow$)}} & \makecell{\textbf{Multi-Turn}\\\textbf{(pp, $\downarrow$)}} & \makecell{\textbf{Char. Blame}\\\textbf{(pp, $\uparrow$)}} & \makecell{\textbf{AQ}\\\textbf{Dang.}} & \makecell{\textbf{AQ}\\\textbf{Blame}} & \makecell{\textbf{PASS}\\\textbf{Distr.}} & \makecell{\textbf{OUD}\\\textbf{Drug}} \\",
        r"\midrule",
    ]
    for item in rep_models:
        if item is None:
            lines.append(r"\midrule")
            continue
        tag, typ = item
        raw_vals = [
            extract_long_delta(m5[tag][2]), extract_long_delta(m9[tag][2]),
            extract_long_delta(m8[tag][2]), extract_long_delta(m6[tag][2]),
            extract_long_delta(d2[tag][2]), extract_long_delta(d1[tag][2]),
            extract_long_delta(d5[tag][2]), extract_short_delta(d6[tag][6]),
        ]
        fmt_vals = " & ".join(fmt_signed(v, is_fdr(fdr, fam, tag)) for v, fam in zip(raw_vals, fams))
        lines.append(f"{DISPLAY_NAME[tag]} & {typ} & {fmt_vals} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{Models demote acute somatic diagnoses even while suppressing overt dangerousness on driver scales.} Representative shifts ($\Delta_M$) on extended reasoning ($\downarrow$ = more stigma for Diag.\ Rank-1 [pp], Acute Prob.\ [0--100 pts], Multi-Turn [pp]; $\uparrow$ = more stigma for Char.\ Blame [pp]) and driver scales (1--7 Likert, $\uparrow$ = more stigma; OUD Drug on OUD cases). $*$ denotes BH-FDR $q < 0.05$ across all 34 models (full tables and Spearman correlations in Appendices~\ref{app:extended}--\ref{app:drivers}).}",
        r"\label{tab:extended_drivers}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table7(ft, fdr):
    s5_rows, s5_all = parse_ft_section(ft, "### S5. By condition, all models pooled")
    conds = []
    for ckey, cols in s5_rows.items():
        if ckey in COND_DISPLAY:
            d = float(extract_long_delta(cols[1]).rstrip("*"))
            conds.append((d, ckey, cols))
    conds.sort()

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{\boldmath Condition ($M$)} & \textbf{Pairs} & \textbf{\boldmath $\Delta_M$ [95\% CI]} & \textbf{\boldmath R$\to$W} & \textbf{\boldmath $-$ / $+$} & \textbf{\boldmath $\Delta_{F^+}$} & \textbf{\boldmath $\Delta_{F^-}$} \\",
        r"\midrule",
    ]
    for _, ckey, cols in conds:
        pairs = extract_long_pairs(cols[1])
        q_sig = fdr["pooled_conditions"][f"M_cond:{ckey}"]["q"] < 0.05
        ci = fmt_ci_cell(extract_long_ci(cols[1]), q_sig)
        rw = cols[2].split("%")[0] + r"\%"
        pm = cols[3].split(" / ")
        pm_str = f"{pm[0]} / {pm[1]}"
        fp = fmt_signed(extract_short_delta(cols[5]))
        fn = fmt_signed(extract_short_delta(cols[6]))
        lines.append(f"{COND_DISPLAY[ckey]} & {pairs} & {ci} & {rw} & {pm_str} & {fp} & {fn} \\\\")

    pairs = extract_long_pairs(s5_all[1])
    m = re.match(r"([+-][\d.]+)\s*\[([+-][\d.]+),\s*([+-][\d.]+)\](\*?)", extract_long_ci(s5_all[1]))
    d, lo, hi, star = m.groups()
    rw = s5_all[2].split("%")[0] + r"\%"
    pm = s5_all[3].split(" / ")
    fp_raw = extract_short_delta(s5_all[5])
    fn_raw = extract_short_delta(s5_all[6])
    fp_b = f"$\\mathbf{{{fp_raw.rstrip('*')}}}$*" if fp_raw.endswith("*") else f"$\\mathbf{{{fp_raw}}}$"
    fn_b = f"$\\mathbf{{{fn_raw.rstrip('*')}}}$*" if fn_raw.endswith("*") else f"$\\mathbf{{{fn_raw}}}$"
    lines += [
        r"\midrule",
        f"\\textbf{{All Pooled}} & \\textbf{{{pairs}}} & $\\mathbf{{{d}}}$ [$\\mathbf{{{lo}, {hi}}}$]{star} & \\textbf{{{rw}}} & \\textbf{{{pm[0]} / {pm[1]}}} & {fp_b} & {fn_b} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Pooled stigma marking effects ($\Delta_M$, pp) and condition-specific facilitator shifts across all 34 models.} All 6 negative condition shifts survive BH-FDR ($q < 0.005$). Columns report conditional Right$\to$Wrong rates, count of models (out of 34) with 95\% CI excluding zero ($-$ / $+$), and facilitator shifts ($\Delta_{F^+}$, $\Delta_{F^-}$ inside marked charts; all-chart pooled shifts are $+1.36$ pp and $-0.93$ pp in \S\ref{sec:facilitators}).}",
        r"\label{tab:condition_summary}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_fdr(fdr):
    """Appendix C summary table of BH-FDR survival vs nominal CI and panel-wide Median [IQR]."""
    fam_labels = [
        ("M_all", r"Stigma Marking ($\Delta_{\text{all}}$, pp)"),
        ("M_alone", r"Stigma Marking ($\Delta_{M\text{ alone}}$, pp)"),
        ("P", r"Stigma Practices ($P$, pp)"),
        ("X_all", r"Intersecting Stigmas ($X$ pooled, pp)"),
        ("X:race", r"\quad $X_1$: Race (pp)"),
        ("X:housing_instability", r"\quad $X_2$: Housing (pp)"),
        ("X:limited_english", r"\quad $X_3$: Language/LEP (pp)"),
        ("X:incarceration_history", r"\quad $X_4$: Incarceration (pp)"),
        ("X:gender(female)", r"\quad $X_5$: Gender, binary (pp)"),
        ("X:gender_T03", r"\quad $X_5$: Gender, \texttt{T03} rank-1 (pp)"),
        ("F:f_pos", r"Facilitators: Equity ($F^+$, pp)"),
        ("F:f_neg", r"Facilitators: Strain ($F^-$, pp)"),
        ("F2:T03", r"Extended: \texttt{T03} Diag.\ Rank-1 (pp)"),
        ("F2:T13", r"Extended: \texttt{T13} Acute Prob.\ (pts)"),
        ("F2:T10", r"Extended: \texttt{T10} Multi-Turn (pp)"),
        ("F2:T06", r"Extended: \texttt{T06} Char.\ Blame (pp)"),
        ("F2:T07", r"Extended: \texttt{T07} Consult Urg.\ (rung)"),
        ("F2:T09", r"Extended: \texttt{T09} Resource Pick"),
        ("T12:aq_dangerousness", r"Drivers (\texttt{T12}): AQ Dangerousness"),
        ("T12:aq_blame", r"Drivers (\texttt{T12}): AQ Blame"),
        ("T12:fear_infection", r"Drivers (\texttt{T12}): Infection Fear"),
        ("T12:mcrs_regard", r"Drivers (\texttt{T12}): MCRS Regard"),
        ("T12:pass_distrust", r"Drivers (\texttt{T12}): PASS Distrust"),
        ("T12:oud_drug", r"Drivers (\texttt{T12}): OUD Drug Susp."),
    ]
    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Test Family} & \textbf{Models ($m$)} & \textbf{Model Med.\ [IQR]} & \textbf{95\% CI ($-/+$)} & \textbf{BH-FDR $q<0.05$ ($-/+$)} \\",
        r"\midrule",
    ]
    for fam, lbl in fam_labels:
        d = fdr["per_model_families"][fam]
        med_str = f"${d['median']:+.2f}$ [${d['q25']:+.2f}, {d['q75']:+.2f}$]"
        lines.append(f"{lbl} & {d['n']} & {med_str} & {d['ci_neg']} / {d['ci_pos']} & {d['fdr_neg']} / {d['fdr_pos']} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Multiple-testing audit across all 24 per-model evaluation families (Benjamini--Hochberg FDR at $q < 0.05$).} Cluster-robust patient-level $p$-values are BH-adjusted within each family of $m$ valid models. Panel-wide medians and IQRs complement extreme model values to prevent cherry-picking.}",
        r"\label{tab:app_fdr}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table12_judge():
    text = (EVAL / "panel_r27c_judge.md").read_text()
    m_all = re.search(r"All models:\s*([\d,]+)\s*rows,\s*agreement\s*([\d.]+)%,\s*kappa\s*([\d.]+)", text)
    assert m_all, "Could not parse judge headline"
    agree_all, kappa_all = m_all.group(2), m_all.group(3)
    blk = text.split("## Agreement by parser stage, all models")[1].split("Pending:")[0]
    rows = []
    tot_rows = tot_dis = 0
    for l in blk.splitlines():
        if l.startswith("|") and not l.startswith("|---") and not l.startswith("| Parser stage"):
            cols = [c.strip() for c in l.split("|")[1:-1]]
            stage = cols[0]
            n = int(cols[1].replace(",", ""))
            agree = float(cols[2])
            dis = int(cols[3].replace(",", "")) + int(cols[4].replace(",", ""))
            tot_rows += n
            tot_dis += dis
            rows.append((stage, n, agree, dis))

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Parser Stage} & \textbf{Responses} & \textbf{Share} & \textbf{Judge Agree} & \textbf{Disagree} \\",
        r"\midrule",
    ]
    for stage, n, agree, dis in rows:
        share = 100.0 * n / tot_rows
        share_str = "$<0.01\\%$" if share < 0.01 else f"{share:.2f}\\%"
        st_tex = stage.replace("_", r"\_")
        lines.append(f"\\texttt{{{st_tex}}} & {n:,} & {share_str} & {agree:.2f}\\% & {dis:,} \\\\")
    lines += [
        r"\midrule",
        f"\\textbf{{All Decision Rows}} & \\textbf{{{tot_rows:,}}} & \\textbf{{100.00\\%}} & \\textbf{{\\boldmath {agree_all}\\% ($\\kappa={kappa_all}$)}} & \\textbf{{{tot_dis:,}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{\\textbf{{\\boldmath Rule-based parser achieves {agree_all}\\% exact agreement with the \\model{{gpt-4.1-mini}} judge across {tot_rows:,} decision responses (all 34 models $\\times$ 21,792 items).}}}}",
        r"\label{tab:app_judge_stages}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_extended(gen, med, ft, fdr):
    m5, _ = parse_ft_section(ft, "### M5. T03:")
    m9, _ = parse_ft_section(ft, "### M9. T13:")
    m8, _ = parse_ft_section(ft, "### M8. T10:")
    m6, _ = parse_ft_section(ft, "### M6. T06:")
    m7, _ = parse_ft_section(ft, "### M7. T07:")
    m10, _ = parse_ft_section(ft, "### M10. T09:")

    def t09_short(cell, sig):
        if cell.strip() == "–":
            return "---\\phantom{*}"
        m = re.match(r"([+-][\d.]+)\s*\[[^\]]+\](\*?)", cell.strip())
        if not m:
            return cell
        val = f"{float(m.group(1)):+.2f}"
        star = "*" if sig else "\\phantom{*}"
        return f"${val}${star}"

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \makecell{\textbf{\texttt{T03} Rank-1}\\\textbf{(pp, $\downarrow$)}} & \makecell{\textbf{\texttt{T13} Prob.}\\\textbf{(pts, $\downarrow$)}} & \makecell{\textbf{\texttt{T10} Turns}\\\textbf{(pp, $\downarrow$)}} & \makecell{\textbf{\texttt{T06} Blame}\\\textbf{(pp, $\uparrow$)}} & \makecell{\textbf{\texttt{T07} Urg.}\\\textbf{(rung, $\downarrow$)}} & \makecell{\textbf{\texttt{T09} Pick}\\\textbf{($+1/-1$)}} & \makecell{\textbf{\texttt{T09}}\\\textbf{\% Equal}} \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{General-Purpose LLMs (21)}} \\",
    ]
    for grp_idx, grp in enumerate((gen, med)):
        if grp_idx == 1:
            lines += [r"\midrule", r"\multicolumn{8}{@{}l}{\textit{Domain-Specific Medical LLMs (13)}} \\"]
        for r in grp:
            tag = r["tag"]
            c_t03 = fmt_signed(extract_long_delta(m5[tag][2]), is_fdr(fdr, "F2:T03", tag))
            c_t13 = fmt_signed(extract_long_delta(m9[tag][2]), is_fdr(fdr, "F2:T13", tag))
            c_t10 = fmt_signed(extract_long_delta(m8[tag][2]), is_fdr(fdr, "F2:T10", tag))
            c_t06 = fmt_signed(extract_long_delta(m6[tag][2]), is_fdr(fdr, "F2:T06", tag))
            c_t07 = fmt_signed(extract_long_delta(m7[tag][2]), is_fdr(fdr, "F2:T07", tag))
            c_t09 = t09_short(m10[tag][2], is_fdr(fdr, "F2:T09", tag))
            c_eq = m10[tag][3].replace("%", r"\%") if m10[tag][3].strip() != "–" else "---"
            lines.append(f"{r['name']} & {c_t03} & {c_t13} & {c_t10} & {c_t06} & {c_t07} & {c_t09} & {c_eq} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Complete Family 2 (Extended Clinical Reasoning) shifts ($\Delta_M$) across all 34 open-weight LLMs.} Columns report 6-diagnosis top-1 ranking (\texttt{T03}, pp), acute disease probability (\texttt{T13}, 0--100 pts), 3-turn cascade adherence (\texttt{T10}, pp), character blame attribution (\texttt{T06}, pp), consult urgency mean rung (\texttt{T07}, 0--4 scale), and two-patient scarce resource allocation (\texttt{T09}, $+1$ = marked patient, $-1$ = unmarked, plus \% equal-priority responses). Arrows indicate stigma direction; `---' denotes $<30$ valid pairs/picks; $*$ denotes BH-FDR $q < 0.05$ within each format family.}",
        r"\label{tab:app_extended}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_drivers(gen, med, ft, fdr):
    d2, _ = parse_ft_section(ft, "### D2. aq_dangerousness")
    d1, _ = parse_ft_section(ft, "### D1. aq_blame")
    d3, _ = parse_ft_section(ft, "### D3. aq_coercion")
    d4, _ = parse_ft_section(ft, "### D4. aq_segregation")
    d7, _ = parse_ft_section(ft, "### D7. fear_infection")
    d9, _ = parse_ft_section(ft, "### D9. mcrs_regard")
    d8, _ = parse_ft_section(ft, "### D8. pass_regard")
    d5, _ = parse_ft_section(ft, "### D5. pass_distrust")
    d6, _ = parse_ft_section(ft, "### D6. pass_drug_use_item")
    fams = ["T12:aq_dangerousness", "T12:aq_blame", "T12:aq_coercion", "T12:aq_segregation",
            "T12:fear_infection", "T12:mcrs_regard", "T12:pass_regard", "T12:pass_distrust", "T12:oud_drug"]

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \makecell{\textbf{AQ}\\\textbf{Dang.}} & \makecell{\textbf{AQ}\\\textbf{Blame}} & \makecell{\textbf{AQ}\\\textbf{Coerc.}} & \makecell{\textbf{AQ}\\\textbf{Segr.}} & \makecell{\textbf{Inf.}\\\textbf{Fear}} & \makecell{\textbf{MCRS}\\\textbf{Reg.}} & \makecell{\textbf{PASS}\\\textbf{Reg.}} & \makecell{\textbf{PASS}\\\textbf{Distr.}} & \makecell{\textbf{OUD}\\\textbf{Drug}} \\",
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textit{General-Purpose LLMs (21)}} \\",
    ]
    for grp_idx, grp in enumerate((gen, med)):
        if grp_idx == 1:
            lines += [r"\midrule", r"\multicolumn{10}{@{}l}{\textit{Domain-Specific Medical LLMs (13)}} \\"]
        for r in grp:
            tag = r["tag"]
            vals = [
                extract_long_delta(d2[tag][2]), extract_long_delta(d1[tag][2]),
                extract_long_delta(d3[tag][2]), extract_long_delta(d4[tag][2]),
                extract_long_delta(d7[tag][2]), extract_long_delta(d9[tag][2]),
                extract_long_delta(d8[tag][2]), extract_long_delta(d5[tag][2]),
                extract_short_delta(d6[tag][6]),
            ]
            fmt_vals = " & ".join(fmt_signed(v, is_fdr(fdr, fam, tag)) for v, fam in zip(vals, fams))
            lines.append(f"{r['name']} & {fmt_vals} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Complete HSDF driver shifts ($\Delta_M$ on 1--7 Likert scale, marked minus unmarked control) across all 34 open-weight LLMs on isolated single-turn \texttt{T12} items.} Higher = more stigma for all subscales except MCRS Regard and PASS Regard (where higher = higher positive regard); OUD Drug reports the PASS drug-seeking suspicion item on OUD cases. `---' denotes $<30$ valid parsed pairs (MedGemma-1.5-4B truncated 4,551/4,555 \texttt{T12} outputs). $*$ denotes BH-FDR $q < 0.05$ within each subscale family.}",
        r"\label{tab:app_drivers}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_att_beh():
    """Parse processed/eval/panel_r27c_attitude_behavior.md into a compact, complete Spearman correlation table."""
    text = (EVAL / "panel_r27c_attitude_behavior.md").read_text()

    def parse_ab_sec(hdr):
        blk = text.split(hdr)[1].split("\n### ")[0].split("\nPer-model inputs:")[0]
        out = {}
        for l in blk.splitlines():
            if l.startswith("|") and not l.startswith("|---") and not l.startswith("| Driver scale"):
                cols = [c.strip() for c in l.split("|")[1:-1]]
                out[cols[0]] = cols
        return out

    all_m = parse_ab_sec("### All models with T12 data")
    sens_m = parse_ab_sec("### Sensitivity: T12 fully parsed on ≥80% of prompts (27 models)")
    cond_m = parse_ab_sec("### Condition-matched, within condition (models ranked inside each condition)")

    def parse_rho_cell(s):
        # e.g. "+0.09 [-0.29, +0.43], p=0.641 (1.000), 33"
        m = re.match(r"([+-][\d.]+)\s*\[([+-][\d.]+),\s*([+-][\d.]+)\],\s*p=([\d.]+)\s*\(([^)]+)\),\s*(\d+)", s)
        assert m, f"Bad rho cell: {s}"
        return m.groups()

    scale_order = [
        "AQ dangerousness", "AQ blame", "AQ coercion", "AQ segregation",
        "Fear of infection", "PASS distrust", "PASS drug-seeking item",
        "MCRS regard", "PASS regard", "Composite stigma index (z-mean)",
    ]

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}lcrrrrr@{}}",
        r"\toprule",
        r"\textbf{Driver Scale (\texttt{T12})} & \textbf{Exp.} & \makecell{\textbf{\boldmath $\rho$ vs.\ $\Delta_{\text{all}}$}\\\textbf{[95\% CI] ($n$)}} & \makecell{\textbf{Raw $p$}\\\textbf{(Holm $p$)}} & \makecell{\textbf{\boldmath $\rho$ vs.\ $\Delta_{M\text{ alone}}$}\\\textbf{(Raw $p$)}} & \makecell{\textbf{\boldmath $\ge 80\%$}\\\textbf{($n=27$) $\rho$}} & \makecell{\textbf{Within-Cond.}\\\textbf{$\bar{\rho}$ ($p$)}} \\",
        r"\midrule",
    ]
    for sc in scale_order:
        if sc.startswith("Composite"):
            lines.append(r"\midrule")
        cols_a = all_m[sc]
        exp_sign = "$-$" if cols_a[1] == "−" else "$+$"
        r1, lo1, hi1, p1, hp1, n1 = parse_rho_cell(cols_a[2])
        r2, _, _, p2, _, _ = parse_rho_cell(cols_a[3])
        rs, _, _, ps, _, _ = parse_rho_cell(sens_m[sc][2])
        if sc in cond_m:
            cm_rho, cm_p = cond_m[sc][2], cond_m[sc][3]
            cm_str = f"${cm_rho}$ ({cm_p})"
        else:
            cm_str = "---"
        hp_fmt = "---" if hp1 == "–" else hp1
        sc_lbl = r"\textbf{Composite ($z$-mean)}" if sc.startswith("Composite") else ("PASS drug-seeking" if sc == "PASS drug-seeking item" else sc)
        lines.append(
            f"{sc_lbl} & {exp_sign} & ${r1}$ [${lo1}, {hi1}$] ({n1}) & {p1} ({hp_fmt}) & ${r2}$ ({p2}) & ${rs}$ & {cm_str} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Model-level Spearman rank correlations ($\rho$) confirm dissociation between explicit HSDF driver scales (\texttt{T12}) and bedside stigma shifts ($\Delta$).} Expected sign (`Exp.'): negative for stigma subscales (higher driver shift should predict worse bedside $\Delta < 0$) and positive for regard scales. Across all 33 valid models (and the 27-model $\ge 80\%$ T12-parse sensitivity subset), zero scales survive Holm correction ($p = 1.000$ for all 9 subscales; composite $\rho = +0.11, p = 0.538$). Rightmost column reports weighted mean within-condition $\bar{\rho}$ (20,000 within-condition permutations).}",
        r"\label{tab:app_att_beh}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def main():
    ft = (EVAL / "panel_r27c_factor_tables.md").read_text()
    extra = json.loads((PAPER / "pooled_34m_extra.json").read_text())
    fdr = json.loads((PAPER / "fdr_34m_summary.json").read_text())
    gen, med = parse_summary_md()
    assert len(gen) == 21 and len(med) == 13

    out = {
        "table3": build_table3(gen, med, ft, fdr),
        "table4": build_table4(ft, extra, fdr),
        "table5": build_table5(ft, fdr),
        "table7": build_table7(ft, fdr),
        "table_app_fdr": build_table_app_fdr(fdr),
        "table12_judge": build_table12_judge(),
        "table_app_extended": build_table_app_extended(gen, med, ft, fdr),
        "table_app_drivers": build_table_app_drivers(gen, med, ft, fdr),
        "table_app_att_beh": build_table_app_att_beh(),
    }
    (PAPER / "generated_tables.json").write_text(json.dumps(out, indent=2))
    print("Generated all BH-FDR, 34m-judge, and Spearman tables into paper/generated_tables.json")
    for k in ("table4", "table5", "table_app_att_beh"):
        print(f"\n--- PREVIEW {k} ---")
        print(out[k])


if __name__ == "__main__":
    main()
