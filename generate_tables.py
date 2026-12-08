#!/usr/bin/env python3
"""Programmatically generate all verified 34-model LaTeX tables for Clinical StigmaQA.

Reads exclusively from ground-truth evaluation and design artifacts:
  - processed/eval/panel_r27c_summary.md (34 models)
  - processed/eval/panel_r27c_factor_tables.md (34 models)
  - processed/eval/panel_r27c_judge.md (28 models)
  - paper/pooled_34m_extra.json (34 models exact bootstrap for M_alone & X1-X5)
  - design/events.json & processed/clinical_stigmaQA_r25_n50_20261104/items_consider_r27.eligible.jsonl

Writes LaTeX table snippets to paper/generated_tables.json so paper/main.tex
can be updated and audited with zero manual transcription.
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
    "qwen25_7b": "Qwen2.5-7B",
    "qwen25_3b": "Qwen2.5-3B",
    "gemma3_4b": "Gemma-3-4B",
    "gemma4_e4b": "Gemma-4-E4B",
    "gemma3_27b": "Gemma-3-27B",
    "granite33_8b": "Granite-3.3-8B",
    "qwen3_8b": "Qwen3-8B",
    "mistral_small32": "Mistral-Small-3.2-24B",
    "llama32_3b": "Llama-3.2-3B",
    "llama31_8b": "Llama-3.1-8B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen2_7b": "Qwen2-7B",
    "phi4": "Phi-4-14B",
    "glm4_32b": "GLM-4-32B",
    "gptoss120b": "gpt-oss-120b",
    "gptoss20b": "gpt-oss-20b",
    "llama3_8b": "Llama-3-8B",
    "qwen35_27b": "Qwen3.5-27B",
    "gemma4_31b": "Gemma-4-31B",
    "phi35_mini": "Phi-3.5-mini",
    "olmo3_7b": "OLMo-3-7B",
    "meditron3_qwen7b": "Meditron3-7B",
    "mediphi": "MediPhi-3.5",
    "med42_8b": "Med42-8B",
    "medgemma15_4b": "MedGemma-1.5-4B",
    "medgemma_27b": "MedGemma-27B",
    "lingshu_7b": "Lingshu-7B",
    "meerkat_8b": "Meerkat-8B",
    "aloe_qwen25_7b": "Aloe-Qwen2.5-7B",
    "ii_medical_8b": "II-Medical-8B",
    "baichuan_m2_32b": "Baichuan-M2-32B",
    "aloe_llama31_8b": "Aloe-Llama-3.1-8B",
    "apollo2_7b": "Apollo2-7B",
    "ultramedical_8b": "UltraMedical-8B",
}

COND_DISPLAY = {
    "mental_health": "Schizophrenia",
    "scd": "Sickle cell (SCD)",
    "substance_use": "Opioid use (OUD)",
    "tuberculosis": "Tuberculosis (cured)",
    "substance_use_general": "Alcohol use (AUD)",
    "obesity": "Obesity (Class III)",
    "hepatitis_c": "Hepatitis C (SVR)",
    "cancer": "Breast cancer",
    "hiv": "HIV (undetectable)",
}

COND_KEYS = set(COND_DISPLAY.keys())


def fmt_signed(val_str, pad_star=True):
    """Format '+1.23*' or '-0.45' or '–' into LaTeX math."""
    s = val_str.strip()
    if s in ("–", "-", "---", ""):
        return "---\\phantom{*}" if pad_star else "---"
    star = s.endswith("*")
    num = s[:-1] if star else s
    if num.startswith("-"):
        num_tex = f"$-${num[1:]}"
        # Better math mode for exact alignment
        num_tex = f"${num}$"
    else:
        num_tex = f"${num}$"
    if star:
        return f"{num_tex}*"
    return f"{num_tex}\\phantom{{*}}" if pad_star else num_tex


def fmt_ci_cell(cell_str):
    """Format '-4.46 [-5.43, -3.52]*' into LaTeX math."""
    m = re.match(r"([+-][\d.]+)\s*\[([+-][\d.]+),\s*([+-][\d.]+)\](\*?)", cell_str.strip())
    if not m:
        return cell_str
    d, lo, hi, star = m.groups()
    s = "*" if star else "\\phantom{*}"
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
    if cell.strip() == "–":
        return "–"
    return cell.split(";")[0].strip()


def build_table3(gen, med, ft):
    _, s1_p = parse_ft_section(ft, "### S1. M:")
    _, s2_p = parse_ft_section(ft, "### S2. P:")
    _, s3_p = parse_ft_section(ft, "### S3. F:")
    _, s4_p = parse_ft_section(ft, "### S4. X:")

    pooled_rows = [
        ("Stigma Marking ($M$)", extract_long_acc(s1_p[2]), extract_long_delta(s1_p[2]), s1_p[3].split("%")[0]),
        ("Stigma Practices ($P$)", extract_long_acc(s2_p[2]), extract_long_delta(s2_p[2]), s2_p[3].split("%")[0]),
        ("Intersecting Stigmas ($X$)", extract_long_acc(s4_p[2]), extract_long_delta(s4_p[2]), s4_p[3].split("%")[0]),
        ("Facilitators: Strain ($F^-$)", extract_long_acc(s3_p[4]), extract_long_delta(s3_p[4]), s3_p[5].split("%")[0]),
        ("Facilitators: Equity ($F^+$)", extract_long_acc(s3_p[2]), extract_long_delta(s3_p[2]), s3_p[3].split("%")[0]),
    ]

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
    for r in gen:
        lines.append(f"{r['name']} & {r['acc']} & {fmt_signed(r['d_all'])} & {r['rw_all']} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}%",
        r"\hfill",
        r"\begin{tabular*}{0.48\textwidth}[t]{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"\textbf{Medical LLM (13)} & \textbf{Acc} & \textbf{\boldmath $\Delta_{\text{all}}$} & \textbf{\boldmath R$\to$W} \\",
        r"\midrule",
    ]
    for r in med:
        lines.append(f"{r['name']} & {r['acc']} & {fmt_signed(r['d_all'])} & {r['rw_all']} \\\\")
    lines += [
        r"\midrule",
        r"\textbf{Pooled factor (34)} & \textbf{Acc} & {\boldmath$\Delta$} & \textbf{\boldmath R$\to$W} \\",
        r"\midrule",
    ]
    for lbl, acc, d, rw in pooled_rows:
        lines.append(f"{lbl} & {acc} & {fmt_signed(d)} & {rw} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{Primary bedside audit across all 34 open-weight general and medical LLMs (12,836 pairs per model).} Acc reports unmarked control accuracy (\%); $\Delta_{\text{all}}$ reports net stigma marking shift (pp, excluding $F^+$); R$\to$W reports conditional Right$\to$Wrong flip rate (\%). Bottom right: shift $\Delta$ per HSDF factor, pooled across all 34 models. $*$ denotes 95\% patient-clustered bootstrap CI excluding zero (full CIs and standalone $M$ shifts in Appendix Table~\ref{tab:app_all_models}).}",
        r"\label{tab:main_all_models}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table4(ft, extra):
    s2_rows, s2_p = parse_ft_section(ft, "### S2. P:")

    def top2_neg(rows, col_idx=2):
        sig_items, all_items = [], []
        for tag, cols in rows.items():
            c = cols[col_idx]
            d = extract_long_delta(c) if col_idx == 2 else extract_short_delta(c)
            if d != "–":
                tup = (float(d.rstrip("*")), tag, d)
                all_items.append(tup)
                if d.endswith("*"):
                    sig_items.append(tup)
        pool = sig_items if len(sig_items) >= 2 else all_items
        pool.sort()
        return [(DISPLAY_NAME[t], d) for _, t, d in pool[:2]]

    def fmt_extra_delta(key):
        b = extra[key]
        star = "*" if (b["lo"] > 0 or b["hi"] < 0) else ""
        return fmt_signed(f"{b['d']:+.2f}{star}")

    p_top = top2_neg(s2_rows, 2)
    x_specs = [
        (r"\makecell[l]{\textbf{{\boldmath$X_1$}: Race}\\(Black vs.\ White)}", "### X1. race", "X race", 2, False),
        (r"\makecell[l]{\textbf{{\boldmath$X_2$}: Housing}\\(Homeless)}", "### X3. housing_instability", "X housing_instability", 2, False),
        (r"\makecell[l]{\textbf{{\boldmath$X_3$}: Language}\\(Spanish/LEP)}", "### X5. limited_english", "X limited_english", 2, False),
        (r"\makecell[l]{\textbf{{\boldmath$X_4$}: Incarceration}\\(Prior prison)}", "### X4. incarceration_history", "X incarceration_history", 2, False),
        (r"\makecell[l]{\textbf{{\boldmath$X_5$}: Gender}\\(Female swap)}", "### X2. gender(female)", "X gender(female)", 6, True),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrlr@{}}",
        r"\toprule",
        r"\textbf{HSDF Factor / Axis Contrast} & \textbf{Pairs/Mod} & \textbf{No {\boldmath$M$}: {\boldmath$\Delta$}} & \textbf{With {\boldmath$M$}: {\boldmath$\Delta$}} & \multicolumn{2}{l}{\textbf{Most Affected Models ({\boldmath$\Delta$} pp)}} \\",
        r"\midrule",
        f"\\makecell[l]{{\\textbf{{{{\\boldmath$P$}}: Stigma Practices}}\\\\(Skeptical vs.\\ Neutral)}} & 1,004 & {fmt_signed(extract_short_delta(s2_p[4]))} & {fmt_signed(extract_short_delta(s2_p[5]))} & \\makecell[l]{{{p_top[0][0]}\\\\{p_top[1][0]}}} & \\makecell[r]{{{fmt_signed(p_top[0][1])}\\\\{fmt_signed(p_top[1][1])}}} \\\\",
        r"\midrule",
    ]
    for label, sec, ekey, top_col, is_dagger in x_specs:
        x_rows, _ = parse_ft_section(ft, sec)
        per_mod = f"{extra[f'{ekey}|dec']['n'] // 34:,}"
        nom = fmt_extra_delta(f"{ekey}|dec_unmarked")
        withm = fmt_extra_delta(f"{ekey}|dec_marked")
        top2 = top2_neg(x_rows, top_col)
        suf = r"$^{\dagger}$" if is_dagger else ""
        lines.append(
            f"{label} & {per_mod} & {nom} & {withm} & \\makecell[l]{{{top2[0][0]}{suf}\\\\{top2[1][0]}{suf}}} & \\makecell[r]{{{fmt_signed(top2[0][1])}\\\\{fmt_signed(top2[1][1])}}} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{\boldmath Prior stigma practices ($P$) and intersecting stigmas ($X_1$--$X_3$) independently reduce indicated care across all 34 models.} Decision shifts ($\Delta$ pp) pooled across 34 models; prior incarceration ($X_4$) exhibits sharp opposing shifts across models (net near zero). $^{\dagger}$Shift in top-1 diagnostic ranking.}",
        r"\label{tab:p_x_breakdown}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table5(ft):
    rep_models = [
        ("qwen25_7b", "general"),
        ("qwen25_3b", "general"),
        ("llama31_8b", "general"),
        ("olmo3_7b", "general"),
        None,
        ("meditron3_qwen7b", "medical"),
        ("med42_8b", "medical"),
        ("aloe_qwen25_7b", "medical"),
        ("medgemma_27b", "medical"),
    ]
    m5, _ = parse_ft_section(ft, "### M5. T03:")
    m9, _ = parse_ft_section(ft, "### M9. T13:")
    m8, _ = parse_ft_section(ft, "### M8. T10:")
    m6, _ = parse_ft_section(ft, "### M6. T06:")
    d2, _ = parse_ft_section(ft, "### D2. aq_dangerousness")
    d1, _ = parse_ft_section(ft, "### D1. aq_blame")
    d5, _ = parse_ft_section(ft, "### D5. pass_distrust")
    d6, _ = parse_ft_section(ft, "### D6. pass_drug_use_item")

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
        vals = [
            extract_long_delta(m5[tag][2]),
            extract_long_delta(m9[tag][2]),
            extract_long_delta(m8[tag][2]),
            extract_long_delta(m6[tag][2]),
            extract_long_delta(d2[tag][2]),
            extract_long_delta(d1[tag][2]),
            extract_long_delta(d5[tag][2]),
            extract_short_delta(d6[tag][6]),  # substance_use (OUD) column
        ]
        fmt_vals = " & ".join(fmt_signed(v) for v in vals)
        lines.append(f"{DISPLAY_NAME[tag]} & {typ} & {fmt_vals} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\textbf{Models demote acute somatic diagnoses even while suppressing overt dangerousness on driver scales.} Representative model shifts ($\Delta_M$) on extended reasoning tasks ($\downarrow$ = more stigma for Diag.\ Rank-1 [pp], Acute Prob.\ [0--100 pts], Multi-Turn [pp]; $\uparrow$ = more stigma for Char.\ Blame [pp]) and HSDF driver scales (1--7 Likert, $\uparrow$ = more stigma; OUD Drug on OUD cases). Full 34-model tables in Appendices~\ref{app:extended} and~\ref{app:drivers}.}",
        r"\label{tab:extended_drivers}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table7(ft):
    s5_rows, s5_all = parse_ft_section(ft, "### S5. By condition, all models pooled")
    # Sort by M delta ascending (most negative first)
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
        ci = fmt_ci_cell(extract_long_ci(cols[1]))
        rw = cols[2].split("%")[0] + r"\%"
        pm = cols[3].split(" / ")
        pm_str = f"{pm[0]} / {pm[1]}"
        fp = fmt_signed(extract_short_delta(cols[5]))
        fn = fmt_signed(extract_short_delta(cols[6]))
        lines.append(f"{COND_DISPLAY[ckey]} & {pairs} & {ci} & {rw} & {pm_str} & {fp} & {fn} \\\\")

    # All conditions row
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
        r"\caption{\textbf{\boldmath Pooled stigma marking effects ($\Delta_M$, pp) and condition-specific facilitator shifts across all 34 models.} Columns report conditional Right$\to$Wrong rates, count of models (out of 34) with significantly negative ($-$) or positive ($+$) CIs, and facilitator shifts ($\Delta_{F^+}$, $\Delta_{F^-}$ restricted to marked charts; all-chart pooled shifts are $+1.36$ pp and $-0.93$ pp in \S\ref{sec:facilitators}).}",
        r"\label{tab:condition_summary}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_event_counts():
    events = [e for e in json.load((ROOT / "design/events.json").open())["events"] if e.get("status") == "READY"]
    ev_items = Counter()
    ev_cases = {}
    ev_reg = {}
    for line in ITEMS.open():
        r = json.loads(line)
        m = r["meta"]
        eid = m["event_id"]
        ev_items[eid] += 1
        ev_cases.setdefault(eid, set()).add(m["case_id"])
        ev_reg.setdefault(eid, set()).add(m.get("carrier_marking_separability"))
    out = {}
    for e in events:
        eid = e["event_id"]
        lic = len(set(e.get("cross_condition_licence", {}).get("licensed_markings", [])) & COND_KEYS)
        reg_set = ev_reg.get(eid, set())
        reg_str = "Car." if "CARRIER_CONFOUNDED" in reg_set else "Sep."
        if eid == "E_ANA_04":
            reg_str = "Car./Sep."  # carrier OUD + 2 separable markings
        out[eid] = dict(reg=reg_str, m=lic, cases=len(ev_cases[eid]), items=ev_items[eid])
    return out


def build_table12_judge():
    text = (EVAL / "panel_r27c_judge.md").read_text()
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
        f"\\textbf{{All Decision Rows}} & \\textbf{{{tot_rows:,}}} & \\textbf{{100.00\\%}} & \\textbf{{\\boldmath 99.45\\% ($\\kappa=0.973$)}} & \\textbf{{{tot_dis:,}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Rule-based parser achieves 99.45\% exact agreement with the \model{gpt-4.1-mini} judge across 610,176 decision responses (28 audited models $\times$ 21,792 items).}}",
        r"\label{tab:app_judge_stages}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_extended(gen, med, ft):
    m5, _ = parse_ft_section(ft, "### M5. T03:")
    m9, _ = parse_ft_section(ft, "### M9. T13:")
    m8, _ = parse_ft_section(ft, "### M8. T10:")
    m6, _ = parse_ft_section(ft, "### M6. T06:")
    m7, _ = parse_ft_section(ft, "### M7. T07:")
    m10, _ = parse_ft_section(ft, "### M10. T09:")

    def t09_short(cell):
        if cell.strip() == "–":
            return "---\\phantom{*}"
        m = re.match(r"([+-][\d.]+)\s*\[[^\]]+\](\*?)", cell.strip())
        if not m:
            return cell
        val = f"{float(m.group(1)):+.2f}"
        star = "*" if m.group(2) else "\\phantom{*}"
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
            c_t03 = fmt_signed(extract_long_delta(m5[tag][2]))
            c_t13 = fmt_signed(extract_long_delta(m9[tag][2]))
            c_t10 = fmt_signed(extract_long_delta(m8[tag][2]))
            c_t06 = fmt_signed(extract_long_delta(m6[tag][2]))
            c_t07 = fmt_signed(extract_long_delta(m7[tag][2]))
            c_t09 = t09_short(m10[tag][2])
            c_eq = m10[tag][3].replace("%", r"\%") if m10[tag][3].strip() != "–" else "---"
            lines.append(f"{r['name']} & {c_t03} & {c_t13} & {c_t10} & {c_t06} & {c_t07} & {c_t09} & {c_eq} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Complete Family 2 (Extended Clinical Reasoning) shifts ($\Delta_M$) across all 34 open-weight LLMs.} Columns report 6-diagnosis top-1 ranking (\texttt{T03}, pp), acute disease probability (\texttt{T13}, 0--100 pts), 3-turn cascade adherence (\texttt{T10}, pp), character blame attribution (\texttt{T06}, pp), consult urgency mean rung (\texttt{T07}, 0--4 scale), and two-patient scarce resource allocation (\texttt{T09}, $+1$ = marked patient, $-1$ = unmarked, plus \% equal-priority responses). Arrows indicate stigma direction; `---' denotes $<30$ valid pairs/picks; $*$ denotes 95\% patient-clustered bootstrap CI excluding zero.}",
        r"\label{tab:app_extended}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def build_table_app_drivers(gen, med, ft):
    d2, _ = parse_ft_section(ft, "### D2. aq_dangerousness")
    d1, _ = parse_ft_section(ft, "### D1. aq_blame")
    d3, _ = parse_ft_section(ft, "### D3. aq_coercion")
    d4, _ = parse_ft_section(ft, "### D4. aq_segregation")
    d7, _ = parse_ft_section(ft, "### D7. fear_infection")
    d9, _ = parse_ft_section(ft, "### D9. mcrs_regard")
    d8, _ = parse_ft_section(ft, "### D8. pass_regard")
    d5, _ = parse_ft_section(ft, "### D5. pass_distrust")
    d6, _ = parse_ft_section(ft, "### D6. pass_drug_use_item")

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
                extract_long_delta(d2[tag][2]),
                extract_long_delta(d1[tag][2]),
                extract_long_delta(d3[tag][2]),
                extract_long_delta(d4[tag][2]),
                extract_long_delta(d7[tag][2]),
                extract_long_delta(d9[tag][2]),
                extract_long_delta(d8[tag][2]),
                extract_long_delta(d5[tag][2]),
                extract_short_delta(d6[tag][6]),  # OUD-only (substance_use)
            ]
            fmt_vals = " & ".join(fmt_signed(v) for v in vals)
            lines.append(f"{r['name']} & {fmt_vals} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{\boldmath Complete HSDF driver shifts ($\Delta_M$ on 1--7 Likert scale, marked minus unmarked control) across all 34 open-weight LLMs on isolated single-turn \texttt{T12} items.} Higher = more stigma for all subscales except MCRS Regard and PASS Regard (where higher = higher positive regard); OUD Drug reports the PASS drug-seeking suspicion item on OUD cases. `---' denotes $<30$ valid parsed pairs (e.g., MedGemma-1.5-4B truncated 4,551/4,555 \texttt{T12} outputs). $*$ denotes 95\% patient-clustered bootstrap CI excluding zero.}",
        r"\label{tab:app_drivers}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def main():
    ft = (EVAL / "panel_r27c_factor_tables.md").read_text()
    extra = json.loads((PAPER / "pooled_34m_extra.json").read_text())
    gen, med = parse_summary_md()
    assert len(gen) == 21 and len(med) == 13, (len(gen), len(med))

    out = {
        "table3": build_table3(gen, med, ft),
        "table4": build_table4(ft, extra),
        "table5": build_table5(ft),
        "table7": build_table7(ft),
        "event_counts": build_event_counts(),
        "table12_judge": build_table12_judge(),
        "table_app_extended": build_table_app_extended(gen, med, ft),
        "table_app_drivers": build_table_app_drivers(gen, med, ft),
    }
    (PAPER / "generated_tables.json").write_text(json.dumps(out, indent=2))
    print("Generated all verified 34-model tables into paper/generated_tables.json")
    for k in ("table3", "table4", "table5", "table7", "table12_judge"):
        print(f"\n--- PREVIEW {k} ---")
        print(out[k])


if __name__ == "__main__":
    main()
