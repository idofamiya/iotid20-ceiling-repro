"""Generate LaTeX tables straight from the result files so the paper cannot drift from the data."""
import json

N = json.load(open("numbers.json"))
C = json.load(open("ceiling_by_featureset.json"))["feature_sets"]
PAPER = {"binary": (99.60, 99.09, 99.17, 99.02), "type": (98.15, 97.51, 97.23, 97.73),
         "subtype": (86.76, 85.55, 87.28, 85.25)}  # acc, F1, precision, recall (Tables 3,5,6)
TN = {"binary": "Normal vs.\\ attack", "type": "Attack type", "subtype": "Attack subtype"}
T = ["binary", "type", "subtype"]


def pm(key, m, scale=1, nd=2):
    mean, sd = N[key][m]
    mean *= scale
    if sd is None:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f}$\\pm${sd * scale:.{nd}f}"


# Table: reproduction under the paper's own protocol
rows = []
for t in T:
    rows.append(f"{TN[t]} & {PAPER[t][0]:.2f} & {N[f'{t}|A|cnngru']['acc'][0]:.2f} & "
                f"{pm(f'{t}|A|rf','acc')} & {C['all_flow'][t]['accuracy_ceiling_pct']:.2f} & "
                f"{C['all_flow'][t]['balanced_accuracy_ceiling_pct']:.2f} \\\\")
open("tab_repro.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Accuracy (\%) under the original evaluation protocol (A). CNN-GRU: our reimplementation, 20\,\% stratified sample, one seed. RF: Random Forest on the full data, mean$\pm$std over five seeds. The last two columns give the label-ambiguity ceiling of the 76 flow features on the real data (Sect.~\ref{sec:ceiling}).}
\label{tab:repro}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
 & Reported & CNN-GRU & RF & \multicolumn{2}{c}{Ceiling} \\
\cmidrule(lr){5-6}
Task & \cite{qaddos2024} & (A) & (A) & Acc. & Bal.\ acc. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Table: ceilings by feature set
FS = [("paper51", "Paper's 51 features~\\cite{qaddos2024}"), ("all_flow", "All 76 flow features"),
      ("flow+ports", "+ ports, protocol"), ("flow+ids", "+ ports, protocol, IPs")]
rows = []
for k, lab in FS:
    d = C[k]
    rows.append(f"{lab} & {d['n_features']} & {d['binary']['unique_vectors']:,} & "
                f"{d['type']['rows_in_conflicting_vectors_pct']:.1f} & {d['subtype']['rows_in_conflicting_vectors_pct']:.1f} & "
                f"{d['binary']['accuracy_ceiling_pct']:.2f} & {d['type']['accuracy_ceiling_pct']:.2f} & "
                f"{d['subtype']['accuracy_ceiling_pct']:.2f} \\\\".replace(",", "{,}"))
rows.append(r"\midrule" + "\nReported by~\\cite{qaddos2024} & & & & & 99.60 & 98.15 & 86.76 \\\\")
open("tab_ceiling.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Label-ambiguity ceiling of IoTID20 for different feature sets: number of distinct feature vectors, share of rows whose vector also occurs with another label (attack type / subtype), and the highest accuracy any classifier can reach on the real data (\%).}
\label{tab:ceiling}
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & & Distinct & \multicolumn{2}{c}{Ambiguous rows (\%)} & \multicolumn{3}{c}{Accuracy ceiling (\%)} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Feature set & \#feat. & vectors & Type & Subtype & Binary & Type & Subtype \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Table: protocols A / B / D, RF, 5 seeds
rows = []
for t in T:
    a, b, d = (N[f"{t}|{p}|rf"]["mf1"][0] for p in "ABD")
    rows.append(f"\\multirow{{4}}{{*}}{{{TN[t]}}}"
                f" & Accuracy & {pm(f'{t}|A|rf','acc')} & {pm(f'{t}|B|rf','acc')} & {pm(f'{t}|D|rf','acc')} & \\\\")
    rows.append(f" & Balanced acc. & {pm(f'{t}|A|rf','bal')} & {pm(f'{t}|B|rf','bal')} & {pm(f'{t}|D|rf','bal')} & \\\\")
    rows.append(f" & Macro-F1 & {pm(f'{t}|A|rf','mf1')} & {pm(f'{t}|B|rf','mf1')} & {pm(f'{t}|D|rf','mf1')} & "
                f"{a-b:.1f} / {b-d:.1f} \\\\")
    rows.append(f" & MCC & {pm(f'{t}|A|rf','mcc',nd=3)} & {pm(f'{t}|B|rf','mcc',nd=3)} & {pm(f'{t}|D|rf','mcc',nd=3)} & \\\\")
    rows.append(r"\midrule")
rows = rows[:-1]
syn = " / ".join(f"{100*N[f'{t}|A|rf']['synth'][0]:.0f}" for t in T)
cp = " / ".join(f"{100*N[f'{t}|{p}|rf']['copy'][0]:.0f}" for p, t in (("A", "binary"), ("B", "binary"), ("D", "binary")))
open("tab_protocols.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Random Forest under the three evaluation protocols (full data, mean$\pm$std over five seeds; MCC unitless, others in \%). The last column gives the macro-F1 inflation attributable to oversampling before the split (A$-$B) and to duplicate vectors shared by training and test data (B$-$D).}
\label{tab:protocols}
\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{llcccc}
\toprule
Task & Metric & A (original) & B (split first) & D (grouped) & A$-$B\,/\,B$-$D \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Table: CNN-GRU A vs B
rows = []
for t in T:
    rows.append(f"{TN[t]} & {N[f'{t}|A|cnngru']['acc'][0]:.2f} & {N[f'{t}|B|cnngru']['acc'][0]:.2f} & "
                f"{N[f'{t}|A|cnngru']['mf1'][0]:.2f} & {N[f'{t}|B|cnngru']['mf1'][0]:.2f} & "
                f"{N[f'{t}|A|cnngru']['mcc'][0]:.3f} & {N[f'{t}|B|cnngru']['mcc'][0]:.3f} & "
                f"{N[f'{t}|A|cnngru']['train_min'][0]:.0f} & {N[f'{t}|A|rf']['train_min'][0]:.1f} \\\\")
open("tab_cnngru.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Reimplemented CNN-GRU (20\,\% stratified sample, one seed) under Protocols A and B, and training time on a CPU-only desktop: CNN-GRU on the 20\,\% sample vs.\ RF on the full data (Protocol A, minutes; RF time excludes oversampling).}
\label{tab:cnngru}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{Accuracy} & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{MCC} & \multicolumn{2}{c}{Train (min)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Task & A & B & A & B & A & B & CNN-GRU & RF \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("synthetic share A:", syn, "| copy-in-train A/B/D binary:", cp)
for t in T:
    a, b, d = (N[f"{t}|{p}|rf"]["mf1"][0] for p in "ABD")
    print(t, "A-B", round(a-b, 2), "B-D", round(b-d, 2), "A-D", round(a-d, 2))
