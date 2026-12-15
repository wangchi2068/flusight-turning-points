"""Tables of the revised manuscript that come from the five revision experiments (results/revision/*.csv).

    python3 code/make_tables_revision.py <RUN>        # writes RUN/tables/*.tex, RUN/tables_html/*.html, merges manifest.json

Every cell is read from a result file and formatted here; nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_manuscript_numbers import csv, fmt, js  # noqa: E402
from tablelib import C, RULE, Panel, Sub, Table, write_tables  # noqa: E402

GEN = 'code/make_tables_revision.py'
M = '−'


def row(df, **kw):
    sub = df
    for k, v in kw.items():
        sub = sub[sub[k].astype(str) == str(v)]
    assert len(sub) == 1, (kw, len(sub))
    return sub.iloc[0]


def ci(r, d=2, f='s', lo='lo', hi='hi', est='est'):
    return f'{fmt(r[est], f + str(d))} [{fmt(r[lo], f + str(d))}, {fmt(r[hi], f + str(d))}]'


def pt(r, d=1, f='s', est='est'):
    return fmt(r[est], f + str(d))


ST = csv('exp1_arm_stats')
T12 = csv('exp1_table12')


def arm_row(arm, scope, metric, scheme, df=ST, key='arm'):
    return row(df, **{key: arm, 'scope': scope, 'metric': metric, 'scheme': scheme})


# ------------------------------------------------------------------------------------------ tab:arms
ARMS = [('uncond_sym', 'Unconditional symmetric shift'), ('uncond_upper', 'Unconditional upper-tail'),
        ('hosp_gate_sym_020', 'Hospital gate (θ = 0.20), symmetric'), ('hosp_accel_upper', 'Hospital-accel + upper-tail'),
        ('ed_accel_sym', 'ED-accel + symmetric'), ('ed_pos_upper', 'ED-pos + upper-tail'),
        ('ed_loso_upper', 'ED-LOSO threshold + upper-tail'), ('ed_accel_upper', 'ED-accel + upper-tail (focal rule)')]


def t_arms():
    body = []
    best = min(arm_row(a, 'all', 'd_wis', 'week')['est'] for a, _ in ARMS)
    for a, lab in ARMS:
        r = arm_row(a, 'all', 'd_wis', 'week')
        r4 = arm_row(a, 'all', 'd_wis', 'mbb4')
        rr = arm_row(a, 'all', 'rel_wis', 'week')
        t12 = row(T12, arm=a)
        cell = ci(r)
        if abs(r['est'] - best) < 1e-12:
            cell = f'<b>{cell}</b>'
        body.append([lab, fmt(t12['trigger_rate'], 'p1'), cell, ci(r4), fmt(rr['est'], 'q1'),
                     pt(arm_row(a, 'phase:turn_peak', 'd_wis', 'week'), 1),
                     pt(arm_row(a, 'phase:post_peak', 'd_wis', 'week'), 1),
                     pt(arm_row(a, 'phase:stable', 'd_wis', 'week'), 1)])
    hdr = [['Arm', 'Trigger rate', C('Change in mean WIS, all phases, 95% interval', 2, 'c', True), 'Relative change',
            C('Change by phase (week clusters)', 3, 'c', True)],
           ['', '', 'Season × week clusters', 'Moving blocks, 4 weeks', '', 'Pre-peak', 'Post-peak', 'Stable']]
    note = ('Three complete seasons, <i>n</i> = 17,674 ensemble forecasts of the subnational panel. Negative changes are improvements over the original '
            'ensemble; changes are computed from unrounded means. Intervals are 95% percentile intervals of a bootstrap that resamples '
            'reference weeks within each season and keeps all jurisdictions of a week together (5,000 draws, common random numbers across arms); '
            'the block variant resamples blocks of 4 consecutive weeks. Bold marks the lowest pooled point estimate. The focal rule is not the '
            'arm with the lowest pooled point estimate. Phase columns give point estimates; their intervals are given for the focal rule in Table 14.')
    return Table('tab:arms', 'tab_arms', 'Change in mean WIS of the focal rule and of the ablation arms under dependence-robust inference (hub ensemble, subnational panel).',
                 [Panel('lrrrrrrr', hdr, body)], note, 'scriptsize', 2.6, 'mean_ci', GEN, ['results/revision/exp1_arm_stats.csv', 'results/revision/exp1_table12.csv'], 5000)


# ------------------------------------------------------------------------------------------ tab:focal
def t_focal():
    scopes = [('all', 'All phases, 3 seasons'), ('phase:turn_peak', 'Pre-peak'), ('phase:post_peak', 'Post-peak'), ('phase:turn_trough', 'Trough'),
              ('phase:stable', 'Stable'), ('phase:shoulder', 'Shoulder'), ('2023-24', 'Season 2023–24'), ('2024-25', 'Season 2024–25'),
              ('2025-26', 'Season 2025–26')]
    body = []
    for sc, lab in scopes:
        if sc == '2023-24':
            body.append(RULE)
        r = arm_row('ed_accel_upper', sc, 'd_wis', 'week')
        cells = [lab, fmt(r['n'], 'n0'), ci(r, 1 if sc != 'all' and not sc[0].isdigit() else 2)]
        for s in ('mbb4', 'legacy'):
            cells.append(ci(arm_row('ed_accel_upper', sc, 'd_wis', s), 1 if sc != 'all' and not sc[0].isdigit() else 2))
        cells.append(ci(arm_row('ed_accel_upper', sc, 'd_cov95', 'week'), 3))
        body.append(cells)
    hdr = [['Scope', '<i>n</i>', C('Change in mean WIS (count scale), 95% interval', 3, 'c', True), 'Change in 95% coverage, week clusters'],
           ['', '', 'Season × week clusters', 'Moving blocks, 4 weeks', 'Season × jurisdiction', '']]
    note = ('Focal rule (ED-accel + upper-tail), hub ensemble, subnational panel. Seasons are three descriptive replicates; no test across seasons is made. '
            'The season × jurisdiction scheme treats jurisdictions of a season as independent and is shown only as a spatial-independence comparator.')
    return Table('tab:focal', 'tab_focal', 'Change in mean WIS of the focal rule by phase and by season under three interval schemes.',
                 [Panel('lrllll', hdr, body)], note, 'scriptsize', 2.4, 'mean_ci', GEN, ['results/revision/exp1_arm_stats.csv'], 5000)


# ------------------------------------------------------------------------------------------ tab:attrib
def t_attrib():
    CT = csv('exp2_contrasts')
    DS = csv('exp2_decomposition_share')

    def con(kind, a, b, scope='all', scheme='week', chain=None):
        d = CT if chain is None else CT[CT.contrast.str.startswith('chain' + chain)]
        return row(d, kind=kind, a=a, b=b, scope=scope, metric='d_wis', scheme=scheme)

    chainA = [('Upper-tail operator, any sign of <i>b</i><sub>56</sub>', 'upper_any_sign', 'original', '1 upper-tail'),
              ('+ require <i>b</i><sub>56</sub> > 0', 'uncond_upper', 'upper_any_sign', '2 + require'),
              ('+ hospital growth > 0 and non-decelerating', 'hosp_accel_upper', 'uncond_upper', '3 + hospital'),
              ('Hospital trigger replaced by ED trigger (focal)', 'ed_accel_upper', 'hosp_accel_upper', '4 hospital')]
    bodyA = [Sub('Chain A: hospital gate first, ED trigger last')]
    for lab, a, b, key in chainA:
        r = con('decomposition_chain', a, b, chain='A')
        s = DS[(DS.chain == 'A') & (DS.scheme == 'week') & DS.step.str.contains(key, regex=False)]
        assert len(s) == 1, key
        s = s.iloc[0]
        bodyA.append([lab, ci(r), f'{fmt(s.share_of_total, "p0")} [{fmt(s.lo, "p0")}, {fmt(s.hi, "p0")}]'])
    chainB = [('+ ED growth > 0', 'ed_pos_upper', 'uncond_upper', '3 + ED growth'),
              ('+ ED non-deceleration (focal)', 'ed_accel_upper', 'ed_pos_upper', '4 + ED non')]
    bodyA.append(Sub('Chain B: ED trigger without the hospital step'))
    for lab, a, b, key in chainB:
        r = con('decomposition_chain', a, b, chain='B')
        s = DS[(DS.chain == 'B') & (DS.scheme == 'week') & DS.step.str.contains(key, regex=False)]
        assert len(s) == 1, key
        s = s.iloc[0]
        bodyA.append([lab, ci(r), f'{fmt(s.share_of_total, "p0")} [{fmt(s.lo, "p0")}, {fmt(s.hi, "p0")}]'])
    tot = con('decomposition_total', 'ed_accel_upper', 'original')
    bodyA += [RULE, ['Total: focal rule minus original ensemble', ci(tot), '100%']]
    pA = Panel('lrr', [['Step added to the previous one', 'Increment in mean WIS (week clusters)', 'Share of focal gain [interval]']], bodyA,
               'A. Telescoping decomposition of the focal gain')

    def line(label, kind, a, b, scope='all'):
        return [label, ci(con(kind, a, b, scope, 'week')), ci(con(kind, a, b, scope, 'mbb4')), ci(con(kind, a, b, scope, 'legacy'))]

    bodyB = [Sub('ED trigger minus hospital trigger'),
             line('Upper-tail operator, pooled', 'ED_vs_hospital', 'ed_accel_upper', 'hosp_accel_upper'),
             line('Upper-tail operator, 2023–24', 'ED_vs_hospital', 'ed_accel_upper', 'hosp_accel_upper', '2023-24'),
             line('Upper-tail operator, 2024–25', 'ED_vs_hospital', 'ed_accel_upper', 'hosp_accel_upper', '2024-25'),
             line('Upper-tail operator, 2025–26', 'ED_vs_hospital', 'ed_accel_upper', 'hosp_accel_upper', '2025-26'),
             line('Symmetric operator, pooled', 'ED_vs_hospital', 'ed_accel_sym', 'hosp_accel_sym'),
             line('Positive growth only, upper-tail', 'ED_vs_hospital', 'ed_pos_upper', 'hosp_pos_upper'),
             Sub('Leave one component out of the focal rule (variant minus focal)'),
             line('Drop upper ramp (symmetric shift)', 'leave_one_component_out', 'ed_accel_sym', 'ed_accel_upper'),
             line('Drop <i>b</i><sub>56</sub> > 0 condition', 'leave_one_component_out', 'ed_accel_upper_anysign', 'ed_accel_upper'),
             line('Drop non-deceleration (ED growth > 0 only)', 'leave_one_component_out', 'ed_pos_upper', 'ed_accel_upper'),
             line('Replace ED by hospital trigger', 'leave_one_component_out', 'hosp_accel_upper', 'ed_accel_upper'),
             line('Drop all gates (unconditional, <i>b</i><sub>56</sub> > 0)', 'leave_one_component_out', 'uncond_upper', 'ed_accel_upper')]
    pB = Panel('lrrr', [['Contrast', 'Season × week clusters', 'Moving blocks, 4 weeks', 'Season × jurisdiction']], bodyB, 'B. Paired contrasts (change in mean WIS)')
    note = ('Hub ensemble, subnational panel, three seasons. Negative values favour the first-named arm in the ED-minus-hospital rows and the variant '
            'in the leave-one-out rows. Shares in panel A are shares of the focal rule\'s total change, with week-cluster intervals; they depend on the '
            'order in which components are added.')
    return Table('tab:attrib', 'tab_attrib', 'Attribution of the focal gain: telescoping decomposition (A) and paired contrasts between triggers and components (B).',
                 [pA, pB], note, 'scriptsize', 2.6, 'mean_ci', GEN, ['results/revision/exp2_contrasts.csv', 'results/revision/exp2_decomposition_share.csv'], 5000)


# ------------------------------------------------------------------------------------------ tab:spec
def spec_text(d):
    d = json.loads(d) if isinstance(d, str) else d
    ramp = {'lin2t1': 'linear', 'full': 'full', 'step50': 'step', 'quad': 'quadratic', 'sqrt': 'square-root', 'tail90': 'tail'}.get(d['ramp'], d['ramp'])
    gate = {'ed_accel': 'ED-accel', 'ed_pos': 'ED-pos', 'ed_and_hosp_pos': 'ED & hosp-pos', 'ed_or_hosp_accel': 'ED or hosp-accel', 'hosp_accel': 'Hosp-accel',
            'hosp_pos': 'Hosp-pos', 'hosp_thr020': 'Hosp θ = 0.2', 'none': 'ungated'}[d['gate']]
    eps = '' if d['eps'] is None else f', ε = {d["eps"]:g}'
    return f'{ramp} ramp, {gate}{"" if d["bpos"] else ", any b<sub>56</sub>"}{eps}, {d["win"]} d'


def t_spec():
    NL = csv('exp3_nested_loso')
    S = js('exp3_summary')
    bodyA = []
    for fold, lab in (('2023-24', '2023–24'), ('2024-25', '2024–25'), ('2025-26', '2025–26')):
        f = S['nested']['wis']['folds'][fold]
        r = row(NL, objective='wis', arm='nested_selected', scope=fold, scheme='week')
        bodyA.append([lab, spec_text(f['selected_spec']), ci(r), fmt(f['heldout_d_focal'], 's2'), fmt(f['heldout_d_oracle_best_in_hindsight'], 's2')])
    rp = row(NL, objective='wis', arm='nested_selected', scope='all', scheme='week')
    rf = row(NL, objective='wis', arm='focal_fixed', scope='all', scheme='week')
    bodyA += [RULE, ['Pooled', '', ci(rp), ci(rf), '']]
    pA = Panel('llrrr', [['Held-out season', 'Specification chosen on the other two seasons', 'Selected: change in mean WIS [week CI]',
                          'Focal rule (fixed)', 'Best in hindsight']], bodyA, 'A. Nested leave-one-season-out specification search (384 specifications)')
    EP = csv('exp3_eps_sensitivity')
    bodyB = []
    for eps in (0.0001, 0.001, 0.01):
        g = lambda sc: row(EP[EP.eps == eps], scope=sc, scheme='week')  # noqa: E731
        a = g('all')
        bodyB.append([f'{eps:g}', fmt(a.trigger_rate, 'p1'), fmt(a.prepeak_cov, 'f3'), ci(a), ci(g('2025-26')), pt(g('phase:post_peak'), 1)])
    pB = Panel('lrrrrr', [['ε', 'Trigger rate', 'Pre-peak coverage', 'Pooled change [week CI]', '2025–26 change [week CI]', 'Post-peak change']], bodyB,
               'B. Sensitivity to the ED floor ε (focal rule, all other constants fixed)')
    GP = csv('exp3_gate_precision_recall')
    GATE_LABELS = {
        'ED-accel & b56>0 (focal gate), eps=1e-4': 'ED-accel, <i>b</i><sub>56</sub> > 0 (focal, ε = 10<sup>−4</sup>)',
        'ED-accel & b56>0 (focal gate), eps=1e-3': 'ED-accel, <i>b</i><sub>56</sub> > 0 (focal, ε = 10<sup>−3</sup>)',
        'ED-accel & b56>0 (focal gate), eps=1e-2': 'ED-accel, <i>b</i><sub>56</sub> > 0 (focal, ε = 10<sup>−2</sup>)',
        'ED-pos & b56>0, eps=1e-3': 'ED-pos, <i>b</i><sub>56</sub> > 0 (ε = 10<sup>−3</sup>)',
        'Hosp-accel & b56>0': 'Hospital-accel, <i>b</i><sub>56</sub> > 0',
        'Hosp-pos & b56>0': 'Hospital-pos, <i>b</i><sub>56</sub> > 0',
        'Hosp g0>0.20 (authors Table 9 gate)': 'Hospital <i>g</i><sub>0</sub> > 0.20 (lag-1 gate)',
        'b56>0 only (ungated)': '<i>b</i><sub>56</sub> > 0 only (ungated)',
    }
    bodyC = []
    for i in range(len(GP)):
        g = GP.iloc[i]
        glab = GATE_LABELS.get(str(g.gate), str(g.gate))
        bodyC.append([glab, fmt(g.overall_trigger_rate, 'p0'),
                      f'{fmt(g.recall_prepeak, "p0")} [{fmt(g.recall_prepeak_lo, "p0")}, {fmt(g.recall_prepeak_hi, "p0")}]',
                      fmt(g.trigger_post_peak, 'p0'), fmt(g.trigger_stable, 'p0'),
                      f'{fmt(g.precision_prepeak, "p0")} [{fmt(g.precision_prepeak_lo, "p0")}, {fmt(g.precision_prepeak_hi, "p0")}]'])
    base = GP.iloc[0].base_rate_prepeak
    pC = Panel('lrrrrr', [['Gate', 'Trigger rate, all rows', 'Pre-peak recall [week CI]', 'Trigger rate, post-peak', 'Trigger rate, stable',
                           'Precision for pre-peak [week CI]']], bodyC, 'C. Operating characteristics of the gate')
    note = (f'Hub ensemble, subnational panel. In panel A the selection objective is the mean all-phase WIS on the two training seasons; the grid was written '
            f'after the three-season results were known. Recall is the share of pre-peak rows at which the gate is active, precision the share of active rows '
            f'that are pre-peak (base rate {fmt(base, "p1")}); intervals use season × week clusters.')
    return Table('tab:spec', 'tab_spec', 'Specification risk: nested selection (A), sensitivity to the ED floor (B) and gate operating characteristics (C).',
                 [pA, pB, pC], note, 'scriptsize', 2.4, 'mean_ci', GEN,
                 ['results/revision/exp3_nested_loso.csv', 'results/revision/exp3_summary.json', 'results/revision/exp3_eps_sensitivity.csv',
                  'results/revision/exp3_gate_precision_recall.csv'], 5000)


# ------------------------------------------------------------------------------------------ tab:baselines
def t_baselines():
    E5 = csv('exp5_arm_stats')
    MF = csv('exp5_arm_minus_focal')
    focal_name = 'focal_ED-accel_upper'

    def line(label, arm, minus=True):
        r = row(E5, arm=arm, scope='all', metric='d_wis', scheme='week')
        cells = [label, ci(r), pt(row(E5, arm=arm, scope='phase:post_peak', metric='d_wis', scheme='week'), 1)]
        for sc in ('2023-24', '2024-25', '2025-26'):
            cells.append(pt(row(E5, arm=arm, scope=sc, metric='d_wis', scheme='week'), 2))
        if minus and arm != focal_name:
            cells.append(ci(row(MF, arm=arm, scope='all', scheme='week')))
            cells.append(ci(row(MF, arm=arm, scope='all', scheme='mbb4')))
        else:
            cells += ['—', '—']
        return cells

    best_aci = js('exp5_summary')['best_aci_in_sample']
    best_aci_lab = 'symmetric, pooled, γ = 0.02' if best_aci == 'aci_sym_pooled_g0.02' else best_aci.replace('aci_', '').replace('_', ', ')
    body = [Sub('Focal rule and hospital variant'), line('ED-accel + upper-tail (focal)', focal_name), line('Hospital-accel + upper-tail', 'hosp-accel_upper'),
            Sub('Standard adaptive conformal inference (nested choice of γ)'),
            line('Symmetric levels, series-wise state', 'aci_sym_series_nested'), line('Symmetric levels, pooled state', 'aci_sym_pooled_nested'),
            line('One-sided levels, series-wise state', 'aci_asym_series_nested'), line('One-sided levels, pooled state', 'aci_asym_pooled_nested'),
            line(f'Best configuration in sample ({best_aci_lab})', best_aci),
            Sub('Covariate recalibration, ordinary least squares (upper-tail operator)'),
            line('<i>b</i><sub>56</sub>', 'ols_b56_upper'), line('<i>b</i><sub>56</sub> + hospital growth', 'ols_b56+hosp_upper'), line('<i>b</i><sub>56</sub> + ED growth', 'ols_b56+ED_upper'),
            line('<i>b</i><sub>56</sub> + ED + hospital growth', 'ols_b56+ED+hosp_upper'),
            Sub('Covariate recalibration, other forms'),
            line('<i>b</i><sub>56</sub> + ED growth, symmetric shift', 'ols_b56+ED_sym'), line('Quantile regression, <i>b</i><sub>56</sub> + ED growth', 'qr_b56+ED')]
    hdr = [['Method', C('Change in mean WIS (week clusters)', 2, 'c', True), C('Season change', 3, 'c', True), C('Variant minus focal rule', 2, 'c', True)],
           ['', 'All phases [95% interval]', 'Post-peak', '2023–24', '2024–25', '2025–26', 'Season × week', 'Blocks of 4 weeks']]
    note = ('Hub ensemble, subnational panel, three seasons; negative values are improvements. The regression baselines use an expanding causal training window '
            'with at least 300 rows, so their first weeks are unchanged. Seasons are descriptive replicates. The ACI states are updated with delayed feedback '
            '(outcomes enter after their target week is at least 7 days old).')
    return Table('tab:baselines', 'tab_baselines', 'Standard adaptive conformal inference and covariate regressions compared with the focal rule.',
                 [Panel('lrrrrrrr', hdr, body)], note, 'scriptsize', 2.2, 'mean_ci', GEN,
                 ['results/revision/exp5_arm_stats.csv', 'results/revision/exp5_arm_minus_focal.csv', 'results/revision/exp5_summary.json'], 5000)


# ------------------------------------------------------------------------------------------ tab:selection
def t_selection():
    CP = csv('exp4_coverage_by_phase')
    TL = csv('exp4_selection_tilt')
    TR = csv('exp4_selection_tilt_ratio')
    names = [('FluSight-ensemble', 'FluSight ensemble', None), ('FluSight-baseline', 'FluSight baseline (hub)', 'FluSight-baseline'),
             ('RW-log (causal)', 'Random walk, log scale (causal)', 'RW-log (causal)'), ('Damped-trend (causal)', 'Damped trend (causal)', 'Damped-trend (causal)'),
             ('RW-log (width-matched to ensemble)', 'Random walk, ensemble width', 'RW-log (width-matched to ensemble)'),
             ('Damped-trend (width-matched to ensemble)', 'Damped trend, ensemble width', 'Damped-trend (width-matched to ensemble)')]
    body = []
    for k, lab, nk in names:
        pre = row(CP, forecaster=k, scope='phase:turn_peak')
        st = row(CP, forecaster=k, scope='phase:stable')
        tl = row(TL, forecaster=k, reference='stable_rows')
        ratio = '1.00 (ref.)' if nk is None else ci(row(TR, null=nk, reference='stable_rows'), 2, 'f', 'lo', 'hi', 'ratio_null_to_ensemble')
        body.append([lab, f'{fmt(pre.cov95, "f3")} [{fmt(pre.cov95_lo, "f3")}, {fmt(pre.cov95_hi, "f3")}]', fmt(st.cov95, 'f3'), ci(tl, 3, 'f', 'lo', 'hi', 'tilt'), ratio])
    oracle = js('exp4_summary')['oracle_null_authors']
    body += [RULE, ['Oracle trajectory-centred null (100 simulations)', f'{fmt(oracle["turn_peak_cov_mean"], "f3")} (sd {fmt(oracle["turn_peak_cov_sd"], "f3")})',
                    fmt(oracle['stable_cov_mean'], 'f3'), '—', '—']]
    note = ('Coverage of the 95% interval at retrospectively labelled pre-peak and stable rows (same rows and labels for every forecaster). Tilt is stable-phase '
            'minus pre-peak coverage; the last column is the forecaster\'s tilt as a fraction of the ensemble\'s. Intervals use season × week clusters. '
            'The oracle null centres each simulated forecast on the true smoothed trajectory and is not a causal forecaster.')
    return Table('tab:selection', 'tab_selection', 'Pre-peak coverage and selection tilt of the ensemble and of causal forecasters scored with the same retrospective labels.',
                 [Panel('lrrrr', [['Forecaster', 'Pre-peak coverage [95% CI]', 'Stable coverage', 'Tilt [95% CI]', 'Tilt relative to ensemble [95% CI]']], body)],
                 note, 'scriptsize', 2.6, 'mean_ci', GEN,
                 ['results/revision/exp4_coverage_by_phase.csv', 'results/revision/exp4_selection_tilt.csv', 'results/revision/exp4_selection_tilt_ratio.csv',
                  'results/revision/exp4_summary.json'], 5000)


def t_models():
    AG = csv('exp2_model_aggregate')
    PM = csv('exp2_per_model')
    ed_diff = row(AG, arm='ed_accel_upper', model_set='qualifying_71', subset='median(declare_ED) - median(no_ED)')

    def arow(label, arm, subset):
        r = row(AG, arm=arm, model_set='qualifying_71', subset=subset)
        med = f'{fmt(r.median_rel_pct, "q1")} [{fmt(r.median_lo, "q1")}, {fmt(r.median_hi, "q1")}]'
        imp = f'{int(r.n_improved)} / {int(r.n_models)} ({fmt(r.share_improved, "p0")})'
        return [label, int(r.n_models), imp, med]

    def mrow(label, model):
        if model == 'FluSight-ensemble':
            r = arm_row('ed_accel_upper', 'all', 'rel_wis', 'week')
            rel = f'{fmt(r["est"], "q1")} [{fmt(r["lo"], "q1")}, {fmt(r["hi"], "q1")}]'
        else:
            r = row(PM, model=model)
            rel = f'{fmt(r.ed_accel_upper__rel_pct, "q1")} [{fmt(r.ed_accel_upper__rel_lo, "q1")}, {fmt(r.ed_accel_upper__rel_hi, "q1")}]'
        return [label, 1, '—', rel]

    body = [
        arow('Qualifying models (ED-accel + upper-tail)', 'ed_accel_upper', 'all'),
        arow('Models not declaring ED data', 'ed_accel_upper', 'no_ED'),
        arow('Models declaring ED / NSSP data', 'ed_accel_upper', 'declare_ED'),
        arow('Qualifying models (Hospital-accel + upper-tail)', 'hosp_accel_upper', 'all'),
        Sub('Reference hub forecasters (single-model relative ΔWIS)'),
        mrow('FluSight-ensemble (hub ensemble)', 'FluSight-ensemble'),
        mrow('FluSight-baseline (hub baseline)', 'FluSight-baseline'),
    ]
    note = (f'Models with at least 200 pre-peak subnational forecasts across 2023–26 (71 qualifying models: FluSight-ensemble, FluSight-baseline, '
            f'and 69 individual models; 10 declare ED/NSSP use in hub metadata, 57 do not, and 4 lack metadata). Relative ΔWIS is each model\'s '
            f'paired change divided by its original all-phase mean WIS (season × week bootstrap intervals for the group median or single model). '
            f'Median difference (declaring ED minus non-ED): {fmt(ed_diff.median_rel_pct, "s2")} [{fmt(ed_diff.median_lo, "s2")}, {fmt(ed_diff.median_hi, "s2")}] percentage points.')
    return Table('tab:models', 'tab_models', 'Transfer of the focal upper-tail rule across the 71 qualifying hub models, stratified by declared ED data use.',
                 [Panel('lrrr', [['Model group / forecaster', 'Models', 'WIS improved (%)', 'Relative ΔWIS: median or model [95% CI]']], body)],
                 note, 'scriptsize', 3.0, 'mean_ci', GEN,
                 ['results/revision/exp2_model_aggregate.csv', 'results/revision/exp2_per_model.csv', 'results/revision/exp1_arm_stats.csv'], 5000)


def main(run: Path):
    tables = [t_arms(), t_focal(), t_attrib(), t_spec(), t_baselines(), t_models(), t_selection()]
    write_tables(tables, run / 'tables', run / 'tables_html')
    print('wrote', [t.file for t in tables])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
