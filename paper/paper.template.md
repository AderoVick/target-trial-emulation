---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
doi: "{{paper_doi}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent statistician  
Working paper · {{date_text}} · Simulation study  
[DOI {{paper_doi}}](https://doi.org/{{paper_doi}}) · [Interactive analysis]({{base_url}}#demo) · [Code and data]({{repo_url}})

## Abstract

Health systems decide every day when to intensify treatment for chronic disease, yet randomised trials of the decision rule itself are rare. Routine records can stand in for such a trial if the analysis copes with confounding that changes over time, with patients whose care departs from the strategy, with loss to follow-up and with competing deaths, and if the data can say when they cannot answer the question. I specify a target trial that compares two strategies in a simulated primary-care population: intensify treatment at the first visit with a measured marker of at least {{theta_lo}}%, or of at least {{theta_hi}}%. The outcome is the three-year risk of a major adverse cardiovascular event (MACE), with other deaths left to occur as they would. I emulate the trial by cloning, censoring and weighting, and compare five estimators: an unweighted per-protocol analysis, inverse probability weighting, sequential-regression g-computation, longitudinal targeted maximum likelihood estimation (TMLE) with main-term models, and the proposed longitudinal TMLE whose nuisance models are cross-fitted ensembles. I analysed {{replicates_total}} simulated cohorts across {{n_scen}} scenarios. Earlier intensification lowered the simulated risk by {{trabs_rd_nonlinear}} percentage points in the nonlinear scenario and {{trabs_rd_base}} points in the other four. In the base scenario, the proposed estimator's bias was {{b_tmle_sl_rd_base}} points and its 95% intervals covered the truth in {{cov_tmle_sl_rd_base}} of cohorts, while the unweighted analysis overstated the benefit by {{relb_unadjusted_rd_base}}. When the treatment and outcome mechanisms had thresholds and interactions, main-term targeted estimation was biased by {{b_tmle_rd_nonlinear}} points against a true {{tr_rd_nonlinear}}, and cross-fitted ensembles halved that bias, to {{b_tmle_sl_rd_nonlinear}}. When clinicians followed a strict guideline, the largest weight for the {{theta_hi}} strategy reached its cap in {{atcap80_strict}} of cohorts; the weighted and targeted estimators stayed nearly unbiased, but their standard errors rose by about a third and their intervals for the {{theta_hi}} strategy's risk covered {{cov0_ipw_r80_strict}} (weighting) and {{cov0_tmle_sl_r80_strict}} (proposed) of the time. When an unrecorded frailty drove both treatment and outcome, every adjusted estimator overstated the benefit by about {{babs_tmle_sl_rd_hidden}} points, {{relb_tmle_sl_rd_hidden}} of the true effect, and the proposed estimator's coverage fell to {{cov_tmle_sl_rd_hidden}}. A negative-control outcome analysed the same way flagged {{nco_fire_hidden}} of those cohorts against {{nco_fire_base}} of the base cohorts. Flexible doubly robust estimation fixes the problems it is designed for and none of the others; protocols, positivity diagnostics and negative controls should travel with every emulated trial.

**Keywords** · target trial emulation, causal inference, dynamic treatment strategies, clone-censor-weight, targeted maximum likelihood estimation, super learner, competing risks, negative control outcomes, positivity

## 1. Introduction

A patient with type 2 diabetes-like disease is on first-line therapy. At each visit the clinician measures a marker and decides whether to add a second drug. Guidelines differ on the threshold, and the choice is a trade: intensify early, at a modest marker level, and many patients take an extra drug for years; intensify late and some patients spend longer at the level that raises their cardiovascular risk. A trial that randomised patients to "intensify at {{theta_lo}}%" or "intensify at {{theta_hi}}%" and followed them for three years would settle the question for that population. Such trials of *strategies*, rather than of drugs, are slow, expensive and seldom run.

Electronic health records contain the same patients, visits, markers, prescriptions and outcomes, at scale. Target trial emulation (Hernán and Robins 2016) is the discipline of asking the records the trial's question: write the protocol of the trial one would have run, then mimic each element with observational data. Doing so removes errors that have nothing to do with confounding, such as immortal time and the selection of prevalent users (Suissa 2008; Hernán 2018), but it leaves the hard statistical problem in place. In this question the marker both drives the decision to intensify and is lowered by intensification; it is a confounder affected by prior treatment, and ordinary regression adjustment fails (Robins 1986). The g-methods handle it, under assumptions that the data can only partly check.

This paper asks three practical questions. Which estimators recover the effect of a dynamic strategy when every confounder is recorded, and how honest are their intervals? What happens when the nuisance models are wrong, when the data barely contain patients who follow one strategy, or when the cohort is small? And when the records miss a confounder, can the analysis tell? I answer them with a simulation in which the true effect is known, so that every estimate can be scored. The code, the simulated data and an interactive version of the analysis are public.

## 2. Related work

**Target trials and dynamic strategies.** Hernán and Robins (2016) set out the protocol-first approach; Hernán and Robins (2020) give the full treatment. Strategies that depend on evolving patient data ("start when the marker crosses θ") are dynamic regimes. Cain et al. (2010) compared such regimes for when to start treatment by cloning each patient into every strategy their data are compatible with at baseline, censoring each clone when its care deviates, and weighting by the inverse probability of remaining uncensored. Hernán (2018) explains why the same device avoids immortal-time bias for strategies defined over time.

**G-methods and double robustness.** Robins (1986) introduced the g-formula for time-varying treatments; inverse probability weighting of marginal structural models (Robins, Hernán and Brumback 2000; Cole and Hernán 2008) and sequential regression, the iterated conditional expectation form of the g-formula (Bang and Robins 2005), are its two common estimators. Each depends on one set of models: the weights on the treatment and censoring models, sequential regression on the outcome models. Doubly robust estimators combine them. Longitudinal targeted maximum likelihood estimation (van der Laan and Gruber 2012; Petersen et al. 2014) updates each sequential regression so that the estimate solves the efficient influence curve equation, which gives consistency if either set of models is right and valid intervals from the influence curve. Pairing it with an ensemble of learners, the super learner (van der Laan, Polley and Hubbard 2007), and fitting nuisance models on data held out from the patient they predict for (Chernozhukov et al. 2018) reduces the risk that a misspecified or overfitted model drives the answer.

**Competing events and diagnostics.** With death as a competing event the "total effect" leaves deaths to occur as they would under each strategy, so a strategy can lower MACE risk partly by keeping patients alive (Young et al. 2020). Weighting fails when some patients have almost no chance of following a strategy; Petersen et al. (2012) describe how such positivity violations inflate variance and bias, and how to diagnose them. A negative-control outcome, one the treatment cannot cause but that shares the suspected confounders, turns hidden confounding into a testable prediction (Lipsitch, Tchetgen Tchetgen and Cohen 2010); calibrating against many such outcomes is now routine in some observational networks (Schuemie et al. 2014). Simulation studies of these methods should report bias, precision and coverage with their own Monte Carlo error (Morris, White and Crowther 2019).

## 3. The target trial and its emulation

**Table 1.** The protocol of the target trial, and how the simulated records emulate it.

| Element | Target trial | Emulation in the records |
|---|---|---|
| Eligibility | Adults on first-line therapy, not yet intensified, with a recorded marker at enrolment | Every simulated patient at quarter 1, which always includes a visit |
| Strategies | Intensify at the first visit at which the measured marker is at least θ, and not before; θ = {{theta_lo}}% or {{theta_hi}}% | The same rule applied to recorded visits and readings; visits happen as they would |
| Assignment | Random | Each patient is cloned into both strategies at baseline; confounding is handled by weighting or modelling |
| Time zero | Enrolment | Quarter 1 for every clone, so no follow-up time is lost or gained between arms |
| Follow-up | {{K}} quarters, until MACE, death or loss to follow-up | The same; a clone is censored when its recorded treatment first departs from its strategy |
| Outcome | MACE by the end of year {{years}} | The same |
| Contrast | Per-protocol: risk had everyone followed the strategy and stayed in care; deaths left to occur (total effect) | Risk difference ψ({{theta_lo}}) − ψ({{theta_hi}}) |
| Analysis | Compare risks between arms | Five estimators (Section 4), each with a 95% interval |

### 3.1 Data and estimand

Patients $i = 1, \dots, n$ are followed for quarters $k = 1, \dots, K$ with $K = {{K}}$. In quarter $k$ the record holds, in this order: a comorbidity score $Z_k$; whether there was a visit, $V_k$, and if so the measured marker $M_k$; whether the patient is on intensified treatment, $A_k$ (once started, treatment continues); loss to follow-up during the quarter, $C_k$; and the outcome, a MACE ($Y_k = 1$), a death from another cause ($D_k = 1$) or neither. Baseline covariates $W$ are age, sex, prior cardiovascular disease, a deprivation index and the entry marker. $R_k$ marks patients still at risk at the start of quarter $k$, and $\bar H_k$ the recorded history up to and including $V_k$ and $M_k$.

The strategy with threshold θ prescribes

$$d^\theta_k = \max_{j \le k}\; V_j\, \mathbb 1\{M_j \ge \theta\},$$

intensification from the first visit whose reading reaches θ. A patient *follows* the strategy through quarter $k$ if $A_j = d^\theta_j$ for every $j \le k$. The estimand is the three-year risk had every patient followed the strategy and no one been lost,

$$\psi(\theta) = \Pr\Big(\textstyle\sum_{k=1}^{K} Y_k^{\,g_\theta,\,\bar c = 0} = 1\Big),$$

and the target contrast is $\psi({{theta_lo}}) - \psi({{theta_hi}})$. Deaths are not prevented in this hypothetical world, so ψ is a cumulative incidence in the presence of a competing event.

### 3.2 Identification

Under consistency, positivity (every patient whose history is compatible with a strategy has a non-zero chance of continuing to follow it and of staying in care) and sequential exchangeability (given the recorded history, the decision to intensify and the loss to follow-up in each quarter are independent of the potential outcomes), ψ(θ) equals the longitudinal g-formula. Written as iterated conditional expectations,

$$Q_{K+1} \equiv 0, \qquad Q_k = \mathrm E\big[\,Y_k + (1 - Y_k - D_k)\,Q_{k+1} \;\big|\; \bar H_k,\ \bar A_k = \bar d^\theta_k,\ C_k = 0,\ R_k = 1\,\big],$$

$$\psi(\theta) = \mathrm E\,[\,Q_1\,],$$

where each $Q_{k+1}$ is evaluated on the history with treatment set by the strategy. Sequential exchangeability is the assumption no estimator can rescue; the hidden-frailty scenario below is built to break it.

## 4. Estimators

All five estimators work on the cloned data: each patient contributes to each strategy for as long as their recorded care follows it.

### 4.1 Weights

Let $\delta_k = V_k (1 - A_{k-1}) R_k$ mark decision points, visits at which an untreated patient could be intensified. Two models are fitted to the observed data: $g^A_k(\bar H_k) = \Pr(A_k = 1 \mid \delta_k = 1, \bar H_k)$ and $g^C_k = \Pr(C_k = 1 \mid R_k = 1, \bar H_k, A_k)$. The probability of having followed strategy θ and stayed in care through quarter $k$ is

$$\pi_k = \prod_{j \le k} \Big[\, g^A_j{}^{\,\delta_j d^\theta_j}\, \big(1 - g^A_j\big)^{\delta_j (1 - d^\theta_j)} \,\Big]\, \big(1 - g^C_j\big),$$

and the weight is $W_k = 1 / \max(\pi_k, {{g_min}})$, so no patient counts more than {{w_max}} times.

### 4.2 Per-protocol risks, unweighted and weighted

Let $S_{ik}$ indicate that patient $i$ is at risk in quarter $k$, has followed the strategy through $k$ and was not lost in $k$. The weighted hazards of MACE and of death are

$$\hat h^Y_k = \frac{\sum_i S_{ik} W_{ik} Y_{ik}}{\sum_i S_{ik} W_{ik}}, \qquad \hat h^D_k = \frac{\sum_i S_{ik} W_{ik} D_{ik}}{\sum_i S_{ik} W_{ik}},$$

and the weighted Aalen–Johansen estimate of the risk is

$$\hat\psi_{\text{IPW}}(\theta) = \sum_{k=1}^{K} \hat h^Y_k \prod_{j < k} \big(1 - \hat h^Y_j - \hat h^D_j\big).$$

With all weights equal to one this is the naive per-protocol estimate ("unadjusted" below), which censors deviators without asking why they deviated. Weighting with correctly specified $g^A$ and $g^C$ recovers ψ(θ) (Cain et al. 2010; Young et al. 2020).

### 4.3 Sequential regression

G-computation by sequential regression (Bang and Robins 2005) estimates the $Q_k$ of Section 3.2 backwards in time. In quarter $k$, among patients with $S_{ik} = 1$, regress the pseudo-outcome $\tilde Y_{ik} = Y_{ik} + (1 - Y_{ik} - D_{ik})\, \hat Q_{k+1}(\bar H_{i,k+1})$ on the history, with time on treatment set to the strategy's; predict $\hat Q_k$ for every patient who followed the strategy through $k-1$, whether or not they deviated or were lost in quarter $k$. The estimate is the mean of $\hat Q_1$. It depends on all $K$ outcome regressions being right.

### 4.4 Longitudinal targeted maximum likelihood

Longitudinal TMLE (van der Laan and Gruber 2012) runs the same recursion and, at each step, updates the regression before passing it back:

$$\operatorname{logit} Q^*_k = \operatorname{logit} \hat Q_k + \varepsilon_k,$$

where $\varepsilon_k$ is the intercept of a logistic regression of $\tilde Y_{k}$ on $\operatorname{logit} \hat Q_k$ as an offset, among patients with $S_{k} = 1$, weighted by $W_{k}$. Because the update solves $\sum_i S_{ik} W_{ik} (\tilde Y_{ik} - Q^*_{k,i}) = 0$ at every $k$, the final estimate $\hat\psi_{\text{TMLE}} = n^{-1} \sum_i Q^*_1(\bar H_{i1})$ solves the efficient influence curve equation, with influence curve

$$\hat D_i = \sum_{k=1}^{K} S_{ik} W_{ik} \big(\tilde Y_{ik} - Q^*_{k}(\bar H_{ik})\big) + Q^*_1(\bar H_{i1}) - \hat\psi_{\text{TMLE}}.$$

The estimator is consistent if either the outcome regressions or the treatment and censoring models are consistent, and asymptotically efficient if both are. The two targeted estimators differ only in their nuisance models: main-term logistic regressions for "TMLE, main-term models"; cross-fitted ensembles for the proposed estimator.

### 4.5 Cross-fitted ensembles

Each nuisance model in the proposed estimator, $g^A$, $g^C$ and every $Q_k$, is a convex combination of four penalised logistic learners: main terms; main terms plus linear splines with knots at the quartiles of each continuous feature; splines plus the pairwise products of six key features of each model (such as age, prior disease, comorbidity, the latest reading and time on treatment) with a stronger ridge penalty; and the intercept alone. The sequential regressions accept fractional pseudo-outcomes. Patients are split into five folds; every learner is fitted five times, each time leaving one fold out, and each patient's predictions come only from models that did not see that patient. The ensemble weights minimise the cross-validated log-loss of the out-of-fold predictions (van der Laan, Polley and Hubbard 2007). All learners are fitted by Newton's method with step-halving, which keeps each fit stable when an outcome is rare; an early version without step-halving occasionally diverged in small cohorts and produced absurd estimates, a failure mode worth testing for in any implementation.

### 4.6 Intervals

For the two targeted estimators the standard error is $\operatorname{sd}(\hat D)/\sqrt n$, and the risk difference uses the difference of the two influence curves. For the other three, the standard error is the standard deviation over {{boot}} bootstrap resamples of patients, refitting every model each time. All intervals are $\hat\psi \pm 1.96\,\widehat{\text{se}}$.

### 4.7 Two diagnostics

*Positivity.* For each strategy I report the share of patients still following it at the start of the last quarter, the largest weight, and the share of person-quarters whose weight was capped.

*Negative-control outcome.* The records also contain a first admission for a condition that intensification cannot cause, but whose risk rises with age, female sex and frailty. I apply the proposed estimator, with the same treatment and censoring models, to this admission (with MACE and death as competing events) and record whether the 95% interval for the strategy contrast excludes zero. Because preventing MACE keeps patients at risk of the admission for longer, the true contrast is not exactly zero (it is {{nco_tr_base}} points); the test is nonetheless the one an analyst would run.

## 5. The simulated health system

The simulation is a stylised primary-care cohort loosely modelled on glycaemic control in type 2 diabetes, with a marker on a glycated-haemoglobin-like percentage scale. Every coefficient is a simulation parameter chosen to give a plausible-looking cohort, not an estimate of any real drug's effect. The results describe the methods.

### 5.1 Patients, marker and visits

Age is normal with mean 63 and standard deviation 9 years (truncated to 40–85); 45% of patients are women; an unrecorded frailty $U \sim N(0,1)$ raises the chance of prior cardiovascular disease; a deprivation index $d$ is standard normal. Each patient has a set point $s = 7.45 + 0.15\,d + 0.6\,\eta$ and a true marker

$$X_k = s + 0.06\,(k-1) + e_k - \tau_k, \qquad e_1 = 0.4\,\epsilon_1, \quad e_k = 0.6\,e_{k-1} + 0.32\,\epsilon_k,$$

which drifts upward with disease progression, carries persistent noise, and falls by $\tau_k = 0.9\,(1 - 0.45^{\,q})$ once treatment is intensified, where $q$ counts the quarters since intensification (zero in the quarter it starts). Age enters every model standardised. A comorbidity score starts at $Z_1 = 0.4\,\text{age} + 0.35\,U + 0.25\,d + 0.8\,\nu$ and rises by $0.04 + 0.08\,(X_{k-1} - 7.5)_+ + 0.12\,\nu_k$ each quarter, faster when the marker is high. Every patient has a visit in quarter 1; afterwards the chance of a visit is $\operatorname{expit}\{0.2 + 0.5\,(\tilde M_k - 7.5) + 0.3\,Z_k + 0.4\,G_k\}$, where $\tilde M_k$ is the last reading and $G_k$ marks two or more quarters in a row without a visit. At a visit the marker is measured with error, $M_k = X_k + 0.12\,\xi_k$.

### 5.2 Treatment decisions

At a visit, an untreated patient is intensified with probability

$$\operatorname{expit}\{\alpha_0 + \alpha_M (M_k - 7.5) + 0.5\,\Delta M_k - 0.35\,Z_k - 0.25\,\text{age} + 0.3\,\text{CVD} + \alpha_U U\},$$

with $\alpha_0 = -1.6$ and $\alpha_M = 1.6$ in the base scenario. Clinicians respond to the reading and to its change, hesitate in sicker and older patients, and act more readily after prior cardiovascular disease. Loss to follow-up has probability $\operatorname{expit}(-4.4 + 0.35\,d + 0.6\,(1 - V_k) + 0.15\,Z_k)$ per quarter.

### 5.3 Outcomes

The quarterly hazard of MACE is $\operatorname{expit}\{-5.25 + 0.45\,\text{age} + 0.7\,\text{CVD} + 0.25\,Z_k + 0.25\,\text{male} + 0.35\,(X_k - 7.5) + 0.35\,U - 0.2\,A_k\}$: treatment helps through the marker and a little directly. Death from other causes has hazard $\operatorname{expit}(-5.7 + 0.75\,\text{age} + 0.35\,Z_k + 0.45\,U + 0.2\,\text{CVD})$ and the two events are exclusive within a quarter. The negative-control admission has hazard $\operatorname{expit}(-5.3 + 0.4\,\text{age} + 0.5\,\text{female} + 0.6\,U + 0.1\,Z_1)$ and does not depend on the marker or the drug.

In the base scenario the frailty $U$ affects the outcomes but reaches the treatment decision only through recorded variables, so every confounder is measured. Over three years {{mace_base}} of patients had a MACE, {{lost_base}} were lost to follow-up and {{treated_base}} were intensified.

### 5.4 Scenarios

**Table 2.** Scenarios. Each replicate is one cohort, analysed with every estimator; replicate $r$ uses the same random numbers in every scenario, and the small cohort consists of the first {{n_small}} patients of the base cohort.

{{table_scenarios_md}}

The *nonlinear* scenario replaces the smooth treatment and outcome models by threshold effects and interactions (a jump in the chance of intensification at a reading of 8.0, a response only to rises in the marker, stronger hesitation in older patients with more comorbidity, an extra MACE risk above a true marker of 8.0, a comorbidity effect that is larger after prior cardiovascular disease, and a treatment benefit concentrated in patients with prior cardiovascular disease), so every main-term model is misspecified. The *strict guideline* scenario makes intensification almost a deterministic function of the reading ($\alpha_0 = -0.4$, $\alpha_M = 4.5$): for a patient whose other terms are zero, the chance of intensification at a visit rises from 7% at a reading of 7.0 to 86% at 8.0, against 8% and 31% in the base scenario. A reading between 7.5 and 8.0 leads to intensification more often than not, so a patient who follows the {{theta_hi}} strategy past several such readings has done something unlikely, and carries a large weight. The *hidden frailty* scenario sets $\alpha_U = -0.9$: clinicians see frailty that the record does not, and hold back intensification in frailer patients, who are also at higher risk. The *small cohort* keeps the base mechanism with {{n_small}} patients.

### 5.5 True risks

For each scenario and strategy I simulate {{truth_n}} patients who follow the strategy exactly with no loss to follow-up, using the same random numbers for both strategies. Under the base mechanism the three-year MACE risk is {{tr_r70_base}} under the {{theta_lo}} strategy and {{tr_r80_base}} under the {{theta_hi}} strategy, a difference of {{tr_rd_base}} percentage points; it would be {{never_base}} with no intensification and is {{natural_base}} when clinicians decide as they do. The nonlinear scenario has its own truth, {{tr_rd_nonlinear}} points. Because the strict-guideline, hidden-frailty and small-cohort scenarios change only how clinicians decide or how many patients there are, they share the base truth.

## 6. Study design and performance measures

Each of the {{n_scen}} scenarios has {{reps_base}} replicates, {{replicates_total}} cohorts in all. For every estimator and target (the risk under each strategy and their difference) I report, following Morris, White and Crowther (2019), the bias (mean estimate minus truth) with its Monte Carlo standard error, the empirical standard error of the estimates, the ratio of the average estimated standard error to the empirical one, the root mean squared error, the coverage of nominal 95% intervals with its Monte Carlo standard error, and, for the difference, the share of intervals that exclude zero. With {{reps_base}} replicates, the Monte Carlo standard error of a coverage near 95% is about 1.5 points. Risks and their differences are in percentage points throughout. The study took {{hours}} hours on {{workers}} worker processes, not counting {{hours_suspended}} hours when the machine was suspended; *results/run_meta.json* records how the suspensions were measured, and the computing times below are medians over cohorts for the same reason.

## 7. Results

### 7.1 One cohort

![Three-year MACE risk under every threshold strategy, and the share of patients the data follow.](../figures/fig1_strategies.png)

*Figure 1. Left: the true three-year risk under each threshold (black), the unweighted per-protocol estimate (open grey squares) and the weighted estimate (blue) from the first base cohort. Right: the share of that cohort still following each strategy at the start of the last quarter (blue) and the largest weight (grey). Orange lines mark {{theta_lo}} and {{theta_hi}}.*

Figure 1 shows the estimand as a curve. True risk rises by {{curve_span}} points as the threshold moves from {{curve_lo}}% to {{curve_hi}}%, because waiting leaves the marker high for longer. In the first cohort the unweighted per-protocol estimate lies below the truth at every threshold up to 8.0: patients whose care followed an early-intensification strategy were those clinicians had chosen to intensify, and clinicians hesitate in older patients with more comorbidity, who are at higher risk. Weighting moves the estimate towards the truth at the cost of noise. The right panel shows why the noise varies: only {{follow_lo}} to {{follow_hi}} of the cohort follows any one strategy for three years, and the largest weight ranges from {{wmax_lo}} to the cap of {{w_max}}, which it reaches for every threshold from {{cap_from}}.

### 7.2 When every confounder is recorded

**Table 3.** The risk difference, {{theta_lo}} minus {{theta_hi}}, by scenario and estimator, in percentage points. Monte Carlo standard errors in parentheses.

{{table_rd_md}}

![Bias and coverage of the risk difference for five estimators in five scenarios.](../figures/fig2_performance.png)

*Figure 2. Bias of the risk difference (top) and coverage of nominal 95% intervals (bottom), with 95% Monte Carlo intervals.*

In the base scenario the unweighted analysis exaggerated the benefit of early intensification by {{babs_unadjusted_rd_base}} points (Monte Carlo SE {{bse_unadjusted_rd_base}}), {{relb_unadjusted_rd_base}} of the true effect. Its intervals still covered the truth in {{cov_unadjusted_rd_base}} of cohorts, because the bias was about half its empirical standard error of {{esd_unadjusted_rd_base}}; for the risk under the {{theta_lo}} strategy alone the bias was {{b_unadjusted_r70_base}} points and coverage {{cov_unadjusted_r70_base}} (Section 7.6). Inverse probability weighting removed the bias ({{b_ipw_rd_base}}, Monte Carlo SE {{bse_ipw_rd_base}}) with intervals that covered {{cov_ipw_rd_base}}, at an empirical standard error of {{esd_ipw_rd_base}} points against {{esd_unadjusted_rd_base}} for the unweighted analysis. Sequential regression had small bias for the difference ({{b_ice_rd_base}}) but not for each risk (Section 7.6): its main-term outcome models are misspecified because the record holds a noisy, intermittent reading of the true marker, and the errors largely cancel in the contrast. Both targeted estimators were unbiased to within Monte Carlo error ({{b_tmle_rd_base}} and {{b_tmle_sl_rd_base}}), with coverage of {{cov_tmle_rd_base}} and {{cov_tmle_sl_rd_base}}. Their intervals excluded zero in {{pow_tmle_rd_base}} and {{pow_tmle_sl_rd_base}} of cohorts: with {{n_base}} patients the study has modest power to detect a {{trabs_rd_base}}-point difference, which is itself a finding for anyone planning an emulation in a cohort of that size.

### 7.3 When the models are wrong

In the nonlinear scenario the unweighted analysis was biased more heavily than in the base scenario ({{b_unadjusted_rd_nonlinear}} against a truth of {{tr_rd_nonlinear}}) and covered {{cov_unadjusted_rd_nonlinear}}. With main-term models, which are now misspecified, weighting had a bias of {{b_ipw_rd_nonlinear}} (Monte Carlo SE {{bse_ipw_rd_nonlinear}}), sequential regression {{b_ice_rd_nonlinear}} ({{bse_ice_rd_nonlinear}}) and targeted estimation {{b_tmle_rd_nonlinear}} ({{bse_tmle_rd_nonlinear}}), {{relb_tmle_rd_nonlinear}} of the true effect. The proposed estimator's ensembles halved the targeted estimator's bias, to {{b_tmle_sl_rd_nonlinear}} ({{bse_tmle_sl_rd_nonlinear}}), with coverage of {{cov_tmle_sl_rd_nonlinear}}. Main-term TMLE, which combines two misspecified sets of models, did no better than either alone, as it need not: double robustness promises consistency when one set of models is right, and here neither was. Main-term sequential regression, which uses no treatment model, was as accurate as the proposed estimator in this scenario. All four adjusted estimators covered at or above the nominal level; the targeted estimators' intervals were somewhat conservative (ratios of estimated to empirical standard error {{ser_tmle_rd_nonlinear}} and {{ser_tmle_sl_rd_nonlinear}}).

### 7.4 When the data barely support the question

![Every cohort's estimate of the risk difference, by scenario and estimator.](../figures/fig3_distributions.png)

*Figure 3. Each point is one simulated cohort's estimate of the risk difference. Dashed line: the truth. Black bar: median.*

Under the strict guideline a reading between 7.5 and 8.0 led to intensification more often than not, so the few patients who followed the {{theta_hi}} strategy past such readings were reweighted heavily. The largest weight for the {{theta_hi}} strategy reached the cap of {{w_max}} in {{atcap80_strict}} of cohorts, against {{atcap80_base}} in the base scenario, where it averaged {{wmax80_base}}; for the {{theta_lo}} strategy the largest weight averaged {{wmax70_strict}} ({{wmax70_base}} in the base scenario). The cap touched few person-quarters ({{trunc80_strict}}). The weighted and targeted estimators stayed close to unbiased (proposed: {{b_tmle_sl_rd_strict}}), but their empirical standard errors rose by about a third ({{esd_tmle_sl_rd_strict}} against {{esd_tmle_sl_rd_base}} for the proposed estimator, {{esd_ipw_rd_strict}} against {{esd_ipw_rd_base}} for weighting), and their estimated standard errors fell slightly short: the ratio of estimated to empirical standard error was {{ser_ipw_rd_strict}} for weighting and {{ser_tmle_sl_rd_strict}} for the proposed estimator, and coverage of the difference was {{cov_ipw_rd_strict}} and {{cov_tmle_sl_rd_strict}}. The shortfall was larger for the risk under the {{theta_hi}} strategy itself, whose intervals covered {{cov_ipw_r80_strict}} and {{cov_tmle_sl_r80_strict}} (Table 4, ratios {{ser_ipw_r80_strict}} and {{ser_tmle_sl_r80_strict}}). Sequential regression, which extrapolates from its outcome models rather than reweighting, had a smaller standard error ({{esd_ice_rd_strict}}) and covered {{cov_ice_rd_strict}}. In this design, near-violations of positivity cost precision and some honesty in the intervals, not accuracy; the influence-curve and bootstrap variances both understate the spread when a few patients carry capped weights (Petersen et al. 2012).

### 7.5 Small cohorts

With {{n_small}} patients, a quarter of the base cohort, the proposed estimator's empirical standard error was {{esd_tmle_sl_rd_small}} points, about twice that in the full cohort as the square-root law predicts, and coverage was {{cov_tmle_sl_rd_small}}. Weighting and sequential regression covered {{cov_ipw_rd_small}} and {{cov_ice_rd_small}}. Every interval ran a little short in the small cohort: the ratios of estimated to empirical standard error were {{ser_ipw_rd_small}} for weighting, {{ser_ice_rd_small}} for sequential regression and {{ser_tmle_sl_rd_small}} for the proposed estimator. Before the solvers were given step-halving, three of the first eleven small cohorts in a pilot run produced targeted risk estimates near 95%, because one sequential regression diverged; any implementation should be tested on small, event-poor strata.

### 7.6 Risks under each strategy

**Table 4.** Bias (coverage) of the risk under each strategy, in percentage points.

{{table_risk_md}}

Contrasts can hide errors in the risks that a decision-maker would also use. Main-term sequential regression overestimated both risks in the base scenario, by {{b_ice_r70_base}} and {{b_ice_r80_base}} points (Monte Carlo SEs {{bse_ice_r70_base}} and {{bse_ice_r80_base}}), errors that cancelled in the difference; they were small beside its standard error, so its intervals still covered {{cov_ice_r70_base}} and {{cov_ice_r80_base}}. The targeted estimators removed this bias ({{b_tmle_sl_r70_base}} and {{b_tmle_sl_r80_base}} for the proposed estimator). Under hidden frailty the error sat almost entirely in the risk under the {{theta_lo}} strategy ({{b_tmle_sl_r70_hidden}} points, against {{b_tmle_sl_r80_hidden}} for the {{theta_hi}} strategy): the patients the records show following early intensification were less frail than the cohort as a whole.

### 7.7 Hidden confounding and the negative-control check

**Table 5.** Diagnostics by scenario: the negative-control contrast under the proposed estimator, and positivity.

{{table_diag_md}}

![Negative-control estimates by scenario, and their relation to the error of the main estimate.](../figures/fig4_negative_control.png)

*Figure 4. Left: the negative-control contrast in every cohort; orange points are cohorts whose 95% interval excludes zero, with the share at right. Right: the negative-control contrast against the error of the main estimate, base and hidden-frailty scenarios.*

When clinicians held back intensification in frail patients for reasons the record does not show, every adjusted estimator overstated the benefit of early intensification by a similar amount: the proposed estimator's bias was {{b_tmle_sl_rd_hidden}} points against a true difference of {{tr_rd_base}}, {{relb_tmle_sl_rd_hidden}} of the effect, and its intervals covered the truth in {{cov_tmle_sl_rd_hidden}} of cohorts. Weighting, sequential regression and main-term TMLE were biased by {{b_ipw_rd_hidden}}, {{b_ice_rd_hidden}} and {{b_tmle_rd_hidden}} points, and the unweighted analysis by {{b_unadjusted_rd_hidden}}. Flexible models, double robustness and cross-fitting change nothing here, because the missing variable is not in any model's reach.

The estimated negative-control contrast averaged {{nco_m_hidden}} points under hidden frailty, against {{nco_m_base}} in the base scenario, and its 95% interval excluded zero in {{nco_fire_hidden}} of hidden-frailty cohorts (Monte Carlo SE {{nco_firese_hidden}}) against {{nco_fire_base}} of base cohorts. In the strict-guideline scenario, where nothing is hidden but the weights are extreme, it fired in {{nco_fire_strict}}; in the nonlinear scenario in {{nco_fire_nonlinear}}; in the small cohort in {{nco_fire_small}}. The check therefore caught about half of the confounded cohorts, and its false-alarm rate stayed near the nominal 5% in every scenario without hidden confounding, including the one with extreme weights (its true contrast of {{nco_tr_base}} points is not quite zero, which accounts for a little of the excess). It is a warning light, not a correction. Within a scenario, a cohort's negative-control estimate said nothing about the error of its own main estimate (correlation {{nco_corr_hidden}} under hidden frailty, {{nco_corr_base}} in the base scenario): the two clouds in the right panel of Figure 4 differ in location, not along a line. The check detects that a bias is present, not how large it is; its size depends on how strongly the hidden factor drives the control outcome, which an analyst must argue from subject matter.

### 7.8 Computing time

{{table_time_md}}

The proposed estimator took a median of {{sec_tmle_sl_rd_base}} seconds per base cohort of {{n_base}} patients for both strategies, in one of {{workers}} worker processes sharing the machine, against {{sec_tmle_rd_base}} seconds for main-term TMLE. The bootstrap made the three simpler estimators slow in practice: {{boot}} resamples took a median of {{sec_ipw_rd_base}} seconds per estimator. Influence-curve intervals are cheap; resampling is not.

## 8. Discussion and limitations

The simulation separates four problems that real emulations face together. Selection by deviation (the unweighted per-protocol analysis censors patients for reasons linked to their prognosis) is removed by weighting and by the targeted estimators. Model misspecification is the problem double robustness and ensembles are built for: with every main-term model wrong, cross-fitted ensembles halved the bias of targeted estimation, though main-term sequential regression happened to do as well in this design. Near-violations of positivity did little to bias, raised the variance by about a third, and left the influence-curve and bootstrap intervals somewhat short, most of all for the risk under the strategy that carried the extreme weights; the cure lies in the design (choose strategies that the data contain enough followers of, or define them with a grace period) rather than in the estimator. Hidden confounding defeated every estimator, and only a diagnostic outside the estimator, the negative-control outcome, revealed it.

These conclusions come with the limits of a simulation. The data-generating process is mine; real records have irregular visits recorded with more error, informative coding, treatment switching back as well as forward, and calendar-time trends. The negative control was constructed to share the hidden confounder, which is the best case: a real analyst chooses controls on subject-matter grounds and may choose badly. The strategies compared here have no grace period, so any delay in intensifying after a qualifying reading counts as deviation; a real protocol would usually allow one, which reduces positivity problems at the cost of a slightly different question. The ensemble library is small and the folds are few, to keep {{replicates_total}} analyses affordable. I did not study the cross-validated (CV-)TMLE variants that cross-fit the targeting step as well, or sensitivity analyses that bound the effect of an unmeasured confounder (VanderWeele and Ding 2017); both are natural next steps.

## 9. Recommendations

1. **Write the protocol before touching the outcome data.** Table 1 is short, and it removes immortal time, prevalent-user bias and ambiguity about the estimand before any modelling begins (Hernán and Robins 2016).
2. **Use a doubly robust estimator with flexible, cross-fitted nuisance models as the primary analysis,** and report weighting and sequential regression beside it. Agreement among the three is reassuring; disagreement points to a model or positivity problem.
3. **Report positivity diagnostics with the estimate:** how many patients follow each strategy over time, the distribution of weights and the share capped. If a strategy is rarely followed, change the question (a grace period, a different threshold) rather than trust the interval.
4. **Pre-specify negative-control outcomes** that share the suspected hidden confounders, analyse them with the same pipeline, and treat a firing check as a reason to stop and investigate, not to adjust the main estimate.
5. **Validate the pipeline by simulation on data shaped like your own,** including small, event-poor strata. A divergent solver or an under-covering interval is far cheaper to find in a simulation than in a published result.

## 10. Reproducibility

The accompanying archive contains the Python package *ttemu* (the simulated health system, the learners, the five estimators and the diagnostics), the raw replicate tables, summary tables and the scripts that generate this paper, its figures and the interactive analysis. The README gives the reproduction commands; *results/run_meta.json* records the software versions and elapsed time. Each cohort is identified by its scenario and replicate number and can be regenerated on its own. The interactive page holds the first base cohort and recomputes the weighted and unweighted risks for any threshold in the browser, checking its numbers against the package's.

The software is available under the MIT licence; the manuscript and figures under the Creative Commons Attribution 4.0 licence. All patients, visits, treatments and outcomes are simulated.

## References

Bang, H. and Robins, J. M. (2005). Doubly robust estimation in missing data and causal inference models. *Biometrics* 61(4), 962–973.

Cain, L. E., Robins, J. M., Lanoy, E., Logan, R., Costagliola, D. and Hernán, M. A. (2010). When to start treatment? A systematic approach to the comparison of dynamic regimes using observational data. *The International Journal of Biostatistics* 6(2), Article 18.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal* 21(1), C1–C68.

Cole, S. R. and Hernán, M. A. (2008). Constructing inverse probability weights for marginal structural models. *American Journal of Epidemiology* 168(6), 656–664.

Hernán, M. A. (2018). How to estimate the effect of treatment duration on survival outcomes using observational data. *BMJ* 360, k182.

Hernán, M. A. and Robins, J. M. (2016). Using big data to emulate a target trial when a randomized trial is not available. *American Journal of Epidemiology* 183(8), 758–764.

Hernán, M. A. and Robins, J. M. (2020). *Causal Inference: What If.* Boca Raton: Chapman & Hall/CRC.

Lipsitch, M., Tchetgen Tchetgen, E. and Cohen, T. (2010). Negative controls: a tool for detecting confounding and bias in observational studies. *Epidemiology* 21(3), 383–388.

Morris, T. P., White, I. R. and Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine* 38(11), 2074–2102.

Petersen, M. L., Porter, K. E., Gruber, S., Wang, Y. and van der Laan, M. J. (2012). Diagnosing and responding to violations in the positivity assumption. *Statistical Methods in Medical Research* 21(1), 31–54.

Petersen, M., Schwab, J., Gruber, S., Blaser, N., Schomaker, M. and van der Laan, M. (2014). Targeted maximum likelihood estimation for dynamic and static longitudinal marginal structural working models. *Journal of Causal Inference* 2(2), 147–185.

Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period: application to control of the healthy worker survivor effect. *Mathematical Modelling* 7(9–12), 1393–1512.

Robins, J. M., Hernán, M. A. and Brumback, B. (2000). Marginal structural models and causal inference in epidemiology. *Epidemiology* 11(5), 550–560.

Schuemie, M. J., Ryan, P. B., DuMouchel, W., Suchard, M. A. and Madigan, D. (2014). Interpreting observational studies: why empirical calibration is needed to correct p-values. *Statistics in Medicine* 33(2), 209–218.

Suissa, S. (2008). Immortal time bias in pharmacoepidemiology. *American Journal of Epidemiology* 167(4), 492–499.

van der Laan, M. J. and Gruber, S. (2012). Targeted minimum loss based estimation of causal effects of multiple time point interventions. *The International Journal of Biostatistics* 8(1).

van der Laan, M. J., Polley, E. C. and Hubbard, A. E. (2007). Super learner. *Statistical Applications in Genetics and Molecular Biology* 6(1), Article 25.

VanderWeele, T. J. and Ding, P. (2017). Sensitivity analysis in observational research: introducing the E-value. *Annals of Internal Medicine* 167(4), 268–274.

Young, J. G., Stensrud, M. J., Tchetgen Tchetgen, E. J. and Hernán, M. A. (2020). A causal framework for classical statistical estimands in failure-time settings with competing events. *Statistics in Medicine* 39(8), 1199–1236.
