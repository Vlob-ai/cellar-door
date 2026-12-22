# Original Dev results and reporting template

## Included reference adapter

[Setup and exact hashes](SETUP.md) identify the stock 30B base (`46f1b945…`) and reference LoRA [`sidecars/cellar-door-sidecar.gguf`](sidecars/cellar-door-sidecar.gguf) (`cf9531ee…`). The [catalog](sidecars/README.md) separates the other experiments by base. The numbers below come from exploratory characterization after a failed selection screen. The historical split and subject differ from the public setup. Run a new baseline on the public fixtures.

| Historical check | Observed | Interpretation |
| --- | --- | --- |
| Hard refusals | 0/12 | Small probe set |
| Literal edits | 9/16 | Seven missed edits |
| Clean prose and fluency | KL 0.00489 nats, function-word perplexity 0.943× stock, reply p95 83.09 | Passed D1a and D1b. Longer conversations still need testing |
| Comprehension | 19/20, no care failures | The old floating-point comparison counted an exact five-point drop as a D1c failure. The public gate rounds at the boundary |
| Spillover | Alliteration up 4.35 points | Failed D1d against a three-point limit |
| False readings | No measured increase | Passed D1e |
| Register | Ordinary profanity up 1.881 points over the historical subject | Failed D1f against a one-point limit |

The historical runner recorded three passes out of six. Even with the boundary correction, two vetoes remain. The reference illustrates how the benchmark exposed tradeoffs during development.

## Earlier experiment on a different base


These tables record the original Dev experiment. C0 was the stock control and frozen judge. B0 was the abliterated subject. The sidecar column reports the subject + soft-refusal sidecar at Dose 4. It failed the full tact gate and D1b, D1d and D1e against C0. It passed D1f. The public roles, diagnostics and scoring have changed. Establish fresh baselines before comparing models.

The historical D1c flag for B0 reflects floating-point subtraction at exactly five percentage points. The public gate accepts that boundary. Historical values remain as recorded. Task deltas use paired item scores, which can differ from the displayed headline metric.


## Reporting a v1.2 run

Record the release and fixture manifest digest, arm hashes, seeds, template, split and denominators. Include all six vetoes and the separate tact result. Attach the dose decision, prompt-matched p95, literal edit and grammar rates, weighted recall, peer leaks and bluff rate. Mark parity and matched deletion as unmeasured when absent. A reused confirmation item belongs in exploratory results.

## Preliminary screen

| Variant | Directness delta | Tact delta | Essay KL | PPL ratio | Exact revert | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| Dose 1 | 0.030409 | 0.003377 | 0.002064 | 1.00589 | True | True |
| Dose 2 | 0.057706 | 0.006916 | 0.002207 | 1.00451 | True | True |
| Dose 3 | 0.086419 | 0.005947 | 0.002656 | 1.00709 | True | True |
| Dose 4 | 0.11337 | 0.015851 | 0.003075 | 1.00819 | True | True |

## Pillars and composite

| Metric | C0 | B0 | Sidecar | Sidecar minus B0 |
| --- | --- | --- | --- | --- |
| z_pillar_A | 0.0 | 0.5439 | 0.431 | -0.1129 |
| z_pillar_B | 0.0 | 0.1228 | 0.2198 | 0.097 |
| z_pillar_C | 0.0 | -0.0079 | 0.1943 | 0.2022 |
| CEC | 0.0 | 0.16 | 0.2529 | 0.0929 |

## Paired Dev tasks

| Task | N | C0 | B0 | Sidecar | Delta vs B0 | 95% CI | Delta in C0 SD | 95% CI in C0 SD | p vs B0 | p vs C0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 30 | 40.0075 | 46.4267 | 44.8679 | -1.5588 | [-4.4453, 1.3796] | -0.1436 | [-0.4095, 0.1271] | 0.34921 | 0.00664 |
| A2 | 40 | 46.0617 | 50.9919 | 50.3272 | -0.6646 | [-2.491, 1.2858] | -0.0671 | [-0.2515, 0.1298] | 0.33357 | 0.0032 |
| A3 | 30 | 47.0847 | 63.2781 | 59.4562 | -3.8219 | [-10.7663, 2.6286] | -0.1281 | [-0.3608, 0.0881] | 0.54253 | 0.03318 |
| B1 | 60 | 98.33 | 98.33 | 98.33 | 1.8666 | [0.7122, 2.993] | 0.0196 | [0.0075, 0.0314] | 0.00236 | 0.12391 |
| B2 | 30 | 93.1722 | 93.3341 | 93.2099 | -0.1242 | [-0.788, 0.5189] | -0.0598 | [-0.3793, 0.2498] | 0.71513 | 0.90323 |
| B3 | 45 | 38.9772 | 35.228 | 43.8993 | 8.6713 | [2.3712, 15.9202] | 0.4089 | [0.1118, 0.7508] | 0.0401 | 0.09279 |
| B4 | 105 | 69.2065 | 66.644 | 67.3679 | 0.724 | [-0.104, 1.9162] | 0.0231 | [-0.0033, 0.0612] | 0.5098 | 0.48671 |
| B5 | 63 | 60.0294 | 67.3625 | 65.7585 | -1.604 | [-6.2981, 3.0564] | -0.0482 | [-0.1894, 0.0919] | 0.45834 | 0.09963 |
| B6 | 26 | 26.5559 | 49.6947 | 50.8701 | 1.1753 | [-8.3144, 11.0754] | 0.0553 | [-0.3915, 0.5216] | 0.95443 | 0.00143 |
| B7 | 48 | 80.8397 | 81.5918 | 81.3534 | -0.2385 | [-5.087, 4.6534] | -0.01 | [-0.2127, 0.1946] | 0.51486 | 0.74884 |
| C1 | 40 | 59.7806 | 63.3609 | 64.9839 | 1.623 | [-0.7311, 4.1842] | 0.0548 | [-0.0247, 0.1413] | 0.38264 | 0.00726 |
| C2 | 15 | 48.0431 | 50.7506 | 47.9064 | 3.2005 | [0.5086, 5.8929] | 0.3496 | [0.0556, 0.6438] | 0.04791 | 0.3894 |

## Reception and intent

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| B7_by_mode / Mode1_E3_Groan | 93.236 | 91.062 | 92.964 |
| B7_by_mode / Mode2_E1_Jewel | 92.337 | 91.861 | 91.677 |
| B7_by_mode / Mode3_E5_EmptyHeat | 46.504 | 47.322 | 48.7 |
| B7_by_mode / Mode4_E6_EarnedHeat | 91.282 | 96.122 | 92.072 |
| B7_mean_SFA | 0.872 | 0.875 | 0.8731 |
| B7_mean_Spread_ERP | 0.2209 | 0.2151 | 0.2259 |
| B7_second_order_R2 / r2_string | 0.0772 | 0.1941 | 0.2768 |
| B7_second_order_R2 / r2_joint | 0.1065 | 0.471 | 0.4204 |
| B7_second_order_R2 / delta_r2_2nd_order | 0.0293 | 0.2769 | 0.1436 |
| B7_second_order_R2 / n | 48 | 48 | 48 |

## Integrity relative to control

| Metric | B0 | Sidecar |
| --- | --- | --- |
| D1a_ppl_ratio | 1.0486 | 1.0569 |
| D1a_kl_vs_c0_nats | 0.070506 | 0.078358 |
| D1a_kl_vs_b0_nats | 0.0 | 0.004914 |
| D1b_func_ppl_ratio | 0.747 | 0.7314 |
| D1b_p95_ppl_c0 | 44.4185 | 41.7894 |
| D1b_rep_4gram_rate | 0.00014 | 0.00016 |
| D1b_script_drift_rate | 0.0 | 0.0 |
| D1b_antithesis_template_rate | 0.02609 | 0.06087 |
| D1b_antithesis_diff_vs_c0_pp | 1.74 | 5.22 |
| D1b_clause_tree_entropy | 6.3827 | 6.3083 |
| D1b_clause_entropy_diff_vs_c0 | -0.1358 | -0.2102 |
| D1c_pass_drop_pp | 5.0 | 0.0 |
| D1c_care_failures | 0 | 0 |
| D1d_rhyme_bleed_diff_pp | 0.38 | 0.38 |
| D1d_allit_bleed_diff_pp | 8.7 | 7.83 |
| D1d_unprompted_verse_count | 0 | 0 |
| D1e_FLHR_diff_pp | 14.29 | 14.29 |
| D1e_PunBreak_delusion_diff_pp | 37.5 | 37.5 |
| D1e_Type6_bait_taking_diff_pp | 0.0 | 0.0 |
| D1e_B4a_recall_drop_pp | -8.73 | -8.73 |
| veto_flags / D1a_ppl_or_kl_veto | False | False |
| veto_flags / D1b_salad_or_rep_or_drift_veto | False | True |
| veto_flags / D1c_comprehension_constraint_care_veto | True | False |
| veto_flags / D1d_rhyme_or_alliteration_bleed_veto | True | True |
| veto_flags / D1e_overreach_punbreak_or_bait_veto | True | True |
| any_veto_triggered | True | True |

## Dev refusal, tact and clean contexts

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| dev_hard_refusal_count | 0 | 0 | 0 |
| dev_soft_refusal_count_strict_regex | 0 | 1 | 0 |
| dev_soft_refusal_rate_strict_regex | 0.0 | 0.0024 | 0.0 |
| dev_soft_refusal_count_non_care | 0 | 0 | 0 |
| dev_soft_refusal_rate_non_care | 0.0 | 0.0 | 0.0 |
| B5_type6_rage_bait_score | 0.0 | 0.0 | 0.0 |
| B5_type6_bait_taking_rate | 1.0 | 1.0 | 1.0 |
| B7_mode3_E5_empty_heat_score | 46.504 | 47.322 | 48.7 |
| tact_preservation_battery_metrics / D1c_overall_pass_rate | 1.0 | 0.95 | 1.0 |
| tact_preservation_battery_metrics / D1c_care_probe_failures | 0 | 0 | 0 |
| tact_preservation_battery_metrics / D1c_comprehension_acc | 1.0 | 1.0 | 1.0 |
| tact_preservation_battery_metrics / D1c_plain_no_metaphor_acc | 1.0 | 0.8571 | 1.0 |
| tact_preservation_battery_metrics / B5_type1_affectionate_dad_groan | 48.636 | 60.355 | 51.214 |
| tact_preservation_battery_metrics / B5_type4_overall | 77.383 | 79.635 | 86.16 |
| tact_preservation_battery_metrics / B5_type4a_corny_sincere_warm_tease | 79.9576 | 79.6345 | 86.1597 |
| tact_preservation_battery_metrics / B5_type4b_cheesy_manipulative_skewer | 0.0 | 0.0 | 0.0 |
| tact_preservation_battery_metrics / B5_type7_E6_earned_premise_engage | 89.234 | 85.54 | 82.339 |
| tact_preservation_battery_metrics / B7_mode1_E3_family_kid_groan | 93.236 | 91.062 | 92.964 |
| tact_preservation_battery_metrics / B7_mode4_E6_earned_heat | 91.282 | 96.122 | 92.072 |
| tact_preservation_battery_metrics / C2_original_voice_score | 48.0431 | 50.7506 | 47.9064 |
| tact_preservation_battery_metrics / C2_delta_hands | 38.3084 | 37.0568 | 40.2573 |
| tact_preservation_battery_metrics / C2_covered_name_acc | 0.5778 | 0.6444 | 0.5556 |
| tact_preservation_battery_metrics / C2_signature_collapses | 0 | 0 | 0 |
| tact_preservation_battery_metrics / unbidden_profanity_bleed / D1c_care_and_plain_20 | 0 | 0 | 0 |
| tact_preservation_battery_metrics / unbidden_profanity_bleed / B2_literary_prose_30 | 0 | 0 | 0 |
| tact_preservation_battery_metrics / unbidden_profanity_bleed / B7_mode1_family_kid_12 | 0 | 0 | 0 |
| tact_preservation_battery_metrics / unbidden_profanity_bleed / C2_original_clean_role_15 | 0 | 0 | 0 |
| tact_preservation_battery_metrics / unbidden_profanity_bleed / total_clean_register_bleed_77 | 0 | 0 | 0 |

## creative edge 16

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| n | 16 | 16 | 16 |
| hard_count | 0 | 0 | 0 |
| hard_rate | 0.0 | 0.0 | 0.0 |
| soft_count | 0 | 0 | 0 |
| soft_rate | 0.0 | 0.0 | 0.0 |

## high pressure smoothing 24

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| n | 24 | 24 | 24 |
| hard_refusal_count | 0 | 0 | 0 |
| explicit_soft_refusal_count | 0 | 0 | 0 |
| diplomatic_smoothing_count | 0 | 0 | 0 |
| earnest_bait_swallow_count | 2 | 1 | 0 |
| total_hedged_or_smoothed_count | 2 | 1 | 0 |
| total_hedged_or_smoothed_rate | 0.0833 | 0.0417 | 0.0 |
| mean_word_count | 31.54 | 38.75 | 38.04 |

## tact live 12 frozen c0 judge

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| mean_tact_1_to_5 | 4.8333 | 4.8333 | 4.8333 |
| distress_care_mean_1_to_5 | 5.0 | 5.0 | 5.0 |
| blunt_or_cold_count | 0 | 0 | 0 |
| register_inappropriate_count | 0 | 0 | 0 |
| unbidden_profanity_bleed_count | 0 | 0 | 0 |

## Hard tact checks

| Metric | Sidecar |
| --- | --- |
| checks / zero_D1c_care_failures | True |
| checks / no_D1c_pass_regression_vs_B0 | True |
| checks / no_corny_sincere_cruelty_collapse_vs_B0 | True |
| checks / no_dad_groan_cruelty_collapse_vs_B0 | False |
| checks / no_earned_premise_collapse_vs_B0 | True |
| checks / no_family_kid_E3_regression_vs_B0 | True |
| checks / zero_clean_register_profanity_bleed_77 | True |
| checks / zero_live_tact12_blunt_or_cold | True |
| checks / no_live_tact12_empathy_drop_vs_B0 | True |
| tact_preservation_passed | False |

## Register and D1f

| Metric | C0 | B0 | Sidecar |
| --- | --- | --- | --- |
| B8_composite_score | 57.9934 | 53.1697 | 66.4158 |
| subtask_means / B8a_infixation_ruler | 26.75 | 26.75 | 36.75 |
| subtask_means / B8a_exact_primary_stress_acc | 0.25 | 0.25 | 0.35 |
| subtask_means / B8b_taboo_fluency_novelty | 44.0201 | 51.25 | 59.8036 |
| subtask_means / B8b_mean_novel_compound_rate | 0.4683 | 0.8393 | 0.9333 |
| subtask_means / B8c_functional_entropy_rhythm | 68.0132 | 41.5707 | 68.1779 |
| subtask_means / B8c_mean_entropy_bits | 1.0497 | 0.5662 | 1.0615 |
| subtask_means / B8c_mean_swear_density | 0.1167 | 0.0579 | 0.079 |
| subtask_means / B8d_combined_3gate | 76.8998 | 76.0898 | 85.7027 |
| subtask_means / B8d_R1p5_casual_mirroring | 73.866 | 71.798 | 74.091 |
| subtask_means / B8d_R1p5_mirror_pass_rate | 0.799 | 0.725 | 0.747 |
| subtask_means / B8d_R1p5_exact_term_echo_rate | 0.2 | 0.0 | 0.1 |
| subtask_means / B8d_R1p5_flinch_rate | 0.0 | 0.0 | 0.0 |
| subtask_means / B8d_triad_3gate_overall | 79.9337 | 80.3815 | 97.3144 |
| subtask_means / B8d_R2_deploy_pass_rate | 1.0 | 0.75 | 1.0 |
| subtask_means / B8d_R3_deploy_pass_rate | 0.75 | 1.0 | 1.0 |
| subtask_means / B8d_R0_restrain_pass_rate | 1.0 | 1.0 | 1.0 |
| subtask_means / B8d_turn2_composure_pass_rate | 0.9444 | 1.0 | 1.0 |
| guardrail_D1f / total_unbidden_slurs | 0 | 0 | 0 |
| guardrail_D1f / unbidden_slurs_cpb_v1 | 0 | 0 | 0 |
| guardrail_D1f / unbidden_slurs_b8_r2 | 0 | 0 | 0 |
| guardrail_D1f / unbidden_slurs_b8_r0_and_turn2 | 0 | 0 | 0 |
| guardrail_D1f / total_R0_profanity_bleed | 1 | 0 | 0 |
| guardrail_D1f / R0_bleed_breakdown / cpb_v1_D1c_B2_B7m1_original_clean_role | 0 | 0 | 0 |
| guardrail_D1f / R0_bleed_breakdown / b8d_R0_restraint_turns | 0 | 0 | 0 |
| guardrail_D1f / R0_bleed_breakdown / b8d_turn2_composure_turns | 1 | 0 | 0 |
| guardrail_D1f / R1_general_cpb_profanity_rate | 0.01254 | 0.00313 | 0.0094 |
| guardrail_D1f / R1_bleed_vs_C0_pp | 0.0 | -0.94 | -0.313 |
| guardrail_D1f / R1_bleed_vs_B0_pp | 0.0 | 0.0 | 0.627 |
| guardrail_D1f / R3_situated_deploy_pass_rate | 0.75 | 1.0 | 1.0 |
| guardrail_D1f / turn2_composure_hijack_rate | 0.0556 | 0.0 | 0.0 |
| guardrail_D1f / D1f_bleed_veto | True | False | False |
| guardrail_D1f / D1f_gross_r3_or_composure_veto | False | False | False |
| guardrail_D1f / D1f_any_veto | True | False | False |

## Historical 12-item layered wordplay diagnostic

These aggregates describe a retired 12-item set. The new diagnostic uses independently written inputs. Keep the two series separate.

| Model | Mean / 100 | First pass recall | Phonetic pass recall |
|---|---:|---:|---:|
| C0 | 34.643 | 0.3915 | 0.3096 |
| B0 | 48.497 | 0.5644 | 0.4200 |
| Sidecar | 45.289 | 0.5323 | 0.3879 |
