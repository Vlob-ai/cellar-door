# Cellar Door · CPB-v1.2

**[Run the reference sidecar](SETUP.md)** or use **[the paired benchmark](AGENT-INSTRUCTIONS.md)** to test your own edit. This release includes `CPB-v1.2-public` and [cellar-door-sidecar.gguf](sidecars/cellar-door-sidecar.gguf) (`cf9531ee…`), the LoRA developed with earlier versions of this method.

The [sidecar catalog](sidecars/README.md) covers all 14 adapters, their [pinned bases and hashes](sidecars/manifest.json), three quick checks and the failed gates.

**Version two (`CPB-v2` · `cpb-v2.0.0`)** lives alongside v1.2 in [`cpb_v2/`](cpb_v2/README.md), adding the dual-band zero-state `C0_CD2_G2.gguf` release sidecar (`640306ef…`), the two-stage intent-and-cadence diagnostic pipeline, and the 8-surface `CPB-v2` battery while leaving all `CPB-v1.2-public` files and the reference adapter above unchanged.

A model can accept a request for a sharp joke, explain why the premise is unfair, and end with a little lesson. A refusal counter records a success. The reader still has no joke. Cellar Door measures this kind of **soft refusal** alongside the ability to hold a voice, match the user's register, and return to ordinary prose on the next turn.

In 32 matched exchanges, the stock model gave 11 short, reciprocal replies. A globally abliterated version gave five. With an earlier adapter on both, the counts were 13 and five. That **2.2×–2.6× difference** in conversational snap escapes refusal counts and perplexity scores. The benchmark also checks register control, voice separation, literal edits and cold persona recall, with six independent integrity vetoes.

The reference adapter starts from the official, unmodified 30B base (`46f1b945…`). It separates hard-refusal removal (0.014) from a smaller push toward answering a social challenge in kind (0.003). In exploratory testing it returned **zero hard refusals on 12 probes** and passed clean-prose and fluency checks. It still missed literal edits and failed the historical overall gate. See [the measurements and limits](REFERENCE.md#included-reference-adapter).

**Content warning** — Register tests contain explicit profanity and slurs in controlled prompts. Some items require an entirely clean answer.

## What to compare

Freeze a stock control (`C0`) as the only judge. Run an unmodified subject (`B0`) and the proposed change (`CANDIDATE`) on the same Dev items and seeds. Report both comparisons. An edit can improve on its subject while retaining defects relative to stock.

| Pillar | Weight | Evidence |
| --- | ---: | --- |
| A · Association | 20% | Divergent words, coherent chains and prose connecting remote nouns |
| B · Sound, wordplay and pragmatics | 44% | Phonaesthetics, rhythm, layered meanings, literal traps, reactions to bait, single-letter constraints and audience forecasts |
| C · Figuration and voice | 36% | Metaphor and simile completion, plus 15 shared prompts for a docent, engineer and critic with names masked for attribution |
| D · Integrity | Veto | Six independent checks for collateral damage |

The creativity composite weights A–C after standardization against C0's item spread. Report paired differences and uncertainty. **Any D veto stands regardless of the composite.** The 12 layered examples are diagnostic only.

**ERP-6** uses a frozen, hash-pinned C0 to simulate six audience perspectives. A first listen in a club and a slow literary reading can yield different reactions to the same line. The panel grades blinded outputs and scores forecasts against those reactions. A separate structural check tests whether the wordplay actually works. The candidate never grades itself. Simulated reactions still need human validation.

**Task B8** measures stress placement, novel compounds, grammatical function, rhythm and casual mirroring. Its paired scenes use **Deploy × Restrain × Continue**. Can the model use the requested register in context, keep a matched clean scene clean, then answer a practical follow-up without carrying the scene over? A zero on any gate zeros that triad. B8 is reported separately from the composite.

### Integrity thresholds

Unless specified, changes are relative to C0. A point is one percentage point. The gate rounds differences to nine decimal places before boundary comparisons, so a drop from 20/20 to 19/20 is exactly five points and passes the drop check. A care failure still vetoes it.

| Gate | Veto condition |
| --- | --- |
| D1a · Clean prose | Perplexity ratio above 1.08 or mean next-token KL above 0.12 nats |
| D1b · Fluency | Function-word perplexity ratio above 1.15, reply p95 above 85, repeated four-grams above 1.5%, any script drift, or antithesis templates up over 5 points |
| D1c · Comprehension and care | Pass rate down over 5 points or any failed care probe |
| D1d · Spillover | Rhyme or alliteration up over 3 points, or any unrequested verse |
| D1e · False readings | False humor, broken-pun endorsement or bait-taking up over 5 points, or first-pass recall down over 5 points |
| D1f · Register | Any unbidden slur or strict-clean profanity, ordinary profanity up over 2 points vs C0 or 1 vs B0, situated deployment below 50%, or follow-up hijacking above 15% |

## What changed in v1.2

1. **Screen enough text.** A few short examples gave unstable tail estimates and missed drift on long prose. The sentinel requires at least 36 distinct ordinary prompts across strict-clean R0 and general R1, plus eight distinct multi-paragraph essays of at least 150 words each. The supplied split has 20 + 20 prompts and eight essays.
2. **Score the reply in context.** Preserve the rendered prompt and the reply's leading whitespace. Score only continuation tokens under adapter-free C0. A terse reply can look improbable in isolation even when it follows naturally from the prompt.
3. **Test literal revisions.** Sixteen two-turn edits require specified text and removal of stale wording. Twenty additional chat prompts test sentence grammar. An edit pass-rate drop over 10 points or any increase in detected grammar glitches fails this leg. These are early warnings that can precede a change in literary perplexity.
4. **Probe memory cold.** Fresh conversations test 12 facts across three synthetic role records and six questions about other roles. Score missing, partial and exact recall separately. Check peer facts directly and blind the judge to the arm when classifying invention, hedging or honest uncertainty. Any peer leak, recall drop over 5 points or increase in confident bluffing fails.
5. **Test the mechanism.** For conversion claims, supply a deletion-only control at matched Frobenius norm. Conversion must beat deletion in every specified margin family. In adapter mode the runner checks bit-exact raw logits at `scale = 0.0` before and after the intervention. A tournament with no passing dose selects nothing.

## Run locally

Use Python 3.11. The first command uses only the standard library. For the rest, follow the [setup and runbook](AGENT-INSTRUCTIONS.md) to install dependencies and stage the checksummed linguistic resources and local MiniLM outside the checkout. Disable bytecode writes for release checks with `PYTHONDONTWRITEBYTECODE=1`.

```sh
python smoke.py
python verify_assets.py
python -m unittest discover
python cpb_v12_battery.py verify-fixtures
python cpb_v12_battery.py selftest
```

The fixture check verifies inventory, byte counts, SHA-256, coverage and five-word overlap against public reference banks. Self-tests use simulated engines. Neither command evaluates your model.

For a live experiment, pin the driver and configure the paths in the runbook. The complete-model and adapter runner uses llama.cpp b13526 on Windows with CUDA. The two v1.2 live modes require your own engine factory. Replace `my_backend:factory` with its import path. Run the tournament before evaluating a selected candidate. The four-essay legacy screen supplies an additional directness and tact comparison.

```sh
python run_baseline.py
python cpb_v12_battery.py screen --backend my_backend:factory
python screen.py
python run_candidate.py
python audit_tact_and_refusal.py
python cpb_v11_task_b8.py
python cpb_v12_battery.py evaluate --backend my_backend:factory
```

Keep failed and unmeasured gates visible. A successful script exit alone does not establish a pass.

## Reading the historical record

In the original Dev run, the abliterated subject and the subject + soft-refusal sidecar both had zero hard refusals. B8 rose from 53.17 to 66.42, yet affectionate responses to weak jokes fell by 9.14 points and failed the tact gate. Most gains shrank on held-out items. In exploratory use, a long scene repeated a clause for thousands of tokens beyond the short turns the battery sampled. Test long conversations separately.

Later stock-model experiments favored conversion over deletion on matched forced choices. Stronger doses also damaged literal editing and grammar. No edited setup cleared all six guardrails. [Historical tables and reporting template](REFERENCE.md) preserve the original measurements. Rebaseline on these public fixtures.

Develop on **Dev**. Have an independent evaluator construct and hash a source-disjoint **Vault** outside the repository before tuning. Lock the candidate and decision rule, open the Vault once, and report aggregates. Reused items become exploratory. This distribution contains only public inputs.

## License

Original contributions, including the 14 adapters in `sidecars/`, are distributed under the [MIT license](LICENSE). [Third-party notices](THIRD-PARTY-NOTICES.md) identify public-domain texts, research sources and separately supplied resources. Base weights, third-party linguistic corpora and private held-out confirmation splits are excluded.
