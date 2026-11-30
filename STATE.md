# ICL demonstrations project status

Last updated November 30, 2026. The baseline reproduction is complete and the similarity experiment is in design.

## Baseline completed

- Paper: [Rethinking the Role of Demonstrations](https://aclanthology.org/2022.emnlp-main.759/).
- Pilot: Channel MetaICL scored 32 GLUE MRPC validation pairs with no demonstrations, 16 correctly labeled demonstrations, and the same 16 with randomized labels. [Pilot results](results/mrpc-pilot-seed100.json)
- Full baseline: all 408 validation pairs. The few-shot runs used seeds `100, 13, 21, 42, 87` and 16 demonstrations per prompt. The no-demonstration condition ran once.
- Observed macro-F1: 46.43% without demonstrations, 56.79% with correct labels, and 57.12% with random labels. The few-shot sample standard deviations were 1.47 and 1.06 percentage points, respectively. Scores were recomputed from 4,488 predictions, and the first 32 predictions in each seed 100 condition matched the pilot. [Baseline summary](results/mrpc-baseline-summary.json) · [GPU run log](results/mrpc-baseline.log)

## Run setup

On Jetstream2, put [the runner](baseline_pilot.py), the original Channel MetaICL checkpoint (`channel-metaicl.pt`), and the [MetaICL](https://github.com/facebookresearch/MetaICL) and [rethinking-demonstrations](https://github.com/Alrope123/rethinking-demonstrations) checkouts in the same directory under `/workspace`. The summary records the source revisions, checkpoint URL and SHA-256, dataset revision, and runtime versions. Activate `/workspace/env.sh` and run `python baseline_pilot.py --full`.

The team instance `icl-demonstrations` was verified shelved after the full baseline. Its workspace volume retains the runtime and checkpoint.

## Next experiment

Compare textually similar and randomly selected MRPC demonstrations while randomizing their displayed labels in both conditions. Agree on the similarity measure, controls, and predictions before the pilot. The pilot, full similarity comparison, and final report are pending.
