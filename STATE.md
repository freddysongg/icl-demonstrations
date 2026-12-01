# ICL demonstrations project status

Last updated December 1, 2026. The baseline and full TF-IDF comparison are complete. The report source is ready for group review.

## Baseline completed

- Paper: [Rethinking the Role of Demonstrations](https://aclanthology.org/2022.emnlp-main.759/).
- Pilot: Channel MetaICL scored 32 GLUE MRPC validation pairs with no demonstrations, 16 correctly labeled demonstrations, and the same 16 with randomized labels. [Pilot results](results/mrpc-pilot-seed100.json)
- Full baseline: all 408 validation pairs. The few-shot runs used seeds `100, 13, 21, 42, 87` and 16 demonstrations per prompt. The no-demonstration condition ran once.
- Observed macro-F1: 46.43% without demonstrations, 56.79% with correct labels, and 57.12% with random labels. The few-shot sample standard deviations were 1.47 and 1.06 percentage points, respectively. Scores were recomputed from 4,488 predictions, and the first 32 predictions in each seed 100 condition matched the pilot. [Baseline summary](results/mrpc-baseline-summary.json) · [GPU run log](results/mrpc-baseline.log)

## TF-IDF comparison completed

- The two conditions used the same 408 validation pairs, five seeds, randomized label sequence, matched training labels, and exact token lengths. The full seed 100 run reproduced the first 32 pilot prompts and predictions. [Pilot results](results/mrpc-similarity-pilot-seed100.json)
- Observed macro-F1 was 58.26% for TF-IDF and 56.78% for matched random selection. The mean paired difference was 1.49 percentage points (sample SD 1.55 points). TF-IDF scored higher in four of five seeds. [Full results](results/mrpc-similarity-full-summary.json) · [Per-seed plot](results/mrpc-tfidf-paired-differences.png) · [GPU run log](results/mrpc-similarity-full.log)

## Run setup

On Jetstream2, put [the runner](baseline_pilot.py), the original Channel MetaICL checkpoint (`channel-metaicl.pt`), and the [MetaICL](https://github.com/facebookresearch/MetaICL) and [rethinking-demonstrations](https://github.com/Alrope123/rethinking-demonstrations) checkouts in the same directory under `/workspace`. The summaries record the source revisions, checkpoint SHA-256, dataset revision, and runtime versions. Activate `/workspace/env.sh` and run these commands in order from that directory so the full runs can check their pilot outputs.

```sh
python baseline_pilot.py
python baseline_pilot.py --full
python baseline_pilot.py --similarity-pilot
python baseline_pilot.py --similarity-full
```

The team instance `icl-demonstrations` was verified shelved after the experiments. Its workspace volume retains the runtime and checkpoint.

## Report and submission

The [LaTeX source](report/report-draft.tex) uses the [paired-seed figure](results/mrpc-tfidf-paired-differences.png). From `report/`, run `pdflatex report-draft.tex` twice to resolve table and figure references. The body is four pages, followed by the references and appendix. The author contribution statement and grader access to the private repository still need to be confirmed before submission.
