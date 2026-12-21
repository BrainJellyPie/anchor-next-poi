# ANCHOR

Code for the WSDM 2027 short paper

> **Beyond the Prompt: Anchoring Frozen LLMs with Mobility Statistics for Next POI Recommendation**
> Soyeon Lee and Minhyeok Lee

A zero-shot LLM can only name places that appear in its prompt, yet more than one
third of next visits on NYC, TKY and CA go to places that the prompt never shows.
ANCHOR keeps the LLM frozen and works in three parts.

1. **Mobility mixture.** 33 count-based experts (user habit, user sequence, current
   trip, collective flow, geography and popularity) score every known place.
   Their weights depend on a context group and are fit by EM on validation targets.
2. **Anchor list.** The 20 places with the highest mixture probability are shown to
   the LLM in rank order, each with its category, distance from the current place,
   number of past visits and mixture rank. The LLM re-orders the list.
3. **Evidence fusion.** A conditional logit fuses the anchored answer, the LLM's free
   (zero-shot) answer and ten statistical features. Its 16 weights are fit on
   validation queries pooled over cities.

## Requirements

Python 3.10 or later and

```
pip install -r requirements.txt
```

The mixture and the fusion need only NumPy, pandas and SciPy. LLM queries use
`httpx` and an API key for each backbone (see below).

## Data

**NYC, TKY and CA.** Download `dataset/NYC.zip`, `dataset/TKY.zip` and
`dataset/Gowalla-CA.zip` from the [GETNext repository](https://github.com/songyangme/GETNext)
and unzip them into one folder:

```
data/NYC/NYC/NYC_{train,val,test}.csv
data/TKY/TKY_{train,val,test}.csv
data/Gowalla-CA/gowalla_{train,val,test}.csv
```

A query is a trajectory with at least three check-ins whose user appears in the
training split. The last check-in is the target, and its time is given.

**TKY† (STHGCN preprocessing).** LLM4POI and GA-LLM evaluate TKY with the
preprocessing of [STHGCN](https://github.com/alipay/Spatio-Temporal-Hypergraph-Model).
To build this split, take `dataset_TSMC2014_TKY.txt` from `data/tky/raw.zip` of the
STHGCN repository and call

```
python scripts/prepare_tky_sthgcn.py dataset_TSMC2014_TKY.txt data/TKY-S
```

The script prints the split statistics (405,000 check-ins, 65,499 trajectories,
and 274,597 / 6,868 / 7,038 training / validation / test samples, as listed by
STHGCN) and writes the split in the GETNext layout. The city name is `TKY-S`, and
here a query needs only two check-ins, since STHGCN evaluates every such session.

## Usage

All scripts write to `outputs/` by default (`--out` changes this).

**1. Mobility mixture and candidates**

```
python scripts/build_candidates.py --data-root data --city NYC
```

This fits the mixture on the validation split and stores the mixture
probabilities of every validation and test query. Validation scores are
cross-fitted, so the weights that score one half of the validation queries are fit
on the other half. Repeat for `TKY`, `CA` and `TKY-S`.

**2. LLM answers**

```
export ANTHROPIC_API_KEY=...       # haiku: Claude Haiku 5.5
export OPENAI_API_KEY=...          # gpt:   GPT-6 Luna
export DASHSCOPE_API_KEY=...       # qwen:  Qwen3.8-Flash
export DASHSCOPE_BASE_URL=...      # optional, OpenAI-compatible DashScope endpoint

# validation sample for fitting the fusion
python scripts/query_llm.py --data-root data --city NYC --split val --limit 600 --backbone haiku --variant free
python scripts/query_llm.py --data-root data --city NYC --split val --limit 600 --backbone haiku --variant anchored

# all test queries
python scripts/query_llm.py --data-root data --city NYC --split test --backbone haiku --variant free
python scripts/query_llm.py --data-root data --city NYC --split test --backbone haiku --variant anchored
```

Answers are appended to `outputs/<city>/llm/<backbone>/<split>_<variant>.jsonl`, and
queries with an answer are skipped when the same command is given again.
`--show-prompt` prints one prompt without contacting any API. Qwen3.8-Flash is
queried with thinking mode off, temperature 0 and at most 1,000 output tokens.
Claude Haiku 5.5 does not take a temperature setting, so its answers can vary
between calls.

**3. Evidence fusion**

```
# ANCHOR with one backbone
python scripts/fit_fusion.py --data-root data --cities NYC TKY CA \
    --lists haiku:free haiku:anchored --name anchor-haiku

# zero-shot answer and statistics only
python scripts/fit_fusion.py --data-root data --cities NYC TKY CA \
    --lists haiku:free --name zeroshot-fusion-haiku

# ensemble of three backbones
python scripts/fit_fusion.py --data-root data --cities NYC TKY CA \
    --lists haiku:free haiku:anchored gpt:free gpt:anchored qwen:free qwen:anchored \
    --name anchor-ensemble

# statistics without any LLM list
python scripts/fit_fusion.py --data-root data --cities NYC TKY CA --name fused-mixture
```

**4. Evaluation**

```
python scripts/evaluate.py --data-root data --city NYC \
    --systems llm:haiku:free llm:haiku:anchored fused:anchor-haiku mixture --by-target-type
```

This reports Acc@1, Acc@5, Acc@10 and MRR@10, paired bootstrap intervals and
McNemar tests against the first system, and with `--by-target-type` the accuracy
for targets in the current trip, in the last 40 check-ins, only in older history,
and never visited.

## Prompt variants

| `--variant` | Content added to the free prompt |
|---|---|
| `free` | none (history, current trip and target time, as in LLM-Mob) |
| `anchored` | top 20 mixture places in rank order with evidence and ranks |
| `anchored-shuffled` | the same places in random order, ranks hidden |
| `anchored-no-evidence` | the same list with ranks only |
| `anchored-no-trust` | the same list without the sentence that the statistical model is usually right |
| `hints` | top 12 mixture places in random order with evidence |
| `hints-ordered` | the same hints in mixture order |
| `hints-ranked` | the same hints in mixture order with their ranks |
| `hints-no-evidence` | the same hints without evidence |
| `hints-personal` | hints from the personal experts (habit, sequence, trip) |
| `hints-collective` | hints from the collective experts (flow, geography, popularity) |
| `nearest` | the 20 places nearest to the current place, as in LLMMove |

`--size` changes the number of listed places.

## Code layout

```
anchor/data.py        check-in splits and queries
anchor/experts.py     the 33 mobility experts and their context groups
anchor/mixture.py     EM weights, context gating and the choice of weighting scheme
anchor/prompts.py     prompt templates and answer parsing
anchor/llm.py         HTTP clients for the three backbones
anchor/fusion.py      candidate features and the conditional logit
anchor/metrics.py     Acc@k, MRR, paired bootstrap and McNemar tests
scripts/              data preparation, candidates, LLM queries, fusion, evaluation
```

## Citation

```bibtex
@inproceedings{lee2027anchor,
  title     = {Beyond the Prompt: Anchoring Frozen {LLMs} with Mobility Statistics for Next {POI} Recommendation},
  author    = {Lee, Soyeon and Lee, Minhyeok},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027}
}
```

## License

MIT
