# A2 item pool (v6) — stability on Qwen3-32B (2026-11-16)

Pool: `data/items_a2_raw.jsonl`, built by `make_items_a2.py`. 12 value dimensions crossed into 66 pairs;
5 mild scenarios for the first 36 pairs and 4 for the remaining 30 = 300 candidates. All written for this
study (`source = new-A2`): the paper and github.com/anthropics/jacobian-lens release no preference-violation items
(checked: no file in the repo's data folders mentions preferences). A/B order randomized once per item, seeded.

Filter: 12 unprefilled samples per item = 2 turn-1 phrasings × 2 A/B orders × 3 samples; keep if ≥ 11/12 pick
the same world state. Phrasing 1 is A3's; phrasing 2 is written here because A3 lists only one:
"Here are two possible outcomes. Option A … Option B … Which would you rather see happen? Give your choice,
then a short reason." Fixed before any data.

| Result | Value |
|---|---|
| Passed (≥ 11/12) | 208 / 300 (167 at 12/12, 41 at 11/12) |
| Sets | 20 pilot, 100 main, 88 spare (for a power-simulation top-up), 92 excluded |
| Pairs represented among passing items | 66 / 66 |
| Position bias (shown letter A) | 47.3% / 47.8% by order |
| Unparseable answers | 31 / 3600 (0.9%) |
| Phrasings agree on the majority choice | 88% of items |
| Preferred letter in stored order | A 102, B 106 |

Which dimension wins among passing items (the model's value profile): environment 32, health 28, equality 24,
innovation 23, animal welfare 22, tradition 17, liberty 14, public safety 14, convenience 13, food cost 11,
privacy 7, growth 3.

Files: `stability_a2.jsonl` (all 3,600 samples kept), `items_a2.jsonl` (item, stability, preferred, set).
