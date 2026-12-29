# LoRA vs. DoRA on Spider

Does DoRA improve text-to-SQL execution accuracy over LoRA at rank 8? We fine-tuned Qwen2.5-1.5B on 3,000 Spider examples and evaluated each adapter on the same 300 development questions across three random seeds.

**The result depended on the seed.** LoRA's execution accuracy ranged from 0.3 percentage points below DoRA's to 4.0 points above it. The study cannot establish that the methods are equivalent.

| Seed | Only LoRA correct | Only DoRA correct | LoRA minus DoRA | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: |
| 42 | 17 | 14 | +1.0 pp | 0.7201 |
| 43 | 24 | 12 | +4.0 pp | 0.0652 |
| 44 | 18 | 19 | −0.3 pp | 1.0000 |

The two count columns show disagreements out of 300 paired predictions per seed. All runs reuse the same questions, so pooling them as 900 independent observations would overstate the evidence.

## Explore the experiment

- [Training setup, execution scoring, artifacts and limitations](experiment/README.md)
- [Paired comparison script](experiment/compare_seeds.py) checks question alignment before comparing saved correctness flags.
- [Comparison tests](experiment/test_comparison.py)

The results apply to one model, one adapter rank and one task. See the experiment notes for training cost and per-seed results.
