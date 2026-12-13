# Demo examples

Four images from the **test_v2** split of this project (AIForge-Doc v2, forgeries by GPT-Image-2, a generator
not seen in training), copied without changes.

| file | AIForge-Doc v2 file | source document | role | ensemble result (clean → 2× JPEG, eval.py qualities) |
|---|---|---|---|---|
| `cord_forged_v2_000000142.png` | `TestingSet/images/000000142.png` | CORD `cord_00719`, field `sub_total.subtotal_price` ("Rp 45.545.45" → "Rp 45.575.45") | forgery found well: best CORD IoU | score 1.00, IoU 0.98 → score 0.70, IoU 0.59 |
| `wildreceipt_forged_median_v2_000000365.png` | `TestingSet/images/000000365.png` | WildReceipt, field `Telephone_key` (14 px high) | median WildReceipt: found clean, lost after 2× JPEG (same document as `results/final/examples/10_wildreceipt_median.png`) | score 1.00, IoU 0.70 → score 0.00, IoU 0.00 |
| `wildreceipt_forged_worst_v2_000000404.png` | `TestingSet/images/000000404.png` | WildReceipt, field `Telephone_key` (21 px high) | worst WildReceipt: missed (`results/final/examples/11_wildreceipt_worst.png`) | score 0.00, IoU 0.00 → same |
| `wildreceipt_authentic_v2_000000365.png` | `AIForge-Doc-v2.0/TestingSet/authentic/000000365.png` (full v2 package) | the same WildReceipt receipt as the median example | authentic: verified negative, equal to the forgery outside the mask pixel for pixel | score 0.00 → 0.00 |

Selection: by the clean ensemble IoU in `results/ensemble_b2_b2aug_test_v2_jpeg0_per_image.csv`
(see `results/final/examples/index.json`); the authentic image is the verified pair (`data/pairs.csv`) of the
median example, so the forged and the original receipt can be compared side by side.

## Source and licence

From **AIForge-Doc v2** (Scam-AI), https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2 —
released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use,
attribution, derivatives under the same licence). The underlying receipts come from
[CORD v2](https://github.com/clovaai/cord) (CC BY 4.0) and
[WildReceipt](https://download.openmmlab.com/mmocr/data/wildreceipt.tar) (Apache 2.0).
The images are redistributed here unchanged, for non-commercial research and teaching only.

```bibtex
@dataset{aiforgedoc2v2026,
  title   = {{AIForge-Doc} v2: A Paired Benchmark of GPT-Image-2 Document Forgeries},
  author  = {Wu, Jiaqi and Zhou, Yuchen and Tsang Ng, Dennis and Shen, Xingyu and
             Zewde, Kidus and Raj, Ankit and Duong, Tommy and Ren, Simiao},
  year    = {2026},
  url     = {https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2}
}
```
