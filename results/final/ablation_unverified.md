# Ablation: unverified negatives instead of verified pairs (SegFormer-B2, no augmentations)

Question: with v1 authentic files as negatives (for SROIE / WildReceipt they come from another JPEG decoder than the forgery), does the model learn the decoder shortcut instead of the edit?

| model (train negatives) | test_v1 clean | test_v2 clean | test_v2 2× JPEG | test_v1, official negatives | test_v2, v1-proxy negatives |
|---|---|---|---|---|---|
| B2, verified pairs | 0.997 / 0.934 | 0.952 / 0.714 | 0.563 / 0.018 | 0.998 / 0.934 | 0.950 / 0.714 |
| B2, unverified negatives | 0.998 / 0.937 | 0.959 / 0.708 | 0.548 / 0.021 | 0.998 / 0.937 | 0.957 / 0.708 |

AUC / IoU, from results/segformer_b2[_unverified]_test_*.json. Test negatives are verified pairs unless the column says otherwise.

**Conclusion.** The two models are within 0.01 AUC and 0.006 IoU on every test set, including the unverified-negative test sets where a decoder shortcut would show up as a higher AUC. So with mask supervision on 512² patches the model did not learn the decoder shortcut: the loss on the field makes it look at the edited region, and the decoder difference is spread over the whole page. Verified pairs remain the cleaner protocol (they rule the shortcut out by construction), but they are not what makes the model work. Neither variant survives JPEG re-compression (2× JPEG: AUC ~0.55); only the degradation augmentations fix that.
