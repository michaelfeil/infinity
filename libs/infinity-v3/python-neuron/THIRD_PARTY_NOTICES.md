# Third-party notices (infinity-v3-neuron)

The license scope in [LICENSE](LICENSE) applies; [NOTICE](NOTICE) lists the Infinity V3 attribution.

| Component | License and attribution |
| --- | --- |
| NKI kernels in `infinity_v3_neuron/kernels/` adapted from <https://huggingface.co/kernels/jburtoft/gte-encoder-neuron-kernels> (`attn_block.py`, `attn_block_pack.py`, `mlp_ln.py`, `res_ln.py`, and `mb_mlp.py` / `mb_block.py` / `mb_block_ms.py`, derived from them) | Apache-2.0 ([text](LICENSES/Apache-2.0.txt)); source and modifications are stated in each file header. |
| Patterns from the NKI Library (nkilib) `attention_cte` kernel used in `infinity_v3_neuron/kernels/attn_short.py` and `laya_neuron/kernels/attn_short.py` | Apache-2.0 ([text](LICENSES/Apache-2.0.txt)); attribution in the file header. |
| Other code in this package | Infinity Restricted MIT License 1.0 ([text](LICENSES/Infinity-Restricted-MIT-1.0.txt)), within the scope of [LICENSE](LICENSE). |
