# Environment of the BF16 reruns (chain_bf16_rerun.sh)

These runs are **not** on the firmware of endnote [c]. The node was rebooted on December 16 at about
20:45 UTC and came back with older GPU firmware:

| | endnote [c] (December 10 to 16) | these runs (December 17) |
|---|---|---|
| power management firmware | 04.86.18.00 (`0x04561200`) | 04.86.11.02 (`0x04560b02`) |
| VBIOS | `113-M355-01-1K1-040C`, build `00193069` | `113-M355-01-1K1-010C`, build `00167319` |
| amdgpu | 6.19.14.31400100 | 6.19.14.31400100 |
| AMD SMI, ROCm | 26.5.0, 7.14.0 | 26.5.0, 7.14.0 |

Same host (`smci355-ccs-aus-m01-29`) and GPUs (for example `0000:95:00.0`, serial 692519011408, 1,400 W power
limit). The run was approved to go ahead on this firmware (`ALLOW_FW=1`) and to be reported as a separate
environment. Every run records the firmware in its `_pm.npz` (`pmfw_version`) and the VBIOS in its JSON
(`gpu.vbios`, `gpu.vbios_build`).
