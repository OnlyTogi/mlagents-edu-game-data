# Training records for "Design and Technical Assessment of a Game-Based Environment for Visualizing Reinforcement and Imitation Learning"

This repository holds the archived Unity ML-Agents training records analysed in the article by M. Aksu and T. F. Deveci (Kırşehir Ahi Evran University). It contains the trainer configurations, TensorBoard event files, checkpoints, the demonstration file, and the ONNX models deployed in the game scenes.

Software recorded in the trainer logs: Unity 2022.3.37f1, com.unity.ml-agents 2.0.1, Python 3.7.9, mlagents / mlagents_envs 0.29.0, PyTorch 1.7.0+cu110.

## Contents

| Folder | Content |
|---|---|
| `config/` | Trainer YAML files used to launch the runs (`MoveToGoal.yaml`, `ButtonReward.yaml`, `ButtonRewardWithImitation.yaml`). |
| `results/` | The seven training runs analysed in the article (see table below). Each run contains the TensorBoard event files, `.pt` and `.onnx` checkpoints, and, where retained, `configuration.yaml` and `run_logs/`. |
| `demonstrations/butondemo.demo` | Demonstration recorded in the simulation by one author and referenced by the three GAIL runs. |
| `deployed_models/` | The ONNX files assigned in the Unity scenes. |
| `scripts/` | Dependency-free Python scripts that recompute Table 4 and the demonstration outcomes from the raw files. |
| `SHA256SUMS.txt` | SHA-256 checksums of all `.onnx` and `.demo` files. |

## Runs

| Run folder | Article label | Task | Notes |
|---|---|---|---|
| `results/ModEdu` | Navigation 1 | Navigation | Deployed in MiniEduScene as `MinEdu.onnx` (516,354 steps). |
| `results/MiniEdu` | Navigation 2 | Navigation | Deployed in MidEduScene as `ModEdu.onnx` (53,237 steps). |
| `results/LargeEdu` | Navigation 3 | Navigation | Deployed in LargeEduScene as `LargeEdu.onnx` (701,788 steps). |
| `results/button_run_1` | Button PPO | Button-and-goal | PPO only. Resumed training: three event files. |
| `results/button_imitation_run_1` | Button GAIL 1 | Button-and-goal | PPO + GAIL, strength 0.3. |
| `results/button_imitation_run_2` | Button GAIL 2 | Button-and-goal | PPO + GAIL, strength 0.6. |
| `results/button_imitation_run_3` | Button GAIL 3 | Button-and-goal | PPO + GAIL, strength 1.0. No retained `configuration.yaml`; settings come from the TensorBoard hyperparameter summary. Deployed in ButtonScene as `ButtonReward.onnx` (9,025,316 steps). |

The scene names and run names do not follow the same order (MiniEduScene uses the ModEdu run and MidEduScene uses the MiniEdu run). The mapping above was verified by SHA-256 comparison between `deployed_models/` and the exported checkpoints in `results/`.

All retained YAML files specify `seed: -1`, so ML-Agents drew a random seed at launch. The realized seeds were not logged.

## Reproducing the reported numbers

Both scripts only need Python 3 (no TensorBoard or ML-Agents installation).

```
cd results
python ../scripts/table4_summaries.py ModEdu MiniEdu LargeEdu button_run_1 button_imitation_run_1 button_imitation_run_2 button_imitation_run_3
python ../scripts/demo_outcomes.py ../demonstrations/butondemo.demo
```

`table4_summaries.py` reports the mean and sample SD of environmental return and episode length over the last five summary steps that contain both values. `demo_outcomes.py` counts terminal outcomes by the sign of the terminal reward and reports the mean per-episode environmental return, reading the 2,680 records listed in the file metadata.

## License

The data in this repository are released under the Creative Commons Attribution 4.0 International license (CC BY 4.0). The scripts are released under the MIT license.

## Contact

Corresponding author: Mustafa Aksu, mustafa.aksu@ahievran.edu.tr
