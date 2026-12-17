# Anomaly Detection in Human Motion: Learning a Shared Direction of Abnormality

This repository contains the implementation and experiments for my MSc thesis at Delft University of Technology on style-based anomaly detection in 3D human motion, using pretrained MotionCLIP embeddings on the PersonaMotion (PerMo) dataset.

Style-based anomalies occur when the same action is performed with an abnormal execution style, for example a drunken walk compared with a healthy walk. The project investigates whether different anomalous styles share a common direction in the MotionCLIP embedding space, and whether this direction transfers to unseen actors, actions and styles.

---

# Repository Structure

```text
├── MotionCLIP_experiment/
│   ├── finetuning/
│   ├── anomaly_detection/
│   ├── hyperbolic/
│   ├── visualization/
│   ├── evaluation/
│   ├── checkpoints/
│   └── scripts/
│
├── MotionCLIP_ready_datasetFinalAll_1-60/
├── MotionCLIP_ready_datasetFinalAll_61-120/
├── MotionCLIP_ready_datasetFinalAll_1-120/
│
├── shellScripts/
│
├── combinedDataset.py
├── ntu_60-120.txt
├── smpl_pkl_files_120.txt
└── .gitignore
```

---

# Dataset

The experiments use the Condition category of PerMo, recorded with optical motion capture.

- **Normal:** Healthy
- **Anomalous:** Arm-aching, Drunken, Exhausted, Head-aching, Leg-aching, Text-necked
- **Actions:** Hop, Jump, Kick, Kick Something, Punch, Run, Throw, Transition, Walk, Wave
- **Subset:** 200 healthy and 200 anomalous motions, approximately balanced across styles, actions and actors

Each motion is stored as a `[60, 25, 6]` tensor: 60 frames, 25 motion entries (24 rotations and translation) and a 6D rotation representation.

---

# Method: Shared Anomaly Direction

1. **Encode** the motion with MotionCLIP and the action name with the CLIP ViT-B/32 text encoder.
2. **Pair** each anomalous motion with a healthy motion of the same action, preferably by the same actor.
3. **Initialise** one shared direction from the mean of the normalised healthy-to-anomalous displacements.
4. **Build the anomaly anchor** by adding the scaled direction to the action text anchor:

```text
anomaly_anchor = normalise(action_anchor + α · normalise(d))
```

At inference, a motion is classified by whether it is closer (cosine similarity) to the normal or the anomaly anchor. The action label is required, but the style label is not.

## Training

Residual adapters are inserted into MotionCLIP transformer layers 0 to 5. The original MotionCLIP and CLIP weights remain frozen. The adapters, the direction `d` and the scale `α` are learned using:

| Loss | Weight | Purpose |
|---|---|---|
| Binary classification | 1.0 | Separate normal and anomalous motions |
| Direction alignment | 0.5 | Align pair displacements with `d` (cross-actor pairs weighted 0.5) |
| Action-aware contrastive | 0.05 | Preserve action structure |

Optimiser: AdamW (learning rate 5e-4), batch of 16 pairs, up to 20 epochs with early stopping (patience 8).

---

# Baselines

- **Fine-tuned MotionCLIP:** the final two transformer layers and final normalisation layers are fine-tuned with a motion-text contrastive loss.
- **Anomaly-Aware MotionCLIP:** a two-stage adaptation of AA-CLIP from images to motion.

---

# Evaluation

The primary metric is AUROC, evaluated on seen data and with 4 actions, 2 actors and 0, 2 or 4 anomaly styles held out.

- **Mixed seen-unseen:** the test set contains both seen and held-out samples.
- **Fully unseen:** the test set contains only held-out samples.

## Results

| Split | Fine-tuned | Anomaly-Aware | Shared Direction |
|---|---|---|---|
| Seen | 0.948 | **0.999** | **0.999** |
| Mixed: actions, actors | 0.759 | 0.854 | **0.873** |
| Mixed: + 2 styles | 0.731 | 0.781 | **0.830** |
| Mixed: + 4 styles | 0.683 | 0.760 | **0.784** |
| Fully unseen: actions, actors | 0.696 | 0.724 | **0.766** |
| Fully unseen: + 2 styles | 0.572 | 0.590 | **0.613** |
| Fully unseen: + 4 styles | 0.561 | 0.587 | **0.598** |

---

# Main Findings

- Anomalous motion contains a transferable shared component, although style-specific variation remains.
- Performance drops as more styles are withheld, and depends strongly on which styles are held out. Head-aching is the hardest.
- Average-displacement initialisation and the contrastive loss both help under distribution shift.
- Cross-category composition (for example, with Old Walk) shows qualitative transfer, but the direction is not fully disentangled from other style information.

## Limitations and Future Work

The dataset is small, the action label must be known, and a single direction cannot capture all differences between styles. Future work could explore multiple or hierarchical anomaly directions, larger datasets and joint action estimation.

---

# References

- Tevet et al. MotionCLIP: Exposing Human Motion Generation to CLIP Space. ECCV 2022.
- Ma et al. AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP. CVPR 2025.
- Kim et al. PersonaBooth: Personalized Text-to-Motion Generation. CVPR 2025.
