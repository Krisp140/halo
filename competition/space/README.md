---
title: Robot-Dev
emoji: 🦾
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
fullWidth: true
short_description: Watch two YAM arms balance a ball and explore the Nemotron runs.
tags:
  - robotics
  - nemotron
  - halo
---

# Robot-Dev

On six unseen Tray-Ball tasks, guarded pass@1 rose from **22.2% to 83.3%**
with the guarded RFT + White Circle checkpoint. These scores come from simulation.

Nemotron 3.5 Lightning learned to write and repair Python controllers for two robot arms.
A smaller vision policy learned from simulated rollouts. The Space pairs selected real
robot recordings with simulation comparisons and four interactive tool transcripts.

Frozen-Mamba supervised fine-tuning raised guarded success from 32 to 117 of
144 simulated worlds. Two rejection fine-tuning runs
started from that same checkpoint. Unguarded training fell to 88 passes, while
the run with physics and White Circle checks reached 120.

Team lead: @Krisp140

White Circle Halo Competition · NVIDIA Nemotron post-training
