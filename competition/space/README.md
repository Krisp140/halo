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

Nemotron 3.5 Lightning learned to write and repair Python controllers for two robot arms.
A smaller vision policy learned from simulated rollouts. The Space pairs selected hardware
recordings with the simulation benchmark and an example of a controller repair.

On six unseen Tray-Ball tasks, the base model passed 32 of 144 simulated worlds after
integrity checks. The checkpoint trained on filtered rollouts passed 120. The results
explorer includes both training variants, the supervised checkpoint and the base model.

Team lead: @Krisp140

White Circle Halo Competition · NVIDIA Nemotron post-training
