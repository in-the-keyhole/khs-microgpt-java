
microgpt-java / GUI and CLI


Summary
- The blog post walks through building a tiny GPT-style transformer from first principles: token embeddings, positional encodings, self-attention with multiple heads, a small MLP, and an output head.
- It implements a minimal autograd engine to support backprop (à la micrograd), then trains the model on a tiny character-level dataset (names) and samples new names.
- The focus is educational clarity over performance: compact code, few dependencies, and small model sizes to make the components and training dynamics easy to understand and tinker with.

This repository is based on that work. It is a faithful rewrite of the blog’s Python version into Java, preserving the core model, training loop, and sampling flow. In addition, it adds a lightweight Swing GUI for visualization (attention heatmaps, parameter matrices, gradients) alongside a pure CLI variant.

Here's the article source this work originates from:
https://karpathy.github.io/2026/02/12/microgpt/



Quick start (Java Command Line Interface)
- Prerequisite: Install a JDK (Java 8+ is fine). Verify with `java -version` and `javac -version`.
- Compile both apps: `javac microgpt.java microgptcli.java`
- First run downloads `input.txt` (names dataset) to the repo root. If offline, place your own `input.txt` (one name per line) in the repo root beforehand.

Run the GUI app (Swing)
- Launch: `java microgpt`
- Behavior: Opens a Swing UI that can train, show attention heatmaps, parameter matrices, and sample outputs. Training and visualization happen on small toy settings for speed.
- CLI mode toggle: Run the same binary without UI via `java microgpt --nogui`.

Run the command-line app
- Launch: `java microgptcli`
- Behavior: Trains for ~1000 steps and then prints a set of sampled names to stdout. Progress and loss are printed during training.

Notes
- On first run, `input.txt` is fetched from GitHub; ensure network access. To avoid the download, pre-create `input.txt` in the repo root.
- No external libraries are required; everything is standard Java + Swing.
