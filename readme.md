
# microgpt-java / GUI and CLI


# Summary
- The blog post walks through building a tiny GPT-style transformer from first principles: token embeddings, positional encodings, self-attention with multiple heads, a small MLP, and an output head.
- It implements a minimal autograd engine to support backprop (à la micrograd), then trains the model on a tiny character-level dataset (names) and samples new names.
- The focus is educational clarity over performance: compact code, few dependencies, and small model sizes to make the components and training dynamics easy to understand and tinker with.

microgpt-java is based on that work. It is a faithful rewrite of the blog’s Python version into Java, preserving the core model, training loop, and sampling flow. In addition, it adds a lightweight Swing GUI for visualization (attention heatmaps, parameter matrices, gradients) alongside a pure CLI variant.

The Blog this work originates from can be found [HERE](https://karpathy.github.io/2026/02/12/microgpt/)


# Quick start (Java)
- Prerequisite: Install a JDK (Java 8+). Verify:

```bash
java -version
javac -version
```

Compile (outputs to `bin/`)
```bash
javac -d bin microgpt.java microgptcli.java
```

Run GUI (Swing)
```bash
java -cp bin microgpt
```

Run GUI without UI (headless CLI mode of GUI app)
```bash
java -cp bin microgpt --nogui
```

Run CLI app
```bash
java -cp bin microgptcli
```

Copy to clipboard (optional)
- GitHub adds a copy button to code blocks above.
- Or copy a command manually per OS:

macOS
```bash
printf 'java -cp bin microgpt\n' | pbcopy
```

Linux (with xclip)
```bash
printf 'java -cp bin microgpt\n' | xclip -selection clipboard
```

Windows PowerShell
```powershell
'java -cp bin microgpt' | Set-Clipboard
```

Notes
- On first run, `input.txt` is fetched from GitHub; ensure network access. To avoid the download, pre-create `input.txt` in the repo root.
- No external libraries are required; everything is standard Java + Swing.
 - Compiled classes are written to `bin/` (already git-ignored). Clean with `rm -rf bin/*` if needed.
