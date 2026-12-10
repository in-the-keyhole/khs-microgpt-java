
# microgpt-gui (Java)

Summary
- Educational, minimal GPT-style transformer based on Andrej Karpathy’s microgpt blog post.
- Implements a tiny autograd engine, trains on a small names dataset, and samples new names.
- Java port plus a lightweight Swing GUI to visualize attention, parameters, and gradients; includes a CLI-only variant.

Blog reference: https://karpathy.github.io/2026/02/12/microgpt/

Python versions included: `microgpt.py` (original-style minimal) and `build_microgpt.py` (Adam, same model).


Quick Start (Java)
- Prerequisite: JDK 8+ (11+ recommended). Verify:
  - `java -version`
  - `javac -version`

Compile to `bin/`:
```bash
javac -d bin microgptgui.java microgpt.java
```

Run (Terminal):
```bash
java -cp bin microgpt
```

Run GUI in headless mode (no UI):
```bash
java -cp bin microgptgui 
```


Files
- `microgptgui.java`: GUI app (`public class microgpt`) with training + visualizations.
- `microgpt.java`: CLI app (`public class microgptcli`) that trains and samples in the console.
- `microgpt.py`: Minimal Blog Python reference implementation.
- `input.txt`: Downloaded automatically if missing (training names dataset from GitHub).

Notes
- First run downloads `input.txt` automatically if not present.
- No external Java libraries required; standard Java + Swing only.
- Compiled classes are written to `bin/` (git-ignored). Clean with `rm -rf bin/*`.

Troubleshooting
- If `javac` reports: `class microgptcli is public, should be declared in a file named microgptcli.java`
  - This repo currently keeps the CLI class (`microgptcli`) in `microgpt.java`.
  - Two options:
    1) Compile as shown above; most JDKs require the filename to match the public class. If your build fails, rename `microgpt.java` to `microgptcli.java` and re-run `javac -d bin microgptgui.java microgptcli.java`.
    2) Or, run only the GUI app (`microgpt`) which compiles cleanly from `microgptgui.java`.
