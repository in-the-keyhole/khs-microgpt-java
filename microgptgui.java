import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

// Port of microgpt.py to a single-file Java program with no dependencies.
// Contains a create() factory and a main() entry so it can run with just the JRE.
// GUI: This file also embeds a simple Swing UI to visualize forward attention
// heatmaps (layer 0, head 0) and per-parameter-group gradient norms after
// backprop. Launch with no args to open the GUI, or with --nogui for CLI.
public class microgptgui {
    // Random with fixed seed for reproducibility
    private static final Random RNG = new Random(42);

    // Dataset
    private final List<String> docs = new ArrayList<>();
    private final List<Character> uchars = new ArrayList<>();
    private final Map<Character, Integer> charToIdx = new HashMap<>();
    private int BOS;
    private int vocabSize;

    // Model hyperparameters
    private final int nLayer = 1;      // number of transformer layers
    private final int nEmbd = 16;      // embedding dimension
    private final int blockSize = 16;  // max context length
    private final int nHead = 4;       // number of attention heads
    private final int headDim = nEmbd / nHead;

    // State dict: name -> matrix [nout][nin] of Value
    private final Map<String, Value[][]> state = new LinkedHashMap<>();
    private final List<Value> params = new ArrayList<>(); // flattened params

    // Optimizer buffers
    private final double learningRate = 0.01;
    private final double beta1 = 0.85;
    private final double beta2 = 0.99;
    private final double epsAdam = 1e-8;
    private double[] m; // first moment
    private double[] v; // second moment

    // Visualization state (last step)
    private double[][] lastAttnHeatmap; // attention weights per pos (layer0, head0)
    private Map<String, Double> lastGradNorms = new LinkedHashMap<>();
    private double lastLoss = Double.NaN;
    private int stepCursor = 0; // which doc is used next
    private int maxTrainSteps = 1000; // stop condition for auto-train

    // Sampling-time visualization (per forward pass)
    // visLastAttn[li][h][t] holds attention weights over time t for each head h at layer li
    private double[][][] visLastAttn; // ragged third dimension per step
    private int visLastPosId = -1;    // position id used in last gpt() call
    private int visLastTokenId = -1;  // token id used in last gpt() call
    // Per-head Q/K/V magnitudes for the most recent step (per layer/head)
    private double[][] visQmag; // [layer][head]
    private double[][] visKmag; // [layer][head]
    private double[][] visVmag; // [layer][head]

    // Parameter info container for UI
    static class ParamInfo {
        final String name;
        final int rows;
        final int cols;
        final int count;
        final double l2;
        ParamInfo(String name, int rows, int cols, int count, double l2) {
            this.name = name; this.rows = rows; this.cols = cols; this.count = count; this.l2 = l2;
        }
    }

    // Autograd scalar Value
    static final class Value {
        double data;
        double grad;
        final List<Value> children;
        final List<Double> localGrads; // derivative of this node w.r.t. children

        Value(double data) {
            this.data = data;
            this.grad = 0.0;
            this.children = Collections.emptyList();
            this.localGrads = Collections.emptyList();
        }

        Value(double data, List<Value> children, List<Double> localGrads) {
            this.data = data;
            this.grad = 0.0;
            this.children = children;
            this.localGrads = localGrads;
        }

        Value add(Value other) {
            return new Value(this.data + other.data,
                    Arrays.asList(this, other), Arrays.asList(1.0, 1.0));
        }

        Value mul(Value other) {
            return new Value(this.data * other.data,
                    Arrays.asList(this, other), Arrays.asList(other.data, this.data));
        }

        Value pow(double p) {
            // d/dx x^p = p * x^(p-1)
            double out = Math.pow(this.data, p);
            double lg = (p == 0.0) ? 0.0 : p * Math.pow(this.data, p - 1.0);
            return new Value(out, Arrays.asList(this), Arrays.asList(lg));
        }

        Value log() {
            return new Value(Math.log(this.data), Arrays.asList(this), Arrays.asList(1.0 / this.data));
        }

        Value exp() {
            double e = Math.exp(this.data);
            return new Value(e, Arrays.asList(this), Arrays.asList(e));
        }

        Value relu() {
            double out = Math.max(0.0, this.data);
            double lg = this.data > 0.0 ? 1.0 : 0.0;
            return new Value(out, Arrays.asList(this), Arrays.asList(lg));
        }

        Value neg() { return this.mul(new Value(-1.0)); }
        Value sub(Value other) { return this.add(other.neg()); }
        Value div(Value other) { return this.mul(other.pow(-1.0)); }
        Value div(double c) { return this.mul(new Value(1.0 / c)); }
        Value mul(double c) { return this.mul(new Value(c)); }
        Value add(double c) { return this.add(new Value(c)); }

        void backward() {
            // Build topological order via DFS
            List<Value> topo = new ArrayList<>();
            Set<Value> visited = Collections.newSetFromMap(new IdentityHashMap<>());
            dfs(this, visited, topo);
            this.grad = 1.0;
            for (int i = topo.size() - 1; i >= 0; i--) {
                Value v = topo.get(i);
                for (int j = 0; j < v.children.size(); j++) {
                    Value child = v.children.get(j);
                    double lg = v.localGrads.get(j);
                    child.grad += lg * v.grad;
                }
            }
        }

        private static void dfs(Value v, Set<Value> visited, List<Value> topo) {
            if (!visited.contains(v)) {
                visited.add(v);
                for (Value c : v.children) dfs(c, visited, topo);
                topo.add(v);
            }
        }
    }

    // Factory to construct the app (loads data, initializes model)
    public static microgptgui create() throws IOException {
        microgptgui app = new microgptgui();
        app.ensureInputTXT();
        app.loadDocs();
        app.initVocab();
        app.initModel();
        return app;
    }

    // Entry point: trains and runs inference
    public static void main(String[] args) throws Exception {
        boolean gui = true;
        if (args != null) {
            for (String a : args) if ("--nogui".equalsIgnoreCase(a)) gui = false;
        }
        microgptgui app = create();
        if (gui) {
            UI.launch(app);
        } else {
            app.trainAndInfer();
        }
    }

    // Download input.txt if not present
    private void ensureInputTXT() throws IOException {
        Path p = Paths.get("input.txt");
        if (Files.exists(p)) return;
        String url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";
        System.out.println("input.txt not found, downloading...");
        HttpURLConnection conn = (HttpURLConnection) new URL(url).openConnection();
        conn.setConnectTimeout(15000);
        conn.setReadTimeout(15000);
        conn.setInstanceFollowRedirects(true);
        try (InputStream in = conn.getInputStream()) {
            Files.copy(in, p, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new IOException("Failed to download input.txt: " + e.getMessage(), e);
        }
    }

    private void loadDocs() throws IOException {
        try (BufferedReader br = Files.newBufferedReader(Paths.get("input.txt"), StandardCharsets.UTF_8)) {
            for (String line; (line = br.readLine()) != null; ) {
                line = line.trim();
                if (!line.isEmpty()) docs.add(line);
            }
        }
        Collections.shuffle(docs, RNG);
        System.out.println("num docs: " + docs.size());
    }

    private void initVocab() {
        Set<Character> set = new HashSet<>();
        for (String s : docs) for (int i = 0; i < s.length(); i++) set.add(s.charAt(i));
        List<Character> tmp = new ArrayList<>(set);
        tmp.sort(Comparator.naturalOrder());
        uchars.addAll(tmp);
        for (int i = 0; i < uchars.size(); i++) charToIdx.put(uchars.get(i), i);
        BOS = uchars.size();
        vocabSize = uchars.size() + 1;
        System.out.println("vocab size: " + vocabSize);
    }

    private static Value[][] matrix(int nout, int nin, double std) {
        Value[][] w = new Value[nout][nin];
        for (int i = 0; i < nout; i++) {
            for (int j = 0; j < nin; j++) {
                w[i][j] = new Value(RNG.nextGaussian() * std);
            }
        }
        return w;
    }

    private void addParams(Value[][] mat) {
        for (Value[] row : mat) for (Value p : row) params.add(p);
    }

    private void initModel() {
        // embeddings and head
        state.put("wte", matrix(vocabSize, nEmbd, 0.08));
        state.put("wpe", matrix(blockSize, nEmbd, 0.08));
        state.put("lm_head", matrix(vocabSize, nEmbd, 0.08));
        // transformer layers
        for (int i = 0; i < nLayer; i++) {
            state.put("layer" + i + ".attn_wq", matrix(nEmbd, nEmbd, 0.08));
            state.put("layer" + i + ".attn_wk", matrix(nEmbd, nEmbd, 0.08));
            state.put("layer" + i + ".attn_wv", matrix(nEmbd, nEmbd, 0.08));
            state.put("layer" + i + ".attn_wo", matrix(nEmbd, nEmbd, 0.08));
            state.put("layer" + i + ".mlp_fc1", matrix(4 * nEmbd, nEmbd, 0.08));
            state.put("layer" + i + ".mlp_fc2", matrix(nEmbd, 4 * nEmbd, 0.08));
        }
        for (Value[][] mat : state.values()) addParams(mat);
        System.out.println("num params: " + params.size());
        m = new double[params.size()];
        v = new double[params.size()];
    }

    private static Value[] linear(Value[] x, Value[][] w) {
        int nout = w.length, nin = w[0].length;
        Value[] out = new Value[nout];
        for (int i = 0; i < nout; i++) {
            Value acc = new Value(0.0);
            for (int j = 0; j < nin; j++) {
                acc = acc.add(w[i][j].mul(x[j]));
            }
            out[i] = acc;
        }
        return out;
    }

    private static Value[] softmax(Value[] logits) {
        double maxVal = -Double.MAX_VALUE;
        for (Value v : logits) if (v.data > maxVal) maxVal = v.data;
        Value total = new Value(0.0);
        Value[] exps = new Value[logits.length];
        for (int i = 0; i < logits.length; i++) {
            exps[i] = logits[i].sub(new Value(maxVal)).exp();
            total = total.add(exps[i]);
        }
        Value[] probs = new Value[logits.length];
        for (int i = 0; i < logits.length; i++) probs[i] = exps[i].div(total);
        return probs;
    }

    private static Value[] rmsnorm(Value[] x) {
        Value ms = new Value(0.0);
        for (Value xi : x) ms = ms.add(xi.mul(xi));
        ms = ms.div(x.length);
        Value scale = ms.add(1e-5).pow(-0.5);
        Value[] y = new Value[x.length];
        for (int i = 0; i < x.length; i++) y[i] = x[i].mul(scale);
        return y;
    }

    private Value[] gpt(int tokenId, int posId, List<List<Value[]>> keys, List<List<Value[]>> values) {
        Value[][] wte = state.get("wte");
        Value[][] wpe = state.get("wpe");
        Value[] tokEmb = wte[tokenId];
        Value[] posEmb = wpe[posId];
        Value[] x = new Value[nEmbd];
        for (int i = 0; i < nEmbd; i++) x[i] = tokEmb[i].add(posEmb[i]);
        x = rmsnorm(x);

        // Prepare per-step attention capture for visualization (sampling or debug)
        visLastPosId = posId;
        visLastTokenId = tokenId;
        visLastAttn = new double[nLayer][][];
        visQmag = new double[nLayer][nHead];
        visKmag = new double[nLayer][nHead];
        visVmag = new double[nLayer][nHead];

        for (int li = 0; li < nLayer; li++) {
            // Multi-head attention
            Value[] xResidual = x;
            x = rmsnorm(x);
            Value[] q = linear(x, state.get("layer" + li + ".attn_wq"));
            Value[] k = linear(x, state.get("layer" + li + ".attn_wk"));
            Value[] v = linear(x, state.get("layer" + li + ".attn_wv"));
            keys.get(li).add(k);
            values.get(li).add(v);
            List<Value> xAttn = new ArrayList<>(nEmbd);
            // allocate head arrays lazily once T (cache length) is known
            int Tlayer = keys.get(li).size();
            if (visLastAttn[li] == null) visLastAttn[li] = new double[nHead][];
            for (int h = 0; h < nHead; h++) {
                int hs = h * headDim;
                Value[] qh = Arrays.copyOfRange(q, hs, hs + headDim);
                // Collect k_h and v_h up to current time
                List<Value[]> khList = keys.get(li);
                List<Value[]> vhList = values.get(li);
                // Magnitude bars (RMS) for Q/K/V of this head at current step
                double sq;
                sq = 0.0; for (int j = 0; j < headDim; j++) { double d = qh[j].data; sq += d*d; }
                visQmag[li][h] = Math.sqrt(sq / Math.max(1, headDim));
                Value[] khCur = Arrays.copyOfRange(k, hs, hs + headDim);
                sq = 0.0; for (int j = 0; j < headDim; j++) { double d = khCur[j].data; sq += d*d; }
                visKmag[li][h] = Math.sqrt(sq / Math.max(1, headDim));
                Value[] vhCur = Arrays.copyOfRange(v, hs, hs + headDim);
                sq = 0.0; for (int j = 0; j < headDim; j++) { double d = vhCur[j].data; sq += d*d; }
                visVmag[li][h] = Math.sqrt(sq / Math.max(1, headDim));
                Value[] attnLogits = new Value[khList.size()];
                for (int t = 0; t < khList.size(); t++) {
                    Value[] kth = Arrays.copyOfRange(khList.get(t), hs, hs + headDim);
                    Value acc = new Value(0.0);
                    for (int j = 0; j < headDim; j++) acc = acc.add(qh[j].mul(kth[j]));
                    attnLogits[t] = acc.div(Math.sqrt(headDim));
                }
                Value[] attnWeights = softmax(attnLogits);
                // Visualization capture: record layer0 head0 attention weights row
                if (li == 0 && h == 0 && lastAttnHeatmap != null && posId < lastAttnHeatmap.length) {
                    int T = Math.min(attnWeights.length, lastAttnHeatmap[posId].length);
                    for (int t = 0; t < T; t++) {
                        lastAttnHeatmap[posId][t] = attnWeights[t].data;
                    }
                }
                // Store per-head attention for this step (for Sampling visualization)
                if (visLastAttn[li][h] == null || visLastAttn[li][h].length != Tlayer) {
                    visLastAttn[li][h] = new double[Tlayer];
                }
                for (int t = 0; t < Tlayer; t++) visLastAttn[li][h][t] = attnWeights[t].data;
                Value[] headOut = new Value[headDim];
                for (int j = 0; j < headDim; j++) {
                    Value acc = new Value(0.0);
                    for (int t = 0; t < vhList.size(); t++) {
                        Value[] vth = Arrays.copyOfRange(vhList.get(t), hs, hs + headDim);
                        acc = acc.add(attnWeights[t].mul(vth[j]));
                    }
                    headOut[j] = acc;
                }
                xAttn.addAll(Arrays.asList(headOut));
            }
            Value[] xAttnArr = xAttn.toArray(new Value[0]);
            x = linear(xAttnArr, state.get("layer" + li + ".attn_wo"));
            for (int i = 0; i < nEmbd; i++) x[i] = x[i].add(xResidual[i]);

            // MLP
            xResidual = x;
            x = rmsnorm(x);
            x = linear(x, state.get("layer" + li + ".mlp_fc1"));
            for (int i = 0; i < x.length; i++) x[i] = x[i].relu();
            x = linear(x, state.get("layer" + li + ".mlp_fc2"));
            for (int i = 0; i < nEmbd; i++) x[i] = x[i].add(xResidual[i]);
        }

        return linear(x, state.get("lm_head"));
    }

    // One training step on the next document; updates lastAttnHeatmap/lastGradNorms/lastLoss
    public synchronized double trainStep() {
        String doc = docs.get(stepCursor % docs.size());
        stepCursor++;
        int[] tokens = toTokens(doc);
        int n = Math.min(blockSize, tokens.length - 1);
        lastAttnHeatmap = new double[n][n];
        for (int i = 0; i < n; i++) Arrays.fill(lastAttnHeatmap[i], Double.NaN);

        List<List<Value[]>> keys = new ArrayList<>();
        List<List<Value[]>> values = new ArrayList<>();
        for (int i = 0; i < nLayer; i++) { keys.add(new ArrayList<>()); values.add(new ArrayList<>()); }

        List<Value> losses = new ArrayList<>();
        for (int posId = 0; posId < n; posId++) {
            int tokenId = tokens[posId];
            int targetId = tokens[posId + 1];
            Value[] logits = gpt(tokenId, posId, keys, values);
            Value[] probs = softmax(logits);
            Value lossT = probs[targetId].log().neg();
            losses.add(lossT);
        }
        Value loss = avg(losses);
        loss.backward();
        lastLoss = loss.data;

        // Compute gradient norms per parameter group name
        lastGradNorms = new LinkedHashMap<>();
        for (Map.Entry<String, Value[][]> e : state.entrySet()) {
            double s = 0.0;
            for (Value[] row : e.getValue()) {
                for (Value p : row) {
                    s += p.grad * p.grad;
                }
            }
            lastGradNorms.put(e.getKey(), Math.sqrt(s));
        }

        // Adam update and zero grads
        int step = stepCursor; // reuse cursor as proxy for step count
        double lrT = learningRate * (1.0 - (double) (step % 1000) / 1000.0);
        for (int i = 0; i < params.size(); i++) {
            Value p = params.get(i);
            m[i] = beta1 * m[i] + (1.0 - beta1) * p.grad;
            v[i] = beta2 * v[i] + (1.0 - beta2) * p.grad * p.grad;
            double mHat = m[i] / (1.0 - Math.pow(beta1, step));
            double vHat = v[i] / (1.0 - Math.pow(beta2, step));
            p.data -= lrT * mHat / (Math.sqrt(vHat) + epsAdam);
            p.grad = 0.0;
        }

        return lastLoss;
    }

    // Expose last visualization data
    public synchronized double[][] getLastAttnHeatmap() { return lastAttnHeatmap; }
    public synchronized Map<String, Double> getLastGradNorms() { return new LinkedHashMap<>(lastGradNorms); }
    public synchronized double getLastLoss() { return lastLoss; }
    public synchronized boolean isTrainingDone() { return stepCursor >= maxTrainSteps; }
    public synchronized int getTrainStepCount() { return stepCursor; }
    public synchronized int getMaxTrainSteps() { return maxTrainSteps; }
    public synchronized void setMaxTrainSteps(int n) { this.maxTrainSteps = Math.max(1, n); }
    // Sampling vis accessors
    public synchronized double[][][] getVisLastAttn() { return visLastAttn; }
    public synchronized int getVisLastPosId() { return visLastPosId; }
    public synchronized int getVisLastTokenId() { return visLastTokenId; }
    public synchronized double[][] getVisQmag() { return visQmag; }
    public synchronized double[][] getVisKmag() { return visKmag; }
    public synchronized double[][] getVisVmag() { return visVmag; }
    public synchronized java.util.List<ParamInfo> getParamInfos() {
        java.util.List<ParamInfo> out = new java.util.ArrayList<>();
        for (Map.Entry<String, Value[][]> e : state.entrySet()) {
            Value[][] W = e.getValue();
            int r = W.length;
            int c = (r > 0 ? W[0].length : 0);
            int cnt = r * c;
            double s = 0.0;
            for (int i = 0; i < r; i++) {
                for (int j = 0; j < c; j++) {
                    double d = W[i][j].data;
                    s += d * d;
                }
            }
            double l2 = Math.sqrt(s);
            out.add(new ParamInfo(e.getKey(), r, c, cnt, l2));
        }
        return out;
    }
    public synchronized double[][] getParamMatrix(String name) {
        Value[][] W = state.get(name);
        if (W == null) return null;
        int r = W.length;
        int c = r > 0 ? W[0].length : 0;
        double[][] M = new double[r][c];
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) M[i][j] = W[i][j].data;
        }
        return M;
    }
    public synchronized Value getParamValueCell(String name, int row, int col) {
        Value[][] W = state.get(name);
        if (W == null) return null;
        if (row < 0 || row >= W.length) return null;
        if (W.length == 0) return null;
        if (col < 0 || col >= W[0].length) return null;
        return W[row][col];
    }

    private void trainAndInfer() {
        int numSteps = 1000;

        for (int step = 0; step < numSteps; step++) {
            String doc = docs.get(step % docs.size());
            int[] tokens = toTokens(doc);
            int n = Math.min(blockSize, tokens.length - 1);

            List<List<Value[]>> keys = new ArrayList<>();
            List<List<Value[]>> values = new ArrayList<>();
            for (int i = 0; i < nLayer; i++) { keys.add(new ArrayList<>()); values.add(new ArrayList<>()); }

            List<Value> losses = new ArrayList<>();
            for (int posId = 0; posId < n; posId++) {
                int tokenId = tokens[posId];
                int targetId = tokens[posId + 1];
                Value[] logits = gpt(tokenId, posId, keys, values);
                Value[] probs = softmax(logits);
                Value lossT = probs[targetId].log().neg();
                losses.add(lossT);
            }

            Value loss = avg(losses);
            loss.backward();

            double lrT = learningRate * (1.0 - (double) step / numSteps);
            for (int i = 0; i < params.size(); i++) {
                Value p = params.get(i);
                m[i] = beta1 * m[i] + (1.0 - beta1) * p.grad;
                v[i] = beta2 * v[i] + (1.0 - beta2) * p.grad * p.grad;
                double mHat = m[i] / (1.0 - Math.pow(beta1, step + 1));
                double vHat = v[i] / (1.0 - Math.pow(beta2, step + 1));
                p.data -= lrT * mHat / (Math.sqrt(vHat) + epsAdam);
                p.grad = 0.0;
            }

            System.out.printf("step %4d / %4d | loss %.4f\r", step + 1, numSteps, loss.data);
        }

        System.out.println();
        System.out.println("--- inference (new, hallucinated names) ---");
        double temperature = 0.5;
        for (int si = 0; si < 20; si++) {
            List<List<Value[]>> keys = new ArrayList<>();
            List<List<Value[]>> values = new ArrayList<>();
            for (int i = 0; i < nLayer; i++) { keys.add(new ArrayList<>()); values.add(new ArrayList<>()); }
            int tokenId = BOS;
            StringBuilder sample = new StringBuilder();
            for (int posId = 0; posId < blockSize; posId++) {
                Value[] logits = gpt(tokenId, posId, keys, values);
                Value[] scaled = new Value[logits.length];
                for (int i = 0; i < logits.length; i++) scaled[i] = logits[i].div(temperature);
                Value[] probs = softmax(scaled);
                tokenId = sampleIndex(probs);
                if (tokenId == BOS) break;
                sample.append(uchars.get(tokenId));
            }
            System.out.printf("sample %2d: %s%n", si + 1, sample.toString());
        }
    }

    private int[] toTokens(String doc) {
        int[] arr = new int[doc.length() + 2];
        int idx = 0;
        arr[idx++] = BOS;
        for (int i = 0; i < doc.length(); i++) {
            char ch = doc.charAt(i);
            Integer id = charToIdx.get(ch);
            if (id == null) throw new IllegalStateException("Unknown char: " + ch);
            arr[idx++] = id;
        }
        arr[idx] = BOS;
        return arr;
    }

    private static Value avg(List<Value> vals) {
        Value s = new Value(0.0);
        for (Value v : vals) s = s.add(v);
        return s.div(vals.size());
    }

    private static int sampleIndex(Value[] probs) {
        // sample proportional to probs[i].data
        double total = 0.0;
        for (Value v : probs) total += v.data;
        double r = RNG.nextDouble() * total;
        double c = 0.0;
        for (int i = 0; i < probs.length; i++) {
            c += probs[i].data;
            if (r <= c) return i;
        }
        return probs.length - 1;
    }

    // ------------------------------
    // Simple Swing GUI
    // ------------------------------
        static class UI {
        static void launch(microgptgui app) {
            javax.swing.SwingUtilities.invokeLater(() -> createAndShow(app));
        }

        private static final java.awt.Color TOOLBAR_BG = new java.awt.Color(0xF2, 0xF4, 0xF7);
        private static final java.awt.Color TOOLBAR_FG = new java.awt.Color(0x11, 0x18, 0x27);

        private static void styleToolbar(javax.swing.JComponent panel) {
            panel.setOpaque(true);
            panel.setBackground(TOOLBAR_BG);
            for (java.awt.Component c : panel.getComponents()) {
                if (c instanceof javax.swing.JComponent) {
                    ((javax.swing.JComponent) c).setOpaque(false);
                }
                if (c instanceof javax.swing.JLabel) {
                    ((javax.swing.JLabel) c).setForeground(TOOLBAR_FG);
                } else if (c instanceof javax.swing.AbstractButton) {
                    javax.swing.AbstractButton b = (javax.swing.AbstractButton) c;
                    b.setForeground(TOOLBAR_FG);
                    b.setFocusPainted(false);
                } else if (c instanceof javax.swing.JComboBox) {
                    ((javax.swing.JComboBox<?>) c).setForeground(TOOLBAR_FG);
                } else if (c instanceof javax.swing.JTextField) {
                    ((javax.swing.JTextField) c).setForeground(TOOLBAR_FG);
                }
            }
        }

        private static void createAndShow(microgptgui app) {
            javax.swing.JFrame f = new javax.swing.JFrame("microgpt - Forward/Backward Visualizer");
            f.setDefaultCloseOperation(javax.swing.WindowConstants.EXIT_ON_CLOSE);
            f.setSize(900, 700);

            java.awt.BorderLayout bl = new java.awt.BorderLayout();
            javax.swing.JPanel root = new javax.swing.JPanel(bl);

            javax.swing.JButton stepBtn = new javax.swing.JButton("Train Step");
            javax.swing.JToggleButton autoBtn = new javax.swing.JToggleButton("Start Auto-Train");
            javax.swing.JLabel status = new javax.swing.JLabel("Ready");

            javax.swing.JPanel top = new javax.swing.JPanel(new java.awt.FlowLayout(java.awt.FlowLayout.LEFT));
            top.add(stepBtn);
            top.add(autoBtn);
            top.add(status);
            styleToolbar(top);
            root.add(top, java.awt.BorderLayout.NORTH);

            // Center: tabs for Attention and Gradient Norms
            javax.swing.JTabbedPane tabs = new javax.swing.JTabbedPane();

            MatrixPanel matrixPanel = new MatrixPanel(app);
            tabs.addTab("Network Grid", matrixPanel);

            GradPanel gradPanel = new GradPanel(() -> app.getLastGradNorms());
            tabs.addTab("Grad Norms", gradPanel);

            ParamPanel paramPanel = new ParamPanel(app::getParamInfos);
            tabs.addTab("Parameters", paramPanel);

            SamplingPanel samplingPanel = new SamplingPanel(app);
            tabs.addTab("Sampling", samplingPanel);

            root.add(tabs, java.awt.BorderLayout.CENTER);

            stepBtn.addActionListener(e -> {
                if (app.isTrainingDone()) {
                    status.setText(String.format("Training complete at %d steps.", app.getTrainStepCount()));
                    stepBtn.setEnabled(false);
                    autoBtn.setEnabled(false);
                    return;
                }
                stepBtn.setEnabled(false);
                status.setText("Running step...");
                new Thread(() -> {
                    double loss = app.trainStep();
                    javax.swing.SwingUtilities.invokeLater(() -> {
                        status.setText(String.format("Loss: %.4f", loss));
                        matrixPanel.repaint();
                        gradPanel.refreshKeys();
                        gradPanel.repaint();
                        paramPanel.refresh();
                        boolean done = app.isTrainingDone();
                        stepBtn.setEnabled(!done);
                        autoBtn.setEnabled(!done);
                        if (done) status.setText(String.format("Training complete at %d steps.", app.getTrainStepCount()));
                    });
                }).start();
            });

            // Auto-train toggler
            final boolean[] running = new boolean[]{false};
            autoBtn.addActionListener(e -> {
                if (autoBtn.isSelected()) {
                    if (app.isTrainingDone()) {
                        autoBtn.setSelected(false);
                        status.setText(String.format("Training complete at %d steps.", app.getTrainStepCount()));
                        stepBtn.setEnabled(false);
                        autoBtn.setEnabled(false);
                        return;
                    }
                    autoBtn.setText("Stop Auto-Train");
                    running[0] = true;
                    stepBtn.setEnabled(false);
                    new Thread(() -> {
                        while (running[0] && !app.isTrainingDone()) {
                            double loss = app.trainStep();
                            javax.swing.SwingUtilities.invokeLater(() -> {
                                status.setText(String.format("Loss: %.4f", loss));
                                matrixPanel.repaint();
                                gradPanel.refreshKeys();
                                gradPanel.repaint();
                                paramPanel.refresh();
                            });
                            try { Thread.sleep(20); } catch (InterruptedException ie) { /* ignore */ }
                        }
                        running[0] = false;
                        javax.swing.SwingUtilities.invokeLater(() -> {
                            autoBtn.setSelected(false);
                            autoBtn.setText("Start Auto-Train");
                            boolean done = app.isTrainingDone();
                            stepBtn.setEnabled(!done);
                            autoBtn.setEnabled(!done);
                            if (done) status.setText(String.format("Training complete at %d steps.", app.getTrainStepCount()));
                        });
                    }, "auto-train-thread").start();
                } else {
                    autoBtn.setText("Start Auto-Train");
                    running[0] = false;
                }
            });

            f.setContentPane(root);
            f.setLocationRelativeTo(null);
            f.setVisible(true);
        }

        // Panel that renders a selected parameter matrix as a colored grid and shows current loss
        static class MatrixPanel extends javax.swing.JPanel {
            private final microgptgui app;
            private final javax.swing.JComboBox<String> selector;
            private final javax.swing.JLabel lossLabel;
            private final javax.swing.JLabel rangeLabel;
            // cached for click handling
            private int lastRows = 0, lastCols = 0, lastCw = 0, lastCh = 0, lastOx = 0, lastOy = 0, lastDrawH = 0;
            // selection + inspect dialog
            private int selRow = -1, selCol = -1;
            private javax.swing.JDialog inspectDialog;
            private javax.swing.JTextArea inspectArea;
            MatrixPanel(microgptgui app) {
                super(new java.awt.BorderLayout());
                this.app = app;
                selector = new javax.swing.JComboBox<>();
                lossLabel = new javax.swing.JLabel("Loss: -");
                rangeLabel = new javax.swing.JLabel("Range: [-, -] (±-)");
                javax.swing.JPanel top = new javax.swing.JPanel(new java.awt.FlowLayout(java.awt.FlowLayout.LEFT));
                top.add(new javax.swing.JLabel("Matrix:"));
                top.add(selector);
                top.add(lossLabel);
                top.add(rangeLabel);
                UI.styleToolbar(top);
                add(top, java.awt.BorderLayout.NORTH);
                reloadNames();
                selector.addActionListener(e -> {
                    // on param change, clear selection and close dialog
                    selRow = selCol = -1;
                    if (inspectDialog != null) { inspectDialog.dispose(); inspectDialog = null; }
                    repaint();
                });

                // Click to inspect cell children/localGrads
                addMouseListener(new java.awt.event.MouseAdapter() {
                    @Override public void mouseClicked(java.awt.event.MouseEvent e) {
                        String name = (String) selector.getSelectedItem();
                        if (name == null) return;
                        // Recompute layout like in paint
                        double[][] M = app.getParamMatrix(name);
                        if (M == null) return;
                        int rows = M.length;
                        int cols = rows > 0 ? M[0].length : 0;
                        if (rows == 0 || cols == 0) return;
                        int W = getWidth();
                        int Hh = getHeight() - 60;
                        int cw = Math.max(2, W / Math.max(1, cols));
                        int ch = Math.max(2, Hh / Math.max(1, rows));
                        int ox = 0, oy = 20;
                        int x = e.getX(), y = e.getY();
                        int j = (x - ox) / cw; // col
                        int i = (y - oy) / ch; // row
                        if (i < 0 || i >= rows || j < 0 || j >= cols) return;
                        microgptgui.Value v = app.getParamValueCell(name, i, j);
                        if (v == null) return;
                        selRow = i; selCol = j;
                        openOrUpdateInspect(name, rows, cols, i, j, v);
                        repaint();
                    }
                });

                // Arrow key navigation for selection and live update
                java.util.function.Consumer<int[]> mover = delta -> {
                    String name = (String) selector.getSelectedItem();
                    if (name == null) return;
                    double[][] M = app.getParamMatrix(name);
                    if (M == null || M.length == 0 || M[0].length == 0) return;
                    int rows = M.length, cols = M[0].length;
                    if (selRow < 0 || selCol < 0) { selRow = 0; selCol = 0; }
                    selRow = Math.max(0, Math.min(rows - 1, selRow + delta[0]));
                    selCol = Math.max(0, Math.min(cols - 1, selCol + delta[1]));
                    microgptgui.Value v = app.getParamValueCell(name, selRow, selCol);
                    if (v != null) openOrUpdateInspect(name, rows, cols, selRow, selCol, v);
                    repaint();
                };
                javax.swing.Action up = new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { mover.accept(new int[]{-1,0}); } };
                javax.swing.Action down = new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { mover.accept(new int[]{1,0}); } };
                javax.swing.Action left = new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { mover.accept(new int[]{0,-1}); } };
                javax.swing.Action right = new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { mover.accept(new int[]{0,1}); } };
                javax.swing.InputMap im = getInputMap(WHEN_IN_FOCUSED_WINDOW);
                javax.swing.ActionMap am = getActionMap();
                im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_UP, 0), "up"); am.put("up", up);
                im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_DOWN, 0), "down"); am.put("down", down);
                im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_LEFT, 0), "left"); am.put("left", left);
                im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_RIGHT, 0), "right"); am.put("right", right);
            }
            private void openOrUpdateInspect(String name, int rows, int cols, int i, int j, microgptgui.Value v) {
                if (inspectDialog == null) {
                    java.awt.Window top = javax.swing.SwingUtilities.getWindowAncestor(this);
                    inspectDialog = new javax.swing.JDialog(top, "", java.awt.Dialog.ModalityType.MODELESS);
                    inspectArea = new javax.swing.JTextArea(16, 48);
                    inspectArea.setEditable(false);
                    inspectArea.setFont(new java.awt.Font(java.awt.Font.MONOSPACED, java.awt.Font.PLAIN, 12));
                    javax.swing.JScrollPane sp = new javax.swing.JScrollPane(inspectArea);
                    inspectDialog.getContentPane().add(sp);
                    inspectDialog.pack();
                    inspectDialog.setLocationRelativeTo(this);
                    // Key bindings inside dialog too
                    javax.swing.InputMap im = inspectDialog.getRootPane().getInputMap(javax.swing.JComponent.WHEN_IN_FOCUSED_WINDOW);
                    javax.swing.ActionMap am = inspectDialog.getRootPane().getActionMap();
                    im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_UP, 0), "up");
                    im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_DOWN, 0), "down");
                    im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_LEFT, 0), "left");
                    im.put(javax.swing.KeyStroke.getKeyStroke(java.awt.event.KeyEvent.VK_RIGHT, 0), "right");
                    am.put("up", new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { moveSel(-1,0); } });
                    am.put("down", new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { moveSel(1,0); } });
                    am.put("left", new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { moveSel(0,-1); } });
                    am.put("right", new javax.swing.AbstractAction() { public void actionPerformed(java.awt.event.ActionEvent e) { moveSel(0,1); } });
                }
                inspectDialog.setTitle(String.format("%s  shape=(%d,%d)  cell=[%d,%d]", name, rows, cols, i, j));
                inspectArea.setText(buildCellInfo(name, i, j, v));
                if (!inspectDialog.isVisible()) inspectDialog.setVisible(true);
            }
            private void moveSel(int di, int dj) {
                String name = (String) selector.getSelectedItem();
                if (name == null) return;
                double[][] M = app.getParamMatrix(name);
                if (M == null || M.length == 0 || M[0].length == 0) return;
                int rows = M.length, cols = M[0].length;
                if (selRow < 0 || selCol < 0) { selRow = 0; selCol = 0; }
                selRow = Math.max(0, Math.min(rows - 1, selRow + di));
                selCol = Math.max(0, Math.min(cols - 1, selCol + dj));
                microgptgui.Value v = app.getParamValueCell(name, selRow, selCol);
                if (v != null && inspectDialog != null) {
                    inspectDialog.setTitle(String.format("%s  shape=(%d,%d)  cell=[%d,%d]", name, rows, cols, selRow, selCol));
                    inspectArea.setText(buildCellInfo(name, selRow, selCol, v));
                }
                repaint();
            }
            private String buildCellInfo(String name, int i, int j, microgptgui.Value v) {
                StringBuilder sb = new StringBuilder();
                sb.append("Param: ").append(name).append(" [").append(i).append(", ").append(j).append("]\n");
                sb.append(String.format(java.util.Locale.US, "value=%.6g, grad=%.6g\n", v.data, v.grad));
                java.util.List<microgptgui.Value> childrenList = v.children;
                java.util.List<Double> lgr = v.localGrads;
                sb.append("children: ").append(childrenList == null ? 0 : childrenList.size()).append("\n");
                if (childrenList != null) {
                    for (int idx = 0; idx < childrenList.size(); idx++) {
                        microgptgui.Value c = childrenList.get(idx);
                        double lg = (lgr != null && idx < lgr.size()) ? lgr.get(idx) : Double.NaN;
                        sb.append(String.format(java.util.Locale.US, "  [%d] child.value=%.6g  localGrad=%.6g\n", idx, c.data, lg));
                    }
                }
                return sb.toString();
            }
            void reloadNames() {
                java.util.List<ParamInfo> infos = app.getParamInfos();
                selector.removeAllItems();
                for (ParamInfo pi : infos) selector.addItem(pi.name);
                if (selector.getItemCount() > 0) selector.setSelectedIndex(0);
            }
            @Override protected void paintComponent(java.awt.Graphics g) {
                super.paintComponent(g);
                String name = (String) selector.getSelectedItem();
                lossLabel.setText(String.format("Loss: %s", Double.isNaN(app.getLastLoss()) ? "-" : String.format("%.4f", app.getLastLoss())));
                if (name == null) { drawCentered(g, "No parameters"); return; }
                double[][] M = app.getParamMatrix(name);
                if (M == null) { drawCentered(g, "No data for " + name); return; }
                int rows = M.length;
                int cols = rows > 0 ? M[0].length : 0;
                if (rows == 0 || cols == 0) { drawCentered(g, "Empty matrix"); return; }
                int W = getWidth();
                int Hh = getHeight() - 60; // leave space for header and legend
                int cw = Math.max(2, W / Math.max(1, cols));
                int ch = Math.max(2, Hh / Math.max(1, rows));
                lastRows = rows; lastCols = cols; lastCw = cw; lastCh = ch; lastOx = 0; lastOy = 20; lastDrawH = Hh;
                // find min/max and abs max for color scaling (diverging around 0)
                double minV = Double.POSITIVE_INFINITY, maxV = Double.NEGATIVE_INFINITY;
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        double v = M[i][j];
                        if (v < minV) minV = v;
                        if (v > maxV) maxV = v;
                    }
                }
                double amax = Math.max(1e-12, Math.max(Math.abs(minV), Math.abs(maxV)));
                rangeLabel.setText(String.format("Range: [%.3f, %.3f] (±%.3f)", minV, maxV, amax));
                int ox = lastOx, oy = lastOy;
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        double v = M[i][j] / amax; // -1..1
                        // smooth diverging colormap: blue (-), white (0), red (+)
                        int r = (int) (Math.max(0, v) * 255);
                        int b = (int) (Math.max(0, -v) * 255);
                        int gr = 255 - (int)(Math.abs(v) * 255 * 0.5);
                        gr = Math.max(120, Math.min(255, gr));
                        g.setColor(new java.awt.Color(r, gr, b));
                        int x = ox + j * cw, y = oy + i * ch;
                        g.fillRect(x, y, cw, ch);
                        if (cw >= 28 && ch >= 18) {
                            g.setColor(java.awt.Color.BLACK);
                            String s = String.format("%.2f", M[i][j]);
                            java.awt.FontMetrics fm = g.getFontMetrics();
                            int tx = x + (cw - fm.stringWidth(s)) / 2;
                            int ty = y + (ch + fm.getAscent()) / 2 - 2;
                            g.drawString(s, tx, ty);
                        }
                    }
                }
                g.setColor(java.awt.Color.DARK_GRAY);
                g.drawRect(ox, oy, Math.min(W - 1, cols * cw), Math.min(Hh - 1, rows * ch));

                // Draw selection highlight
                if (selRow >= 0 && selCol >= 0 && selRow < rows && selCol < cols) {
                    int sx = ox + selCol * cw;
                    int sy = oy + selRow * ch;
                    g.setColor(new java.awt.Color(255, 140, 0));
                    ((java.awt.Graphics2D)g).setStroke(new java.awt.BasicStroke(2f));
                    g.drawRect(sx, sy, cw, ch);
                    ((java.awt.Graphics2D)g).setStroke(new java.awt.BasicStroke(1f));
                }

                // Draw diverging color legend at bottom
                int legendW = Math.min(280, W - 20);
                int legendH = 12;
                int bottomMargin = 30; // leave extra room for tick labels
                int lx = 10, ly = getHeight() - legendH - bottomMargin;
                for (int i = 0; i < legendW; i++) {
                    double t = legendW <= 1 ? 0.0 : (i / (double)(legendW - 1));
                    double val = -amax + 2 * amax * t; // from -amax..+amax
                    double vv = val / amax; // -1..1
                    int rr = (int) (Math.max(0, vv) * 255);
                    int bb = (int) (Math.max(0, -vv) * 255);
                    int gg = 255 - (int)(Math.abs(vv) * 255 * 0.5);
                    gg = Math.max(120, Math.min(255, gg));
                    g.setColor(new java.awt.Color(rr, gg, bb));
                    g.drawLine(lx + i, ly, lx + i, ly + legendH);
                }
                g.setColor(java.awt.Color.DARK_GRAY);
                g.drawRect(lx, ly, legendW, legendH);
                // ticks: -amax, 0, +amax
                int[] tickX = new int[]{lx, lx + legendW / 2, lx + legendW};
                double[] tickV = new double[]{-amax, 0.0, amax};
                java.awt.FontMetrics fm = g.getFontMetrics();
                for (int k = 0; k < tickX.length; k++) {
                    int tx = tickX[k];
                    g.drawLine(tx, ly + legendH, tx, ly + legendH + 4);
                    String lab = String.format("%.3f", tickV[k]);
                    int sw = fm.stringWidth(lab);
                    g.drawString(lab, tx - sw / 2, ly + legendH + fm.getAscent() + 4);
                }
                g.drawString("Legend", lx, ly - 2);
            }
            private void drawCentered(java.awt.Graphics g, String msg) {
                java.awt.FontMetrics fm = g.getFontMetrics();
                int x = (getWidth() - fm.stringWidth(msg)) / 2;
                int y = (getHeight() + fm.getAscent()) / 2;
                g.drawString(msg, Math.max(5, x), Math.max(15, y));
            }
        }

        // Panel that renders gradient norms as bars
        static class GradPanel extends javax.swing.JPanel {
            interface Provider { java.util.Map<String, Double> get(); }
            private final Provider provider;
            private java.util.List<String> keys = new java.util.ArrayList<>();
            GradPanel(Provider p) { this.provider = p; refreshKeys(); }
            void refreshKeys() {
                java.util.Map<String, Double> m = provider.get();
                keys = new java.util.ArrayList<>(m.keySet());
            }
            @Override protected void paintComponent(java.awt.Graphics g) {
                super.paintComponent(g);
                java.util.Map<String, Double> m = provider.get();
                if (m == null || m.isEmpty()) {
                    drawCentered(g, "No gradients yet. Click 'Train Step'.");
                    return;
                }
                int W = getWidth();
                int Hh = getHeight();
                int n = keys.size();
                double max = 1e-12;
                for (String k : keys) max = Math.max(max, Math.abs(m.getOrDefault(k, 0.0)));
                int barH = Math.max(12, Hh / Math.max(1, n));
                int y = 5;
                for (String k : keys) {
                    double v = Math.abs(m.getOrDefault(k, 0.0));
                    int w = (int) (W * (v / max));
                    g.setColor(new java.awt.Color(70, 130, 180));
                    g.fillRect(5, y, Math.max(1, w), barH - 6);
                    g.setColor(java.awt.Color.BLACK);
                    String label = String.format("%s (%.3g)", k, v);
                    g.drawString(label, 10, y + barH - 8);
                    y += barH;
                }
            }
            private void drawCentered(java.awt.Graphics g, String msg) {
                java.awt.FontMetrics fm = g.getFontMetrics();
                int x = (getWidth() - fm.stringWidth(msg)) / 2;
                int y = (getHeight() + fm.getAscent()) / 2;
                g.drawString(msg, Math.max(5, x), Math.max(15, y));
            }
        }

        // Panel to list parameter tensors and basic stats
        static class ParamPanel extends javax.swing.JPanel {
            interface Provider { java.util.List<ParamInfo> get(); }
            private final Provider provider;
            private final javax.swing.JTable table;
            private final javax.swing.table.DefaultTableModel model;
            ParamPanel(Provider p) {
                super(new java.awt.BorderLayout());
                this.provider = p;
                String[] cols = {"Name", "Rows", "Cols", "Count", "L2 Norm"};
                model = new javax.swing.table.DefaultTableModel(cols, 0) {
                    @Override public boolean isCellEditable(int r, int c) { return false; }
                };
                table = new javax.swing.JTable(model);
                table.setAutoCreateRowSorter(true);
                add(new javax.swing.JScrollPane(table), java.awt.BorderLayout.CENTER);
                refresh();
            }
            void refresh() {
                java.util.List<ParamInfo> infos = provider.get();
                model.setRowCount(0);
                for (ParamInfo pi : infos) {
                    model.addRow(new Object[]{pi.name, pi.rows, pi.cols, pi.count, String.format("%.5g", pi.l2)});
                }
            }
        }

        // Panel to run step-by-step sampling (forward-only) and show how names are produced.
        static class SamplingPanel extends javax.swing.JPanel {
            private final microgptgui app;
            private javax.swing.JTextField tempField;
            private javax.swing.JButton newBtn, stepBtn, autoBtn, stopBtn;
            private javax.swing.JLabel outLabel, stateLabel;
            private javax.swing.JComboBox<String> layerSel, headSel;
            private javax.swing.JCheckBox labelsChk;
            private final VizPanel vizPanel;

            // Inference state
            private java.util.List<java.util.List<Value[]>> keys;
            private java.util.List<java.util.List<Value[]>> values;
            private int posId;
            private int tokenId;
            private StringBuilder sample;
            private volatile boolean auto;

            SamplingPanel(microgptgui app) {
                super(new java.awt.BorderLayout());
                this.app = app;

                javax.swing.JPanel controls = new javax.swing.JPanel(new java.awt.FlowLayout(java.awt.FlowLayout.LEFT));
                controls.add(new javax.swing.JLabel("Temperature:"));
                tempField = new javax.swing.JTextField("0.5", 5);
                controls.add(tempField);
                newBtn = new javax.swing.JButton("Start New");
                stepBtn = new javax.swing.JButton("Step");
                autoBtn = new javax.swing.JButton("Auto Play");
                stopBtn = new javax.swing.JButton("Stop");
                stepBtn.setEnabled(false);
                autoBtn.setEnabled(false);
                stopBtn.setEnabled(false);
                controls.add(newBtn);
                controls.add(stepBtn);
                controls.add(autoBtn);
                controls.add(stopBtn);
                // Layer/head selectors and labels toggle
                controls.add(new javax.swing.JLabel("Layer:"));
                layerSel = new javax.swing.JComboBox<>();
                for (int i = 0; i < app.nLayer; i++) layerSel.addItem("Layer " + i);
                layerSel.setSelectedIndex(0);
                controls.add(layerSel);
                controls.add(new javax.swing.JLabel("Head:"));
                headSel = new javax.swing.JComboBox<>();
                headSel.addItem("All Heads");
                for (int i = 0; i < app.nHead; i++) headSel.addItem("Head " + i);
                headSel.setSelectedIndex(0);
                controls.add(headSel);
                labelsChk = new javax.swing.JCheckBox("Labels", false);
                controls.add(labelsChk);
                UI.styleToolbar(controls);
                add(controls, java.awt.BorderLayout.NORTH);

                javax.swing.JPanel center = new javax.swing.JPanel(new java.awt.BorderLayout());
                vizPanel = new VizPanel();
                center.add(vizPanel, java.awt.BorderLayout.CENTER);
                outLabel = new javax.swing.JLabel("Output: ");
                stateLabel = new javax.swing.JLabel("State: idle");
                javax.swing.JPanel bottom = new javax.swing.JPanel(new java.awt.GridLayout(2,1));
                bottom.add(outLabel);
                bottom.add(stateLabel);
                center.add(bottom, java.awt.BorderLayout.SOUTH);
                add(center, java.awt.BorderLayout.CENTER);

                newBtn.addActionListener(e -> startNew());
                stepBtn.addActionListener(e -> runOneStep());
                autoBtn.addActionListener(e -> startAuto());
                stopBtn.addActionListener(e -> stopAuto());
                java.awt.event.ActionListener repaintViz = e -> vizPanel.repaint();
                layerSel.addActionListener(repaintViz);
                headSel.addActionListener(repaintViz);
                labelsChk.addActionListener(repaintViz);
            }

            private double parseTemp() {
                try { return Math.max(0.05, Double.parseDouble(tempField.getText())); }
                catch (Exception ex) { return 0.5; }
            }

            private void startNew() {
                stopAuto();
                // init inference state
                keys = new java.util.ArrayList<>();
                values = new java.util.ArrayList<>();
                for (int i = 0; i < app.nLayer; i++) { keys.add(new java.util.ArrayList<>()); values.add(new java.util.ArrayList<>()); }
                tokenId = app.BOS;
                posId = 0;
                sample = new StringBuilder();
                outLabel.setText("Output: ");
                stateLabel.setText("State: running (step 0)");
                stepBtn.setEnabled(true);
                autoBtn.setEnabled(true);
                stopBtn.setEnabled(false);
            }

            private void runOneStep() {
                if (keys == null) return;
                final double temp = parseTemp();
                stepBtn.setEnabled(false);
                autoBtn.setEnabled(false);
                new Thread(() -> {
                    boolean done = doStep(temp);
                    javax.swing.SwingUtilities.invokeLater(() -> {
                        stepBtn.setEnabled(!done);
                        autoBtn.setEnabled(!done);
                        stopBtn.setEnabled(auto);
                    });
                }, "sample-step").start();
            }

            private boolean doStep(double temperature) {
                // capture input at this step for visualization
                int stepInToken = tokenId;
                int stepInPos = posId;
                // forward one position
                Value[] logits = app.gpt(stepInToken, stepInPos, keys, values);
                Value[] scaled = new Value[logits.length];
                for (int i = 0; i < logits.length; i++) scaled[i] = logits[i].div(temperature);
                Value[] probs = softmax(scaled);
                int nextId = sampleIndex(probs);
                boolean done = false;
                if (nextId == app.BOS || posId + 1 >= app.blockSize) {
                    done = true;
                } else {
                    sample.append(app.uchars.get(nextId));
                }
                tokenId = nextId;
                posId++;
                javax.swing.SwingUtilities.invokeLater(() -> {
                    outLabel.setText("Output: " + sample.toString());
                    stateLabel.setText(String.format("State: step %d, last token id=%d", posId, tokenId));
                    vizPanel.showStep(stepInToken, stepInPos);
                });
                return done;
            }

            private void startAuto() {
                if (keys == null) return;
                auto = true;
                stepBtn.setEnabled(false);
                autoBtn.setEnabled(false);
                stopBtn.setEnabled(true);
                final double temp = parseTemp();
                new Thread(() -> {
                    boolean done = false;
                    while (auto && !done) {
                        done = doStep(temp);
                        try { Thread.sleep(60); } catch (InterruptedException ignored) {}
                    }
                    auto = false;
                    javax.swing.SwingUtilities.invokeLater(() -> {
                        stepBtn.setEnabled(false);
                        autoBtn.setEnabled(false);
                        stopBtn.setEnabled(false);
                    });
                }, "sample-auto").start();
            }

            private void stopAuto() { auto = false; }

            // Visualization panel: animates token flow and KV/attention per step
            class VizPanel extends javax.swing.JPanel {
                private int showToken = -1;
                private int showPos = -1;
                private double anim = 0.0; // 0..1 progress
                private javax.swing.Timer timer;
                VizPanel() { setPreferredSize(new java.awt.Dimension(800, 360)); }
                void showStep(int token, int pos) {
                    this.showToken = token;
                    this.showPos = pos;
                    this.anim = 0.0;
                    if (timer != null && timer.isRunning()) timer.stop();
                    timer = new javax.swing.Timer(18, e -> {
                        anim += 0.05; // ~360ms total
                        if (anim >= 1.0) { anim = 1.0; timer.stop(); }
                        repaint();
                    });
                    timer.start();
                    repaint();
                }
                @Override protected void paintComponent(java.awt.Graphics g) {
                    super.paintComponent(g);
                    int W = getWidth();
                    int H = getHeight();
                    // Layout regions
                    int left = 16;
                    int right = W - 16;
                    int top = 8;
                    int midY = top + (int)(H * 0.40);
                    int kvTop = midY + 40;
                    int kvH = H - kvTop - 10;
                    // Titles
                    g.setColor(java.awt.Color.DARK_GRAY);
                    g.drawString("Token Flow", left, top + 14);
                    g.drawString("KV Cache / Attention (Layer 0)", left, kvTop - 8);

                    // Network nodes
                    int nNodes = 5; // Emb, QKV, Heads, MLP, LMHead
                    int[] nx = new int[nNodes];
                    int[] ny = new int[nNodes];
                    String[] labels = new String[]{"Embed+Pos", "Q/K/V", "Heads", "MLP", "LM Head"};
                    for (int i = 0; i < nNodes; i++) {
                        nx[i] = left + (i * (right - left - 40)) / (nNodes - 1) + 20;
                        ny[i] = midY;
                    }
                    // Draw edges
                    g.setColor(new java.awt.Color(200, 200, 200));
                    for (int i = 0; i < nNodes - 1; i++) g.drawLine(nx[i], ny[i], nx[i+1], ny[i+1]);
                    // Draw nodes
                    java.awt.Color nodeCol = new java.awt.Color(235, 235, 235);
                    g.setColor(nodeCol);
                    int boxW = 90, boxH = 28;
                    for (int i = 0; i < nNodes; i++) {
                        g.fillRoundRect(nx[i]-boxW/2, ny[i]-boxH/2, boxW, boxH, 8, 8);
                        g.setColor(java.awt.Color.GRAY);
                        g.drawRoundRect(nx[i]-boxW/2, ny[i]-boxH/2, boxW, boxH, 8, 8);
                        g.setColor(java.awt.Color.BLACK);
                        drawCentered(g, labels[i], nx[i], ny[i] + 5);
                    }
                    // Animate token marker through pipeline
                    if (showPos >= 0) {
                        int seg = (int)Math.floor(anim * (nNodes - 1));
                        seg = Math.max(0, Math.min(nNodes - 2, seg));
                        double t = (anim * (nNodes - 1)) - seg;
                        int sx = (int)Math.round(nx[seg] + (nx[seg+1] - nx[seg]) * t);
                        int sy = (int)Math.round(ny[seg] + (ny[seg+1] - ny[seg]) * t);
                        g.setColor(new java.awt.Color(255, 140, 0));
                        g.fillOval(sx - 7, sy - 7, 14, 14);
                        g.setColor(java.awt.Color.BLACK);
                        String tokStr = (showToken == app.BOS ? "<BOS>" : String.valueOf(app.uchars.get(showToken)));
                        drawCentered(g, tokStr, sx, sy - 12);
                    }

                    // KV cache grid for selected layer, colored by attention per head
                    int layer = Math.max(0, layerSel.getSelectedIndex());
                    int heads = app.nHead;
                    int T = (keys == null || keys.isEmpty()) ? 0 : keys.get(layer).size();
                    if (T > 0) {
                        double[][][] A = app.getVisLastAttn();
                        double[][] Qm = app.getVisQmag(), Km = app.getVisKmag(), Vm = app.getVisVmag();
                        int cellW = Math.max(6, (right - left - 80) / Math.max(1, T));
                        int cellH = Math.max(10, kvH / Math.max(1, heads));
                        for (int h = 0; h < heads; h++) {
                            boolean highlight = (headSel.getSelectedIndex() - 1) == h;
                            for (int t = 0; t < T; t++) {
                                double wgt = 0.0;
                                if (A != null && layer < A.length && A[layer] != null && h < A[layer].length && A[layer][h] != null && t < A[layer][h].length) {
                                    wgt = A[layer][h][t];
                                }
                                // map 0..1 to light->dark orange
                                int base = 220 - (int)Math.round(160 * Math.min(1.0, Math.max(0.0, wgt)));
                                int r = 255;
                                int gcol = Math.max(80, base);
                                int b = 60;
                                java.awt.Color c = new java.awt.Color(r, gcol, b);
                                if (highlight) c = c.darker();
                                g.setColor(c);
                                int x = left + 40 + t * cellW;
                                int y = kvTop + h * cellH;
                                g.fillRect(x, y, cellW - 2, cellH - 3);
                                // Numeric attention labels
                                if (labelsChk.isSelected() && cellW >= 26 && cellH >= 16) {
                                    g.setColor(java.awt.Color.BLACK);
                                    String s = String.format("%.2f", wgt);
                                    java.awt.FontMetrics fm2 = g.getFontMetrics();
                                    int tx = x + (cellW - fm2.stringWidth(s)) / 2;
                                    int ty = y + (cellH + fm2.getAscent()) / 2 - 3;
                                    g.drawString(s, tx, ty);
                                }
                                // outline newest cache cell
                                if (t == T - 1) {
                                    g.setColor(java.awt.Color.DARK_GRAY);
                                    g.drawRect(x, y, cellW - 2, cellH - 3);
                                }
                            }
                            g.setColor(java.awt.Color.BLACK);
                            int labelY = kvTop + h * cellH + Math.min(cellH - 4, 14);
                            g.drawString("Head " + h, left, labelY);
                            // Q/K/V magnitude bars per head
                            double qv = (Qm != null && layer < Qm.length && h < Qm[layer].length) ? Qm[layer][h] : 0.0;
                            double kvv = (Km != null && layer < Km.length && h < Km[layer].length) ? Km[layer][h] : 0.0;
                            double vv = (Vm != null && layer < Vm.length && h < Vm[layer].length) ? Vm[layer][h] : 0.0;
                            // Find per-layer max for scaling
                            double maxMag = 1e-9;
                            if (Qm != null && layer < Qm.length) for (int hh = 0; hh < heads; hh++) maxMag = Math.max(maxMag, Qm[layer][hh]);
                            if (Km != null && layer < Km.length) for (int hh = 0; hh < heads; hh++) maxMag = Math.max(maxMag, Km[layer][hh]);
                            if (Vm != null && layer < Vm.length) for (int hh = 0; hh < heads; hh++) maxMag = Math.max(maxMag, Vm[layer][hh]);
                            int bx = left + 70;
                            int by = kvTop + h * cellH + 4;
                            int bw = Math.max(30, Math.min(120, (right - left) / 6));
                            int bh = 4;
                            g.setColor(new java.awt.Color(70, 130, 180)); // Q blue
                            g.fillRect(bx, by, (int)Math.round(bw * (qv / maxMag)), bh);
                            g.setColor(new java.awt.Color(60, 170, 90)); // K green
                            g.fillRect(bx, by + bh + 2, (int)Math.round(bw * (kvv / maxMag)), bh);
                            g.setColor(new java.awt.Color(150, 60, 160)); // V purple
                            g.fillRect(bx, by + 2*(bh + 2), (int)Math.round(bw * (vv / maxMag)), bh);
                        }
                        // Axis label
                        g.setColor(java.awt.Color.DARK_GRAY);
                        g.drawString("time →", left + 40 + Math.max(4, cellW * Math.max(0, T-5)), kvTop + heads * cellH + 12);
                        // Animate separate K and V icons from Q/K/V node to newest cache column
                        int qkvx = left + (1 * (right - left - 40)) / (5 - 1) + 20; // nx[1]
                        int qkvy = midY;
                        int newestX = left + 40 + (T - 1) * cellW + (cellW / 2);
                        int topY = kvTop - 10;
                        // progress only when anim is in segment [1,2]
                        double segPos = anim * (5 - 1);
                        double kvp = Math.max(0.0, Math.min(1.0, segPos - 1.0));
                        int kx = (int)Math.round(qkvx + (newestX - qkvx) * kvp);
                        int ky = (int)Math.round(qkvy + (topY - qkvy) * kvp);
                        int vx = kx;
                        int vy = ky + 10;
                        // K icon
                        g.setColor(new java.awt.Color(60, 170, 90));
                        g.fillRect(kx - 5, ky - 5, 10, 10);
                        g.setColor(java.awt.Color.BLACK);
                        g.drawString("K", kx - 3, ky - 7);
                        // V icon
                        g.setColor(new java.awt.Color(150, 60, 160));
                        g.fillRect(vx - 5, vy - 5, 10, 10);
                        g.setColor(java.awt.Color.BLACK);
                        g.drawString("V", vx - 3, vy - 7);
                    } else {
                        g.setColor(java.awt.Color.GRAY);
                        g.drawString("KV cache empty. Click Start New, then Step.", left, kvTop + 16);
                    }
                }
                private void drawCentered(java.awt.Graphics g, String s, int cx, int cy) {
                    java.awt.FontMetrics fm = g.getFontMetrics();
                    g.drawString(s, cx - fm.stringWidth(s) / 2, cy);
                }
            }
        }
    }
}
