import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

// Port of microgpt.py to a single-file Java program with no dependencies.
// Contains a create() factory and a main() entry so it can run with just the JRE.
public class microgptcli {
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
    private final double learningRate = 0.05; // python version 0.01
    private final double beta1 = 0.85;
    private final double beta2 = 0.99;
    private final double epsAdam = 1e-8;
    private double[] m; // first moment
    private double[] v; // second moment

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
    public static microgptcli create() throws IOException {
        microgptcli app = new microgptcli();
        app.ensureInputTXT();
        app.loadDocs();
        app.initVocab();
        app.initModel();
        return app;
    }

    // Entry point: trains and runs inference
    public static void main(String[] args) throws Exception {
        microgptcli app = create();
        app.trainAndInfer();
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
            for (int h = 0; h < nHead; h++) {
                int hs = h * headDim;
                Value[] qh = Arrays.copyOfRange(q, hs, hs + headDim);
                // Collect k_h and v_h up to current time
                List<Value[]> khList = keys.get(li);
                List<Value[]> vhList = values.get(li);
                Value[] attnLogits = new Value[khList.size()];
                for (int t = 0; t < khList.size(); t++) {
                    Value[] kth = Arrays.copyOfRange(khList.get(t), hs, hs + headDim);
                    Value acc = new Value(0.0);
                    for (int j = 0; j < headDim; j++) acc = acc.add(qh[j].mul(kth[j]));
                    attnLogits[t] = acc.div(Math.sqrt(headDim));
                }
                Value[] attnWeights = softmax(attnLogits);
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
}

