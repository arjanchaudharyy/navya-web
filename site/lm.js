// Nepali token n-gram language model + CTC prefix beam search.
// The LM is a pruned 4-gram over the model's own sentencepiece pieces, packed by lm/pack_lm.py:
//   "NLM1", u32 order, then per order n: u32 count, u16 keys[count*n] (sorted), i16 prob (log10*1000),
//   i16 backoff (log10*1000, only for n < order).
// The beam search mirrors lm/beam.py so the browser and Python give the same transcripts.

const LN10 = Math.LN10;

export class NgramLM {
  constructor(buf) {
    const dv = new DataView(buf);
    if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== "NLM1") throw new Error("bad LM file");
    this.order = dv.getUint32(4, true);
    this.tables = [null];
    let o = 8;
    for (let n = 1; n <= this.order; n++) {
      const count = dv.getUint32(o, true); o += 4;
      const keys = new Uint16Array(buf.slice(o, o + count * n * 2)); o += count * n * 2;
      const prob = new Int16Array(buf.slice(o, o + count * 2)); o += count * 2;
      let bo = null;
      if (n < this.order) { bo = new Int16Array(buf.slice(o, o + count * 2)); o += count * 2; }
      this.tables.push({ n, count, keys, prob, bo });
    }
    this.unk = this.find([60000]);
  }

  static async load(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`LM ${r.status}`);
    return new NgramLM(await r.arrayBuffer());
  }

  // index of the n-gram `g` (array of token ids) in its table, or -1
  find(g) {
    const t = this.tables[g.length];
    if (!t) return -1;
    const { keys, n } = t;
    let lo = 0, hi = t.count - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1, b = mid * n;
      let c = 0;
      for (let i = 0; i < n; i++) { const d = keys[b + i] - g[i]; if (d) { c = d; break; } }
      if (c === 0) return mid;
      if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
  }

  // natural-log P(w | ctx) with ARPA backoff; ctx is the last (order-1) tokens at most
  score(ctx, w) {
    let total = 0;
    for (let k = Math.min(ctx.length, this.order - 1); k >= 0; k--) {
      const c = ctx.slice(ctx.length - k);
      const i = this.find([...c, w]);
      if (i >= 0) return (total + this.tables[k + 1].prob[i] / 1000) * LN10;
      if (k > 0) { const j = this.find(c); if (j >= 0) total += this.tables[k].bo[j] / 1000; }
    }
    return (total + (this.unk >= 0 ? this.tables[1].prob[this.unk] / 1000 : -10)) * LN10;
  }
}

function lse(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// logprobs: flat Float32Array [frames * V] of log-softmax outputs; returns token ids of the best path
export function beamCtc(logprobs, frames, V, blank, lm, { alpha = 0.5, beta = 0.5, beam = 8, topK = 12 } = {}) {
  const ctxLen = lm ? lm.order - 1 : 0;
  // beam entry: { ids, pb, pnb, lm, ctx }
  let beams = new Map([["", { ids: [], pb: 0, pnb: -Infinity, lm: 0, ctx: [] }]]);
  const top = new Int32Array(topK);
  for (let t = 0; t < frames; t++) {
    const o = t * V;
    // top-K tokens of this frame
    const vals = new Float32Array(topK).fill(-Infinity);
    for (let v = 0; v < V; v++) {
      const x = logprobs[o + v];
      if (x > vals[topK - 1]) {
        let j = topK - 1;
        while (j > 0 && vals[j - 1] < x) { vals[j] = vals[j - 1]; top[j] = top[j - 1]; j--; }
        vals[j] = x; top[j] = v;
      }
    }
    const pBlank = logprobs[o + blank];
    const next = new Map();
    const get = (key, ids, lmS, ctx) => {
      let e = next.get(key);
      if (!e) { e = { ids, pb: -Infinity, pnb: -Infinity, lm: lmS, ctx }; next.set(key, e); }
      return e;
    };
    for (const [key, b] of beams) {
      const tot = lse(b.pb, b.pnb);
      const same = get(key, b.ids, b.lm, b.ctx);
      same.pb = lse(same.pb, tot + pBlank);
      for (let k = 0; k < topK; k++) {
        const c = top[k];
        if (c === blank) continue;
        const pc = logprobs[o + c];
        const last = b.ids.length ? b.ids[b.ids.length - 1] : -1;
        let add;
        if (last === c) {
          const e = get(key, b.ids, b.lm, b.ctx);
          e.pnb = lse(e.pnb, b.pnb + pc);
          add = b.pb + pc;
        } else add = tot + pc;
        const nk = key + "," + c;
        let e = next.get(nk);
        if (!e) {
          let lmS = b.lm, ctx = b.ctx;
          if (lm && alpha > 0) {
            lmS = b.lm + alpha * lm.score(b.ctx, c) + beta;
            ctx = b.ctx.length >= ctxLen ? [...b.ctx.slice(b.ctx.length - ctxLen + 1), c] : [...b.ctx, c];
          } else lmS = b.lm + beta;
          e = get(nk, [...b.ids, c], lmS, ctx);
        }
        e.pnb = lse(e.pnb, add);
      }
    }
    const arr = [...next.entries()];
    arr.sort((x, y) => (lse(y[1].pb, y[1].pnb) + y[1].lm) - (lse(x[1].pb, x[1].pnb) + x[1].lm));
    beams = new Map(arr.slice(0, beam));
  }
  let best = null, bestS = -Infinity;
  for (const b of beams.values()) { const s = lse(b.pb, b.pnb) + b.lm; if (s > bestS) { bestS = s; best = b; } }
  return best ? best.ids : [];
}
