import * as ort from "onnxruntime-web/wasm";
import { Tokenizer } from "@huggingface/tokenizers";
import { evidence } from "./evidence";
import { missing, rank, type Cutoffs, type Result } from "./pipeline";
import { context, informative, inputProblem, units, type Unit } from "./text";

export type Bytes = (name: string) => Promise<Uint8Array>;
const MAX_CHECK = 2048;
const MAX_VISIT = 8192;
const BATCH = 4;
const sigmoid = (x: number) => 1 - missing(x);
const int64 = (xs: number[], dims: number[]) => new ort.Tensor("int64", BigInt64Array.from(xs, BigInt), dims);

export class Engine {
  private constructor(
    private tok: Tokenizer,
    private finder: ort.InferenceSession,
    private checker: ort.InferenceSession,
    private cut: Cutoffs & { evidence?: number; entail: number; cls: number; sep: number; pad: number },
  ) {}

  static async create(bytes: Bytes): Promise<Engine> {
    const json = async (n: string) => JSON.parse(new TextDecoder().decode(await bytes(n)));
    const [tj, tc, cut] = await Promise.all([json("tokenizer.json"), json("tokenizer_config.json"), json("cutoffs.json")]);
    const open = async (n: string) => ort.InferenceSession.create(await bytes(n), { executionProviders: ["wasm"] });
    // One at a time: compiling both at once doubles peak memory, which phones do not have.
    const finder = await open("finder.onnx");
    const checker = await open("checker.onnx");
    return new Engine(new Tokenizer(tj, tc), finder, checker, cut);
  }

  ids(text: string): number[] {
    return this.tok.encode(text, { add_special_tokens: false }).ids;
  }

  async find(us: Unit[]): Promise<[number, number][]> {
    const { cls, sep } = this.cut;
    const ids = [cls];
    const owner = [-1];
    us.forEach((u, i) => {
      for (const t of this.ids(`${u.speaker}: ${u.text}\n`)) {
        ids.push(t);
        owner.push(i);
      }
    });
    ids.push(sep);
    owner.push(-1);
    const n = ids.length;
    if (n > MAX_VISIT) throw new Error("That visit is too long to check. Try a shorter section.");
    const mask = new Uint8Array(us.length * n);
    owner.forEach((line, t) => line >= 0 && (mask[line * n + t] = 1));
    const out = await this.finder.run({
      input_ids: int64(ids, [1, n]),
      attention_mask: int64(ids.map(() => 1), [1, n]),
      line_mask: new ort.Tensor("bool", mask, [us.length, n]),
    });
    const d = out.logits.data as Float32Array;
    return us.map((_, i) => [sigmoid(d[2 * i]), sigmoid(d[2 * i + 1])]);
  }

  /** Log-odds that the note records each line. */
  async verify(note: string, lines: string[], tick: (done: number) => void): Promise<number[]> {
    const { cls, sep, pad, entail } = this.cut;
    const whole = this.cut.evidence ? null : this.ids(note);
    const rows = lines.map((l) => [cls, ...(whole ?? this.ids(evidence(note, l, this.cut.evidence!))), sep, ...this.ids(l), sep]);
    if (Math.max(...rows.map((r) => r.length)) > MAX_CHECK) throw new Error("That note is too long to check. Try a shorter section.");
    const z: number[] = [];
    for (let i = 0; i < rows.length; i += BATCH) {
      const b = rows.slice(i, i + BATCH);
      const n = Math.max(...b.map((r) => r.length));
      const out = await this.checker.run({
        input_ids: int64(b.flatMap((r) => [...r, ...Array(n - r.length).fill(pad)]), [b.length, n]),
        attention_mask: int64(b.flatMap((r) => Array.from({ length: n }, (_, k) => +(k < r.length))), [b.length, n]),
      });
      const d = out.logits.data as Float32Array;
      const w = d.length / b.length;
      b.forEach((_, r) => {
        const row = Array.from(d.subarray(r * w, (r + 1) * w));
        const rest = row.filter((_, k) => k !== entail);
        const top = Math.max(...rest);
        z.push(row[entail] - top - Math.log(rest.reduce((s, x) => s + Math.exp(x - top), 0)));
      });
      tick(z.length);
    }
    return z;
  }

  async check(transcript: string, note: string, tick: (done: number, of: number) => void = () => {}): Promise<Result> {
    const problem = inputProblem(transcript, note);
    if (problem) throw new Error(problem);
    const us = units(transcript);
    const can = informative(us);
    const s = await this.find(us);
    const lines = can.sort((a, b) => s[b][0] - s[a][0] || a - b).slice(0, this.cut.top_k);
    const z = await this.verify(note, lines.map((i) => context(us, i)), (d) => tick(d, lines.length));
    return { omissions: rank(lines, lines.map((i) => s[i][0]), lines.map((i) => s[i][1]), z, this.cut), lines_checked: lines.length };
  }
}
