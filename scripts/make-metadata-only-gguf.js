// Derive a single-file, metadata-only GGUF from the official Qwen4-35B-A3B Q4_K_M shard 1.
// Purpose: shard 1 of the official split GGUF carries 0 tensors and only tokenizer/hparam metadata,
// so a stock load fails at split handling before it ever reaches the vocabulary. Dropping the three
// `split.*` keys yields a valid single-file GGUF whose load path reaches `llama_vocab::load`,
// which is where llamafile 0.10.7 rejects `tokenizer.ggml.pre = "qwen4"`.
//
// Requires Bun. Usage:  bun scripts/make-metadata-only-gguf.js
const src = 'C:/workspace/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf';
const dst = 'C:/workspace/models/Qwen4-35B-A3B-metadata-only.gguf';

const TYPES = { 0: 'u8', 1: 'i8', 2: 'u16', 3: 'i16', 4: 'u32', 5: 'i32', 6: 'f32', 7: 'bool', 8: 'str', 9: 'arr', 10: 'u64', 11: 'i64', 12: 'f64' };

function makeReader(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let off = 0;
  const guard = (n) => { if (off + n > buf.length) throw new Error(`truncated at ${off} (+${n}) of ${buf.length}`); };
  const r = {
    get pos() { return off; },
    set pos(v) { off = v; },
    u8() { guard(1); const v = dv.getUint8(off); off += 1; return v; },
    i8() { guard(1); const v = dv.getInt8(off); off += 1; return v; },
    u16() { guard(2); const v = dv.getUint16(off, true); off += 2; return v; },
    i16() { guard(2); const v = dv.getInt16(off, true); off += 2; return v; },
    u32() { guard(4); const v = dv.getUint32(off, true); off += 4; return v; },
    i32() { guard(4); const v = dv.getInt32(off, true); off += 4; return v; },
    u64() { guard(8); const v = dv.getBigUint64(off, true); off += 8; return Number(v); },
    i64() { guard(8); const v = dv.getBigInt64(off, true); off += 8; return Number(v); },
    f32() { guard(4); const v = dv.getFloat32(off, true); off += 4; return v; },
    f64() { guard(8); const v = dv.getFloat64(off, true); off += 8; return v; },
    str() { const n = r.u64(); guard(n); const s = new TextDecoder().decode(buf.subarray(off, off + n)); off += n; return s; },
  };
  return r;
}

// Reads one GGUF value; arrays are walked fully (to stay in sync) but only the head is kept.
function readValue(r, type, depth = 0) {
  switch (type) {
    case 0: return r.u8();
    case 1: return r.i8();
    case 2: return r.u16();
    case 3: return r.i16();
    case 4: return r.u32();
    case 5: return r.i32();
    case 6: return r.f32();
    case 7: return r.u8() !== 0;
    case 8: return r.str();
    case 10: return r.u64();
    case 11: return r.i64();
    case 12: return r.f64();
    case 9: {
      const et = r.u32();
      const n = r.u64();
      const head = [];
      for (let i = 0; i < n; i++) {
        const v = readValue(r, et, depth + 1);
        if (i < 3) head.push(v);
      }
      return { arr: TYPES[et], n, head };
    }
    default: throw new Error('unknown gguf type ' + type);
  }
}

const buf = new Uint8Array(await Bun.file(src).arrayBuffer());
if (new TextDecoder().decode(buf.subarray(0, 4)) !== 'GGUF') throw new Error('not a GGUF file');
const r = makeReader(buf);
r.pos = 4;
const version = r.u32();
const nTensors = r.u64();
const nKV = r.u64();
if (nTensors !== 0) throw new Error(`expected a metadata-only shard, found ${nTensors} tensors`);

const kvs = [];
for (let i = 0; i < nKV; i++) {
  const start = r.pos;
  const key = r.str();
  const type = r.u32();
  readValue(r, type);
  kvs.push({ key, bytes: buf.subarray(start, r.pos) });
}
const kept = kvs.filter((k) => !k.key.startsWith('split.'));
console.log(`kv ${kvs.length} -> ${kept.length} (dropped: ${kvs.filter((k) => k.key.startsWith('split.')).map((k) => k.key).join(', ')})`);

const enc = new TextEncoder();
const head = new Uint8Array(24);
head.set(enc.encode('GGUF'), 0);
new DataView(head.buffer).setUint32(4, version, true);
new DataView(head.buffer).setBigUint64(8, BigInt(nTensors), true);
new DataView(head.buffer).setBigUint64(16, BigInt(kept.length), true);

const out = new Uint8Array(head.length + kept.reduce((s, k) => s + k.bytes.length, 0));
out.set(head, 0);
let o = head.length;
for (const k of kept) { out.set(k.bytes, o); o += k.bytes.length; }
await Bun.write(dst, out);
console.log(`wrote ${dst} (${out.length} bytes)`);

// round-trip check
const v = new Uint8Array(await Bun.file(dst).arrayBuffer());
const r2 = makeReader(v);
r2.pos = 4;
const ver2 = r2.u32();
const nt2 = r2.u64();
const nkv2 = r2.u64();
const kv2 = {};
for (let i = 0; i < nkv2; i++) { const k = r2.str(); const t = r2.u32(); kv2[k] = readValue(r2, t); }
console.log(`verify: v${ver2} tensors=${nt2} kv=${nkv2} arch=${kv2['general.architecture']} pre=${kv2['tokenizer.ggml.pre']} ctx=${kv2['qwen4exp.context_length']}`);
