//! Inkling-2-Mini middle-layer loop refinement for `qwen4exp` (`Qwen3.8-Flash-Next`).
//!
//! Mirrors Python `qwen4exp_loop.py` and maps directly onto the native CUDA `ink_mix` and
//! `ink_ctrl_gate` / `ink_ctrl_out` kernels in `src/cuda/kernels.cu`:
//! - Prelude `[0..loop_start)` runs once;
//! - Pass 0 runs `[loop_start..loop_end)` and records mean-collapsed macro-block summaries
//!   every `block_size` layers plus the end of the loop band;
//! - Passes `1..num_passes` restart from `pre_loop_x` (for `mode == "inkling2"`) or the previous
//!   pass output (for `mode == "rys"`), attend over the previous pass's macro-block summaries,
//!   and apply `(1 - tanh(f)) * h + tanh(g) * m` gates before each layer's attention and MLP.

use crate::config::ModelConfig;
use anyhow::{Context, bail, ensure};
use half::f16;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

fn default_gate_rank() -> usize { 64 }
fn default_rys_blend() -> f32 { 1.0 }
fn default_block_size() -> usize { 4 }

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen4LoopConfig {
    pub mode: String,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_passes: usize,
    #[serde(default = "default_gate_rank")]
    pub gate_rank: usize,
    #[serde(default = "default_rys_blend")]
    pub rys_blend: f32,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
}

/// Device-ready F16 projections for a single `Qwen4ExpLoopMessageGate` (one sub-block: `attn` or `mlp`).
///
/// Layout matches `ink_ctrl_gate` / `ink_ctrl_out` in `src/cuda/kernels.cu` with `count = 1`:
/// - `down_f16`: `[rank][2 * H]` row-major IEEE F16 bit patterns
/// - `gain_f16`: `[rank][H]` row-major IEEE F16 bit patterns (transposed from PyTorch `[H, rank]`)
/// - `forget_f16`: `[rank][H]` row-major IEEE F16 bit patterns (transposed from PyTorch `[H, rank]`)
#[derive(Clone)]
pub struct LoopGateWeights {
    pub down_f16: Vec<u16>,
    pub gain_f16: Vec<u16>,
    pub forget_f16: Vec<u16>,
}

/// Validated `qwen4exp` middle-layer loop configuration and controller weights.
#[derive(Clone)]
pub struct Qwen4LoopSpec {
    pub cfg: Qwen4LoopConfig,
    pub hidden_size: usize,
    pub n_blocks: usize,
    /// `[n_loop][2][H]` row-major F32 queries (`attn` query, then `mlp` query per loop layer).
    pub query: Vec<f32>,
    /// Per loop layer `(attn_gate, mlp_gate)` F16 weights (empty when `mode == "rys"`).
    pub gates: Vec<(LoopGateWeights, LoopGateWeights)>,
}

impl Qwen4LoopSpec {
    pub fn is_inkling2(&self) -> bool { self.cfg.mode == "inkling2" }
    pub fn n_loop(&self) -> usize { self.cfg.loop_end - self.cfg.loop_start }
    pub fn extra_passes(&self) -> usize { self.cfg.num_passes.saturating_sub(1) }

    /// Host RAM owned by the loaded controller specification in bytes.
    pub fn ram_bytes(&self) -> usize {
        let q = self.query.len() * 4;
        let g: usize = self.gates.iter().map(|(a, m)| {
            (a.down_f16.len() + a.gain_f16.len() + a.forget_f16.len()
                + m.down_f16.len() + m.gain_f16.len() + m.forget_f16.len()) * 2
        }).sum();
        q + g
    }

    /// Load `loop_config.json` (and `loop_controllers.safetensors` for `inkling2`) from `path`
    /// (either the controller directory or the `loop_config.json` file itself).
    pub fn load(path: &Path, mc: &ModelConfig) -> anyhow::Result<Self> {
        let (cfg_path, base_dir) = if path.is_dir() {
            (path.join("loop_config.json"), path.to_path_buf())
        } else {
            (
                path.to_path_buf(),
                path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")).to_path_buf(),
            )
        };
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading loop config {}", cfg_path.display()))?;
        let cfg: Qwen4LoopConfig = serde_json::from_slice(&cfg_bytes)
            .with_context(|| format!("parsing loop config {}", cfg_path.display()))?;

        ensure!(mc.hc_n > 0, "--inkling-loop requires a hyper-connection (qwen4exp) model (hc_n = {})", mc.hc_n);
        ensure!(
            matches!(cfg.mode.as_str(), "inkling2" | "rys"),
            "unsupported --inkling-loop mode {:?} (expected \"inkling2\" or \"rys\")",
            cfg.mode
        );
        ensure!(
            cfg.loop_start < cfg.loop_end && cfg.loop_end <= mc.n_layer,
            "invalid loop band [{}, {}) for model with {} layers",
            cfg.loop_start, cfg.loop_end, mc.n_layer
        );
        ensure!(cfg.num_passes >= 2, "--inkling-loop requires num_passes >= 2 (got {})", cfg.num_passes);
        ensure!(cfg.block_size >= 1, "--inkling-loop requires block_size >= 1 (got 0)");

        let n_loop = cfg.loop_end - cfg.loop_start;
        let n_blocks = n_loop.div_ceil(cfg.block_size);
        let h = mc.n_embd;

        if cfg.mode == "rys" {
            return Ok(Self {
                cfg,
                hidden_size: h,
                n_blocks,
                query: Vec::new(),
                gates: Vec::new(),
            });
        }

        // `ink_mix` in `src/cuda/kernels.cu` stores `float sc[5], lg[5]`, supporting nb + 1 <= 5 blocks.
        ensure!(
            (1..=5).contains(&n_blocks),
            "inkling2 supports 1..=5 macro-blocks per pass (got {n_blocks} for loop_len={n_loop}, block_size={})",
            cfg.block_size
        );
        ensure!(cfg.gate_rank >= 1, "inkling2 gate_rank must be >= 1");

        let st_path = base_dir.join("loop_controllers.safetensors");
        let st_bytes = std::fs::read(&st_path)
            .with_context(|| format!("reading loop controllers {}", st_path.display()))?;
        let tensors = parse_safetensors(&st_bytes)
            .with_context(|| format!("parsing safetensors {}", st_path.display()))?;

        let query_t = tensors.get("message_input.query")
            .context("loop_controllers.safetensors missing tensor 'message_input.query'")?;
        ensure!(
            query_t.shape == [n_loop, 2, h],
            "message_input.query shape {:?} != expected [{n_loop}, 2, {h}]",
            query_t.shape
        );
        let query = query_t.data.clone();

        let rank = cfg.gate_rank;
        let load_gate = |prefix: &str| -> anyhow::Result<LoopGateWeights> {
            let down_k = format!("{prefix}.down_proj.weight");
            let gain_k = format!("{prefix}.message_gate_proj.weight");
            let forget_k = format!("{prefix}.forget_gate_proj.weight");

            let down = tensors.get(&down_k).with_context(|| format!("missing tensor '{down_k}'"))?;
            ensure!(down.shape == [rank, 2 * h], "{down_k} shape {:?} != [{rank}, {}]", down.shape, 2 * h);

            let gain = tensors.get(&gain_k).with_context(|| format!("missing tensor '{gain_k}'"))?;
            ensure!(gain.shape == [h, rank], "{gain_k} shape {:?} != [{h}, {rank}]", gain.shape);

            let forget = tensors.get(&forget_k).with_context(|| format!("missing tensor '{forget_k}'"))?;
            ensure!(forget.shape == [h, rank], "{forget_k} shape {:?} != [{h}, {rank}]", forget.shape);

            Ok(LoopGateWeights {
                down_f16: down.data.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
                gain_f16: transpose_to_f16(&gain.data, h, rank),
                forget_f16: transpose_to_f16(&forget.data, h, rank),
            })
        };

        let mut gates = Vec::with_capacity(n_loop);
        for li in 0..n_loop {
            let attn = load_gate(&format!("layer_gates.{li}.attn"))?;
            let mlp = load_gate(&format!("layer_gates.{li}.mlp"))?;
            gates.push((attn, mlp));
        }

        Ok(Self { cfg, hidden_size: h, n_blocks, query, gates })
    }
}

/// Transpose `[rows, cols]` F32 matrix into `[cols, rows]` row-major F16 bit patterns.
fn transpose_to_f16(src: &[f32], rows: usize, cols: usize) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = f16::from_f32(v).to_bits();
        }
    }
    out
}

struct SafeTensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Minimal safe-tensors reader supporting `F32`, `BF16`, and `F16` tensors.
fn parse_safetensors(bytes: &[u8]) -> anyhow::Result<HashMap<String, SafeTensor>> {
    ensure!(bytes.len() >= 8, "safetensors file too short (< 8 bytes)");
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let data_start = 8usize.checked_add(header_len).context("safetensors header_len overflow")?;
    ensure!(data_start <= bytes.len(), "safetensors header extends past EOF");

    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..data_start])
        .context("invalid safetensors JSON header")?;
    let payload = &bytes[data_start..];

    let mut out = HashMap::with_capacity(header.len());
    for (name, val) in header {
        if name == "__metadata__" { continue; }
        let obj = val.as_object().with_context(|| format!("tensor '{name}' header entry is not an object"))?;
        let dtype = obj.get("dtype").and_then(|v| v.as_str()).with_context(|| format!("tensor '{name}' missing dtype"))?;
        let shape: Vec<usize> = obj.get("shape")
            .and_then(|v| v.as_array())
            .with_context(|| format!("tensor '{name}' missing shape"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).with_context(|| format!("bad dim in '{name}'")))
            .collect::<anyhow::Result<_>>()?;
        let offs = obj.get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .with_context(|| format!("tensor '{name}' missing data_offsets"))?;
        let start = offs[0].as_u64().with_context(|| format!("bad start offset in '{name}'"))? as usize;
        let end = offs[1].as_u64().with_context(|| format!("bad end offset in '{name}'"))? as usize;
        ensure!(start <= end && end <= payload.len(), "tensor '{name}' offsets [{start}, {end}) out of range {}", payload.len());

        let nelem: usize = shape.iter().copied().try_fold(1usize, |a, b| a.checked_mul(b))
            .with_context(|| format!("tensor '{name}' element count overflow"))?;
        let raw = &payload[start..end];

        let data: Vec<f32> = match dtype {
            "F32" => {
                ensure!(raw.len() == nelem * 4, "tensor '{name}' F32 byte len {} != {}", raw.len(), nelem * 4);
                raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
            }
            "F16" => {
                ensure!(raw.len() == nelem * 2, "tensor '{name}' F16 byte len {} != {}", raw.len(), nelem * 2);
                raw.chunks_exact(2).map(|b| f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()).collect()
            }
            "BF16" => {
                ensure!(raw.len() == nelem * 2, "tensor '{name}' BF16 byte len {} != {}", raw.len(), nelem * 2);
                raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16)).collect()
            }
            other => bail!("unsupported safetensors dtype '{other}' in tensor '{name}' (expected F32/BF16/F16)"),
        };
        out.insert(name, SafeTensor { shape, data });
    }
    Ok(out)
}

/// CPU reference implementation matching CUDA `ink_mix` (`src/cuda/kernels.cu`) for one token.
///
/// `states`: `n_blocks` slices each of length `n` (macro-block summaries + loop end summary).
/// `queries`: `[n_queries * n]` row-major query vectors (`n_queries == 2` for `(attn, mlp)`).
/// Returns `[n_queries * n]` output message vectors.
pub fn cpu_message_attn(states: &[&[f32]], queries: &[f32], n_queries: usize, n: usize, eps: f32) -> Vec<f32> {
    assert!(!states.is_empty() && n > 0);
    assert_eq!(queries.len(), n_queries * n);
    let inv_sqrt_n = 1.0f32 / (n as f32).sqrt();
    let mut scales = Vec::with_capacity(states.len());
    for st in states {
        assert_eq!(st.len(), n);
        let ss: f32 = st.iter().map(|&x| x * x).sum();
        scales.push(1.0f32 / (ss / n as f32 + eps).sqrt());
    }

    let mut out = vec![0.0f32; n_queries * n];
    for qid in 0..n_queries {
        let q = &queries[qid * n..(qid + 1) * n];
        let mut logits = Vec::with_capacity(states.len());
        let mut mx = f32::NEG_INFINITY;
        for (s, st) in states.iter().enumerate() {
            let dot: f32 = st.iter().zip(q).map(|(&x, &qv)| x * qv).sum();
            let lg = dot * scales[s] * inv_sqrt_n;
            mx = mx.max(lg);
            logits.push(lg);
        }
        let mut z = 0.0f32;
        for lg in &mut logits {
            *lg = (*lg - mx).exp();
            z += *lg;
        }
        let dst = &mut out[qid * n..(qid + 1) * n];
        for (s, st) in states.iter().enumerate() {
            let w = (logits[s] / z) * scales[s];
            for (o, &x) in dst.iter_mut().zip(*st) {
                *o += w * x;
            }
        }
    }
    out
}

/// CPU reference implementation matching CUDA `ink_ctrl_gate` + `ink_ctrl_out` (`src/cuda/kernels.cu`).
///
/// Computes `(1 - tanh(f)) * cur + tanh(g) * msg` where `[f_raw, g_raw]` are linear projections of
/// `[RMSNorm(cur), RMSNorm(msg)]` through `down_f16` (`[rank][2*n]`), `forget_f16` (`[rank][n]`),
/// and `gain_f16` (`[rank][n]`), clamping `f_raw`/`g_raw` to `[-10, 10]` just like the CUDA kernel.
pub fn cpu_message_gate(w: &LoopGateWeights, cur: &[f32], msg: &[f32], rank: usize, eps: f32) -> Vec<f32> {
    let n = cur.len();
    assert_eq!(msg.len(), n);
    assert_eq!(w.down_f16.len(), rank * 2 * n);
    assert_eq!(w.gain_f16.len(), rank * n);
    assert_eq!(w.forget_f16.len(), rank * n);

    let sc_c = 1.0f32 / (cur.iter().map(|&v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
    let sc_m = 1.0f32 / (msg.iter().map(|&v| v * v).sum::<f32>() / n as f32 + eps).sqrt();

    let mut gate = vec![0.0f32; rank];
    for r in 0..rank {
        let dr = &w.down_f16[r * 2 * n..(r + 1) * 2 * n];
        let a: f32 = dr[..n].iter().zip(cur).map(|(&wb, &x)| f16::from_bits(wb).to_f32() * x).sum();
        let b: f32 = dr[n..].iter().zip(msg).map(|(&wb, &x)| f16::from_bits(wb).to_f32() * x).sum();
        gate[r] = a * sc_c + b * sc_m;
    }

    let mut out = vec![0.0f32; n];
    for c in 0..n {
        let mut g = 0.0f32;
        let mut f = 0.0f32;
        for r in 0..rank {
            let t = gate[r];
            g += t * f16::from_bits(w.gain_f16[r * n + c]).to_f32();
            f += t * f16::from_bits(w.forget_f16[r * n + c]).to_f32();
        }
        let fc = f.clamp(-10.0, 10.0).tanh();
        let gc = g.clamp(-10.0, 10.0).tanh();
        out[c] = (1.0 - fc) * cur[c] + gc * msg[c];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LayerKind, ModelConfig};

    fn test_model_config(h: usize, n_layer: usize) -> ModelConfig {
        ModelConfig {
            arch: "qwen4exp".into(),
            n_layer,
            n_nextn: 0,
            n_embd: h,
            n_head: 2,
            n_head_kv: 1,
            head_dim: h / 2,
            n_rot: 4,
            mrope_sections: None,
            rope_base: 10000.0,
            eps: 1e-6,
            n_vocab: 128,
            n_ff: 16,
            n_expert: 4,
            n_expert_used: 2,
            n_ff_exp: 8,
            n_ff_shexp: 8,
            n_dense: 0,
            expert_weights_scale: 1.0,
            router_sigmoid: false,
            hadamard: None,
            n_swa: 0,
            swa: vec![false; n_layer],
            rope_layer: vec![true; n_layer],
            attn_sinks: false,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv: 0,
            hc_n: 4,
            hc_rank: 2,
            mhc_streams: 0,
            mhc_layer_kinds: vec![],
            phys_layer: (0..n_layer).collect(),
            n_embd_ple: 0,
            idx_n_head: 0,
            idx_head_dim: 0,
            idx_top_k: 0,
            layers: vec![LayerKind::Attn; n_layer],
            q_gate: true,
            k_interleave: false,
            aliases: &[],
            eagle3: None,
            dflash: None,
        }
    }

    fn build_safetensors(entries: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut meta = serde_json::Map::new();
        for &(name, shape, vals) in entries {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            meta.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(meta)).unwrap();
        while header_bytes.len() % 8 != 0 { header_bytes.push(b' '); }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn load_transpose_and_step0_identity_and_parity() {
        let (h, rank, loop_start, loop_end, block_size) = (8usize, 4usize, 2usize, 6usize, 2usize);
        let n_loop = loop_end - loop_start;
        let dir = std::env::temp_dir().join(format!("strata_qwen4_loop_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg_json = serde_json::json!({
            "mode": "inkling2",
            "loop_start": loop_start,
            "loop_end": loop_end,
            "num_passes": 2,
            "gate_rank": rank,
            "rys_blend": 1.0,
            "block_size": block_size
        });
        std::fs::write(dir.join("loop_config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

        // Non-zero deterministic query & down, zero output gates first -> Step-0 identity check.
        let query: Vec<f32> = (0..n_loop * 2 * h).map(|i| ((i as f32 * 0.37).sin()) * 0.25).collect();
        let down: Vec<f32> = (0..rank * 2 * h).map(|i| ((i as f32 * 0.19).cos()) * 0.1).collect();
        let zeros = vec![0.0f32; h * rank];

        let mut raw_entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        raw_entries.push(("message_input.query".into(), vec![n_loop, 2, h], query.clone()));
        for li in 0..n_loop {
            for sub in ["attn", "mlp"] {
                raw_entries.push((format!("layer_gates.{li}.{sub}.down_proj.weight"), vec![rank, 2 * h], down.clone()));
                raw_entries.push((format!("layer_gates.{li}.{sub}.message_gate_proj.weight"), vec![h, rank], zeros.clone()));
                raw_entries.push((format!("layer_gates.{li}.{sub}.forget_gate_proj.weight"), vec![h, rank], zeros.clone()));
            }
        }
        let borrowed: Vec<(&str, &[usize], &[f32])> = raw_entries.iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice())).collect();
        std::fs::write(dir.join("loop_controllers.safetensors"), build_safetensors(&borrowed)).unwrap();

        let mc = test_model_config(h, 8);
        let spec0 = Qwen4LoopSpec::load(&dir, &mc).unwrap();
        assert_eq!(spec0.n_loop(), 4);
        assert_eq!(spec0.n_blocks, 2);
        assert_eq!(spec0.gates.len(), 4);

        let cur: Vec<f32> = (0..h).map(|i| 0.5 + i as f32 * 0.15).collect();
        let st0: Vec<f32> = (0..h).map(|i| -0.4 + i as f32 * 0.2).collect();
        let st1: Vec<f32> = (0..h).map(|i| 0.8 - i as f32 * 0.1).collect();
        let msgs0 = cpu_message_attn(&[&st0, &st1], &spec0.query[..2 * h], 2, h, mc.eps);
        let out0 = cpu_message_gate(&spec0.gates[0].0, &cur, &msgs0[..h], rank, mc.eps);
        let max_zero_diff = out0.iter().zip(&cur).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_zero_diff, 0.0, "Step-0 zero gates must be exact identity");

        // Now write distinct non-zero [H, R] matrices and verify transpose + numerical parity.
        let gain_pt: Vec<f32> = (0..h * rank).map(|i| ((i as f32 * 0.43).sin()) * 0.3).collect();
        let forget_pt: Vec<f32> = (0..h * rank).map(|i| ((i as f32 * 0.29).cos()) * 0.25).collect();
        for (name, _, vals) in &mut raw_entries {
            if name.ends_with(".message_gate_proj.weight") { *vals = gain_pt.clone(); }
            if name.ends_with(".forget_gate_proj.weight") { *vals = forget_pt.clone(); }
        }
        let borrowed2: Vec<(&str, &[usize], &[f32])> = raw_entries.iter()
            .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice())).collect();
        std::fs::write(dir.join("loop_controllers.safetensors"), build_safetensors(&borrowed2)).unwrap();

        let spec = Qwen4LoopSpec::load(&dir, &mc).unwrap();
        let gw = &spec.gates[1].1;
        for r in 0..rank {
            for c in 0..h {
                assert_eq!(gw.gain_f16[r * h + c], f16::from_f32(gain_pt[c * rank + r]).to_bits());
                assert_eq!(gw.forget_f16[r * h + c], f16::from_f32(forget_pt[c * rank + r]).to_bits());
            }
        }

        // Direct un-transposed PyTorch F32 reference calculation
        let msg = &msgs0[h..2 * h];
        let out_gate = cpu_message_gate(gw, &cur, msg, rank, mc.eps);
        let rms = |x: &[f32]| -> Vec<f32> {
            let s = 1.0f32 / (x.iter().map(|&v| v * v).sum::<f32>() / h as f32 + mc.eps).sqrt();
            x.iter().map(|&v| v * s).collect()
        };
        let cat: Vec<f32> = rms(&cur).into_iter().chain(rms(msg)).collect();
        let mut gh = vec![0.0f32; rank];
        for r in 0..rank {
            gh[r] = down[r * 2 * h..(r + 1) * 2 * h].iter().zip(&cat).map(|(w, x)| w * x).sum();
        }
        for c in 0..h {
            let f_val: f32 = (0..rank).map(|r| forget_pt[c * rank + r] * gh[r]).sum();
            let g_val: f32 = (0..rank).map(|r| gain_pt[c * rank + r] * gh[r]).sum();
            let want = (1.0 - f_val.clamp(-10.0, 10.0).tanh()) * cur[c] + g_val.clamp(-10.0, 10.0).tanh() * msg[c];
            assert!((out_gate[c] - want).abs() < 2e-3, "dim {c}: got {} vs want {want}", out_gate[c]);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
