use std::io::Write;
use std::process::{Command, Stdio};

use crate::game::{GameState, BOARD_CELLS, BOARD_W};
use crate::json::{parse_json, JsonValue};
use crate::rng::Rng64;

pub const IN_CHANNELS: usize = 7;
pub const MAX_C1: usize = 256;
pub const MAX_C2: usize = 256;
pub const MAX_HIDDEN: usize = 512;
pub const MAX_PARAMS: usize = 50_000;
pub const MAX_FLOPS_PER_EVAL: u64 = 2_000_000;
pub const SCHEMA_VERSION: &str = "spire5_v1";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ArchConfig {
    pub c1: usize,
    pub c2: usize,
    pub hidden: usize,
}

impl ArchConfig {
    pub fn c_out(&self) -> usize {
        if self.c2 > 0 {
            self.c2
        } else {
            self.c1
        }
    }

    pub fn last_dim(&self) -> usize {
        if self.hidden > 0 {
            self.hidden
        } else {
            2 * self.c_out()
        }
    }

    pub fn total_params(&self) -> usize {
        let conv1 = self.c1 * IN_CHANNELS * 9 + self.c1;
        let conv2 = if self.c2 > 0 {
            self.c2 * self.c1 * 9 + self.c2
        } else {
            0
        };
        let fc1 = if self.hidden > 0 {
            self.hidden * (2 * self.c_out()) + self.hidden
        } else {
            0
        };
        let fc_out = self.last_dim() + 1;
        conv1 + conv2 + fc1 + fc_out
    }

    pub fn flops_per_eval(&self) -> u64 {
        let c1 = self.c1 as u64;
        let c2 = self.c2 as u64;
        let c_out = self.c_out() as u64;
        let hidden = self.hidden as u64;
        let last_dim = self.last_dim() as u64;

        let conv1 = 25 * c1 * (2 * (IN_CHANNELS as u64) * 9 + 1);
        let conv2 = if c2 > 0 {
            25 * c2 * (2 * c1 * 9 + 1)
        } else {
            0
        };
        let pool = 2 * 25 * c_out;
        let fc1 = if hidden > 0 {
            hidden * (2 * (2 * c_out) + 1)
        } else {
            0
        };
        let fc_out = 2 * last_dim + 1;
        conv1 + conv2 + pool + fc1 + fc_out
    }
}

#[derive(Clone, Debug)]
pub struct ValueNet {
    pub arch: ArchConfig,
    pub conv1_w: Vec<f32>,  // [c1, 7, 3, 3]
    pub conv1_b: Vec<f32>,  // [c1]
    pub conv2_w: Vec<f32>,  // [c2, c1, 3, 3] (empty if c2 == 0)
    pub conv2_b: Vec<f32>,  // [c2]
    pub fc1_w: Vec<f32>,    // [hidden, 2*c_out] (empty if hidden == 0)
    pub fc1_b: Vec<f32>,    // [hidden]
    pub fc_out_w: Vec<f32>, // [last_dim]
    pub fc_out_b: f32,
}

pub struct EvalScratch {
    pub input: [f32; IN_CHANNELS * BOARD_CELLS],
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub pool: Vec<f32>,
    pub fc1_out: Vec<f32>,
}

impl EvalScratch {
    pub fn for_arch(arch: ArchConfig) -> Self {
        Self {
            input: [0.0; IN_CHANNELS * BOARD_CELLS],
            h1: vec![0.0; arch.c1 * BOARD_CELLS],
            h2: vec![0.0; arch.c2 * BOARD_CELLS],
            pool: vec![0.0; 2 * arch.c_out()],
            fc1_out: vec![0.0; arch.hidden],
        }
    }
}

#[derive(Clone, Debug)]
pub struct NetStats {
    pub arch: ArchConfig,
    pub params: usize,
    pub flops_per_eval: u64,
    pub raw_bytes: usize,
    pub lzma_bytes: usize,
    pub weight_std: f64,
    pub weight_rms: f64,
}

impl ValueNet {
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "top-level weights JSON must be an object".to_string())?;

        let version = obj
            .get("version")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing string field 'version'".to_string())?;
        if version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema version '{version}', expected '{SCHEMA_VERSION}'"
            ));
        }

        let arch_obj = obj
            .get("arch")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing object field 'arch'".to_string())?;
        let c1 = arch_obj
            .get("c1")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing non-negative integer 'arch.c1'".to_string())?;
        let c2 = arch_obj
            .get("c2")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing non-negative integer 'arch.c2'".to_string())?;
        let hidden = arch_obj
            .get("hidden")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing non-negative integer 'arch.hidden'".to_string())?;

        if c1 == 0 || c1 > MAX_C1 {
            return Err(format!("arch.c1={c1} out of bounds 1..={MAX_C1}"));
        }
        if c2 > MAX_C2 {
            return Err(format!("arch.c2={c2} out of bounds 0..={MAX_C2}"));
        }
        if hidden > MAX_HIDDEN {
            return Err(format!(
                "arch.hidden={hidden} out of bounds 0..={MAX_HIDDEN}"
            ));
        }

        let arch = ArchConfig { c1, c2, hidden };
        let total_params = arch.total_params();
        if total_params > MAX_PARAMS {
            return Err(format!(
                "total_params={total_params} exceeds cap {MAX_PARAMS}"
            ));
        }
        let flops = arch.flops_per_eval();
        if flops > MAX_FLOPS_PER_EVAL {
            return Err(format!(
                "flops_per_eval={flops} exceeds cap {MAX_FLOPS_PER_EVAL}"
            ));
        }

        // conv1 (required)
        let conv1 = obj
            .get("conv1")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing object field 'conv1'".to_string())?;
        let conv1_w = parse_tensor_4d(
            conv1
                .get("weight")
                .ok_or_else(|| "missing 'conv1.weight'".to_string())?,
            [c1, IN_CHANNELS, 3, 3],
            "conv1.weight",
        )?;
        let conv1_b = parse_tensor_1d(
            conv1
                .get("bias")
                .ok_or_else(|| "missing 'conv1.bias'".to_string())?,
            c1,
            "conv1.bias",
        )?;

        // conv2 (optional)
        let (conv2_w, conv2_b) = if c2 == 0 {
            if let Some(v) = obj.get("conv2") {
                if !v.is_null() {
                    return Err("'conv2' must be null or omitted when arch.c2 == 0".to_string());
                }
            }
            (Vec::new(), Vec::new())
        } else {
            let conv2 = obj
                .get("conv2")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "missing object field 'conv2' for arch.c2 > 0".to_string())?;
            let w = parse_tensor_4d(
                conv2
                    .get("weight")
                    .ok_or_else(|| "missing 'conv2.weight'".to_string())?,
                [c2, c1, 3, 3],
                "conv2.weight",
            )?;
            let b = parse_tensor_1d(
                conv2
                    .get("bias")
                    .ok_or_else(|| "missing 'conv2.bias'".to_string())?,
                c2,
                "conv2.bias",
            )?;
            (w, b)
        };

        // fc1 (optional)
        let (fc1_w, fc1_b) = if hidden == 0 {
            if let Some(v) = obj.get("fc1") {
                if !v.is_null() {
                    return Err("'fc1' must be null or omitted when arch.hidden == 0".to_string());
                }
            }
            (Vec::new(), Vec::new())
        } else {
            let fc1 = obj
                .get("fc1")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "missing object field 'fc1' for arch.hidden > 0".to_string())?;
            let w = parse_tensor_2d(
                fc1.get("weight")
                    .ok_or_else(|| "missing 'fc1.weight'".to_string())?,
                [hidden, 2 * arch.c_out()],
                "fc1.weight",
            )?;
            let b = parse_tensor_1d(
                fc1.get("bias")
                    .ok_or_else(|| "missing 'fc1.bias'".to_string())?,
                hidden,
                "fc1.bias",
            )?;
            (w, b)
        };

        // fc_out (required)
        let fc_out = obj
            .get("fc_out")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing object field 'fc_out'".to_string())?;
        let fc_out_w = parse_tensor_2d(
            fc_out
                .get("weight")
                .ok_or_else(|| "missing 'fc_out.weight'".to_string())?,
            [1, arch.last_dim()],
            "fc_out.weight",
        )?;
        let fc_out_b_vec = parse_tensor_1d(
            fc_out
                .get("bias")
                .ok_or_else(|| "missing 'fc_out.bias'".to_string())?,
            1,
            "fc_out.bias",
        )?;

        Ok(Self {
            arch,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            fc1_w,
            fc1_b,
            fc_out_w,
            fc_out_b: fc_out_b_vec[0],
        })
    }

    pub fn from_file(path: &str) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
        Self::from_json_str(&text)
    }

    /// Concatenates all parameters in canonical order into an `f32` vector.
    pub fn flat_params(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.arch.total_params());
        v.extend_from_slice(&self.conv1_w);
        v.extend_from_slice(&self.conv1_b);
        v.extend_from_slice(&self.conv2_w);
        v.extend_from_slice(&self.conv2_b);
        v.extend_from_slice(&self.fc1_w);
        v.extend_from_slice(&self.fc1_b);
        v.extend_from_slice(&self.fc_out_w);
        v.push(self.fc_out_b);
        v
    }

    pub fn raw_f32_bytes(&self) -> Vec<u8> {
        let params = self.flat_params();
        let mut bytes = Vec::with_capacity(params.len() * 4);
        for p in params {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        bytes
    }

    pub fn weight_std_and_rms(&self) -> (f64, f64) {
        let params = self.flat_params();
        let n = params.len() as f64;
        let mean = params.iter().map(|&x| x as f64).sum::<f64>() / n;
        let var = params
            .iter()
            .map(|&x| {
                let d = (x as f64) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let rms = (params.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n).sqrt();
        (var.sqrt(), rms)
    }

    pub fn lzma_bytes(&self) -> Result<usize, String> {
        let raw = self.raw_f32_bytes();
        compress_xz_size(&raw)
    }

    pub fn inspect(&self) -> Result<NetStats, String> {
        let params = self.arch.total_params();
        let (weight_std, weight_rms) = self.weight_std_and_rms();
        let lzma_bytes = self.lzma_bytes()?;
        Ok(NetStats {
            arch: self.arch,
            params,
            flops_per_eval: self.arch.flops_per_eval(),
            raw_bytes: params * 4,
            lzma_bytes,
            weight_std,
            weight_rms,
        })
    }

    /// Returns a perturbed copy with deterministic `N(0, (sigma_scale * std(w))^2)` noise.
    pub fn perturbed(&self, seed: u64, sigma_scale: f32) -> Self {
        let (std_w, _) = self.weight_std_and_rms();
        let sigma = (std_w as f32) * sigma_scale;
        let mut rng = Rng64::new(seed);
        let mut copy = self.clone();

        let mut perturb_slice = |slice: &mut [f32]| {
            for x in slice.iter_mut() {
                *x += sigma * rng.next_normal_f32();
            }
        };
        perturb_slice(&mut copy.conv1_w);
        perturb_slice(&mut copy.conv1_b);
        perturb_slice(&mut copy.conv2_w);
        perturb_slice(&mut copy.conv2_b);
        perturb_slice(&mut copy.fc1_w);
        perturb_slice(&mut copy.fc1_b);
        perturb_slice(&mut copy.fc_out_w);
        copy.fc_out_b += sigma * rng.next_normal_f32();
        copy
    }

    /// Evaluates post-move state `s'` from the perspective of `acting_player` (who just moved).
    #[inline]
    pub fn eval_state(
        &self,
        state: &GameState,
        acting_player: u8,
        scratch: &mut EvalScratch,
    ) -> f32 {
        encode_state(state, acting_player, &mut scratch.input);

        // Layer 1: conv1 (7 -> c1, 3x3, pad=1, ReLU)
        conv2d_3x3_pad1_relu(
            &scratch.input,
            IN_CHANNELS,
            &self.conv1_w,
            &self.conv1_b,
            self.arch.c1,
            &mut scratch.h1,
        );

        // Layer 2: optional conv2 (c1 -> c2, 3x3, pad=1, ReLU)
        let (h_final, c_out): (&[f32], usize) = if self.arch.c2 > 0 {
            conv2d_3x3_pad1_relu(
                &scratch.h1,
                self.arch.c1,
                &self.conv2_w,
                &self.conv2_b,
                self.arch.c2,
                &mut scratch.h2,
            );
            (&scratch.h2, self.arch.c2)
        } else {
            (&scratch.h1, self.arch.c1)
        };

        // Global spatial pooling: [sum_pool(c_out), max_pool(c_out)]
        for o in 0..c_out {
            let plane = &h_final[o * BOARD_CELLS..(o + 1) * BOARD_CELLS];
            let mut s = 0.0f32;
            let mut m = plane[0];
            for &v in plane {
                s += v;
                if v > m {
                    m = v;
                }
            }
            scratch.pool[o] = s;
            scratch.pool[c_out + o] = m;
        }

        // Optional fc1 + ReLU
        let last_vec: &[f32] = if self.arch.hidden > 0 {
            let in_dim = 2 * c_out;
            for j in 0..self.arch.hidden {
                let row = &self.fc1_w[j * in_dim..(j + 1) * in_dim];
                let mut acc = self.fc1_b[j];
                for k in 0..in_dim {
                    acc += row[k] * scratch.pool[k];
                }
                scratch.fc1_out[j] = if acc > 0.0 { acc } else { 0.0 };
            }
            &scratch.fc1_out
        } else {
            &scratch.pool
        };

        // fc_out -> scalar
        let mut out = self.fc_out_b;
        for (w, &x) in self.fc_out_w.iter().zip(last_vec.iter()) {
            out += *w * x;
        }
        out
    }
}

#[inline]
pub fn encode_state(
    state: &GameState,
    acting_player: u8,
    buf: &mut [f32; IN_CHANNELS * BOARD_CELLS],
) {
    buf.fill(0.0);
    for idx in 0..BOARD_CELLS {
        let h = state.heights[idx] as usize;
        buf[h * BOARD_CELLS + idx] = 1.0;
    }
    let me = acting_player as usize;
    let opp = 1 - me;
    for u in 0..2 {
        buf[5 * BOARD_CELLS + state.units[me][u] as usize] = 1.0;
        buf[6 * BOARD_CELLS + state.units[opp][u] as usize] = 1.0;
    }
}

fn conv2d_3x3_pad1_relu(
    input: &[f32],
    c_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    out: &mut [f32],
) {
    for (o, &b) in bias.iter().enumerate().take(c_out) {
        let o_w_base = o * c_in * 9;
        let o_out_base = o * BOARD_CELLS;
        for r in 0..BOARD_W {
            let r_start = if r == 0 { 1usize } else { 0usize };
            let r_end = if r + 1 == BOARD_W { 2usize } else { 3usize };
            for c in 0..BOARD_W {
                let c_start = if c == 0 { 1usize } else { 0usize };
                let c_end = if c + 1 == BOARD_W { 2usize } else { 3usize };
                let mut acc = b;
                for i in 0..c_in {
                    let w_base = o_w_base + i * 9;
                    let x_base = i * BOARD_CELLS;
                    for kr in r_start..r_end {
                        let rr = r + kr - 1;
                        let x_row = x_base + rr * BOARD_W;
                        let w_row = w_base + kr * 3;
                        for kc in c_start..c_end {
                            let cc = c + kc - 1;
                            acc += weight[w_row + kc] * input[x_row + cc];
                        }
                    }
                }
                out[o_out_base + r * BOARD_W + c] = if acc > 0.0 { acc } else { 0.0 };
            }
        }
    }
}

fn compress_xz_size(data: &[u8]) -> Result<usize, String> {
    // Primary: Python 3 stdlib lzma (FORMAT_XZ, preset=6), guaranteed in python:3.11-slim & WSL.
    let py_code = "import sys, lzma; sys.stdout.buffer.write(lzma.compress(sys.stdin.buffer.read(), format=lzma.FORMAT_XZ, preset=6))";
    if let Ok(mut child) = Command::new("python3")
        .args(["-c", py_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(data)
                .map_err(|e| format!("failed to pipe weights to python3 lzma: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on python3 lzma: {e}"))?;
        if output.status.success() {
            return Ok(output.stdout.len());
        }
    }

    // Fallback: xz CLI (`xz -6 --format=xz --stdout`)
    let mut child = Command::new("xz")
        .args(["-6", "--format=xz", "--stdout"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("neither python3 nor xz available for lzma measurement: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(data)
            .map_err(|e| format!("failed piping weights to xz: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on xz: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "xz compression failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(output.stdout.len())
}

fn parse_f32(v: &JsonValue, ctx: &str) -> Result<f32, String> {
    let x = v
        .as_f64()
        .ok_or_else(|| format!("expected finite number in {ctx}"))?;
    let f = x as f32;
    if !f.is_finite() {
        return Err(format!("float32 overflow / non-finite value in {ctx}"));
    }
    Ok(f)
}

fn parse_tensor_1d(v: &JsonValue, len: usize, name: &str) -> Result<Vec<f32>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{name} must be a 1D array of length {len}"))?;
    if arr.len() != len {
        return Err(format!("{name} length {}, expected {len}", arr.len()));
    }
    let mut out = Vec::with_capacity(len);
    for item in arr {
        out.push(parse_f32(item, name)?);
    }
    Ok(out)
}

fn parse_tensor_2d(v: &JsonValue, shape: [usize; 2], name: &str) -> Result<Vec<f32>, String> {
    let d0 = v
        .as_array()
        .ok_or_else(|| format!("{name} must be a 2D array of shape {shape:?}"))?;
    if d0.len() != shape[0] {
        return Err(format!(
            "{name} dim 0 is {}, expected {}",
            d0.len(),
            shape[0]
        ));
    }
    let mut out = Vec::with_capacity(shape[0] * shape[1]);
    for row in d0 {
        let d1 = row
            .as_array()
            .ok_or_else(|| format!("{name} row must be an array"))?;
        if d1.len() != shape[1] {
            return Err(format!(
                "{name} dim 1 is {}, expected {}",
                d1.len(),
                shape[1]
            ));
        }
        for item in d1 {
            out.push(parse_f32(item, name)?);
        }
    }
    Ok(out)
}

fn parse_tensor_4d(v: &JsonValue, shape: [usize; 4], name: &str) -> Result<Vec<f32>, String> {
    let d0 = v
        .as_array()
        .ok_or_else(|| format!("{name} must be a 4D array of shape {shape:?}"))?;
    if d0.len() != shape[0] {
        return Err(format!(
            "{name} dim 0 is {}, expected {}",
            d0.len(),
            shape[0]
        ));
    }
    let mut out = Vec::with_capacity(shape[0] * shape[1] * shape[2] * shape[3]);
    for a1 in d0 {
        let d1 = a1
            .as_array()
            .ok_or_else(|| format!("{name} dim 1 must be an array"))?;
        if d1.len() != shape[1] {
            return Err(format!(
                "{name} dim 1 is {}, expected {}",
                d1.len(),
                shape[1]
            ));
        }
        for a2 in d1 {
            let d2 = a2
                .as_array()
                .ok_or_else(|| format!("{name} dim 2 must be an array"))?;
            if d2.len() != shape[2] {
                return Err(format!(
                    "{name} dim 2 is {}, expected {}",
                    d2.len(),
                    shape[2]
                ));
            }
            for a3 in d2 {
                let d3 = a3
                    .as_array()
                    .ok_or_else(|| format!("{name} dim 3 must be an array"))?;
                if d3.len() != shape[3] {
                    return Err(format!(
                        "{name} dim 3 is {}, expected {}",
                        d3.len(),
                        shape[3]
                    ));
                }
                for item in d3 {
                    out.push(parse_f32(item, name)?);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_win_detector_scores_win_highest() {
        // c1=1, c2=0, hidden=0: detects ch3 & ch5 at same cell
        let mut conv1_w = vec![0.0f32; 7 * 9];
        conv1_w[3 * 9 + 4] = 1.0; // ch3 center
        conv1_w[5 * 9 + 4] = 1.0; // ch5 center
        let net = ValueNet {
            arch: ArchConfig {
                c1: 1,
                c2: 0,
                hidden: 0,
            },
            conv1_w,
            conv1_b: vec![-1.5],
            conv2_w: Vec::new(),
            conv2_b: Vec::new(),
            fc1_w: Vec::new(),
            fc1_b: Vec::new(),
            fc_out_w: vec![0.0, 100.0], // [sum, max]
            fc_out_b: 0.0,
        };
        let mut scratch = EvalScratch::for_arch(net.arch);
        let mut heights = [0u8; BOARD_CELLS];
        heights[12] = 3;
        let win_state = GameState::from_custom(heights, [[12, 0], [20, 24]], 1).unwrap();
        let non_win = GameState::from_custom([0u8; BOARD_CELLS], [[12, 0], [20, 24]], 1).unwrap();

        let v_win = net.eval_state(&win_state, 0, &mut scratch);
        let v_other = net.eval_state(&non_win, 0, &mut scratch);
        assert!((v_win - 50.0).abs() < 1e-5, "v_win={v_win}");
        assert!((v_other - 0.0).abs() < 1e-5, "v_other={v_other}");
    }

    #[test]
    fn schema_validation_rejects_bad_shapes() {
        let bad = r#"{"version":"spire5_v1","arch":{"c1":0,"c2":0,"hidden":0}}"#;
        assert!(ValueNet::from_json_str(bad).is_err());
    }
}
