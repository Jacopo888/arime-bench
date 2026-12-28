use std::io::Write;
use std::process::{Command, Stdio};

use crate::game::{far_opp_of, next_opp_of, partner_of, BoardConfig, GameState};
use crate::json::{parse_json, JsonValue};
use crate::rng::Rng64;

pub const MAX_C1: usize = 256;
pub const MAX_C2: usize = 256;
pub const MAX_HIDDEN: usize = 512;
pub const MAX_PARAMS: usize = 50_000;
pub const MAX_FLOPS_PER_EVAL: u64 = 4_000_000;
pub const SCHEMA_VERSION: &str = "spire_team_v1";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ArchConfig {
    pub in_channels: usize,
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
        let conv1 = self.c1 * self.in_channels * 9 + self.c1;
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

    pub fn flops_per_eval(&self, cells: usize) -> u64 {
        let n = cells as u64;
        let c1 = self.c1 as u64;
        let c2 = self.c2 as u64;
        let c_out = self.c_out() as u64;
        let hidden = self.hidden as u64;
        let last_dim = self.last_dim() as u64;
        let conv1 = n * c1 * (2 * (self.in_channels as u64) * 9 + 1);
        let conv2 = if c2 > 0 { n * c2 * (2 * c1 * 9 + 1) } else { 0 };
        let pool = 2 * n * c_out;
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
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc_out_w: Vec<f32>,
    pub fc_out_b: f32,
}

pub struct EvalScratch {
    pub input: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub pool: Vec<f32>,
    pub fc1_out: Vec<f32>,
}

impl EvalScratch {
    pub fn for_arch(arch: ArchConfig, cells: usize) -> Self {
        Self {
            input: vec![0.0; arch.in_channels * cells],
            h1: vec![0.0; arch.c1 * cells],
            h2: vec![0.0; arch.c2 * cells],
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
}

impl ValueNet {
    pub fn from_json_str(text: &str, cfg: &BoardConfig) -> Result<Self, String> {
        let expected_in = cfg.in_channels();
        let root = parse_json(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "top-level weights JSON must be an object".to_string())?;
        let version = obj
            .get("version")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing string 'version'".to_string())?;
        if version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema '{version}', expected '{SCHEMA_VERSION}'"
            ));
        }
        let arch_obj = obj
            .get("arch")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing object 'arch'".to_string())?;
        let in_ch = arch_obj
            .get("in_channels")
            .and_then(JsonValue::as_usize)
            .unwrap_or(expected_in);
        if in_ch != expected_in {
            return Err(format!(
                "arch.in_channels={in_ch} does not match config in_channels={expected_in}"
            ));
        }
        let c1 = arch_obj
            .get("c1")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing 'arch.c1'".to_string())?;
        let c2 = arch_obj
            .get("c2")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing 'arch.c2'".to_string())?;
        let hidden = arch_obj
            .get("hidden")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "missing 'arch.hidden'".to_string())?;
        if c1 == 0 || c1 > MAX_C1 || c2 > MAX_C2 || hidden > MAX_HIDDEN {
            return Err(format!("arch ({c1},{c2},{hidden}) out of bounds"));
        }
        let arch = ArchConfig {
            in_channels: expected_in,
            c1,
            c2,
            hidden,
        };
        if arch.total_params() > MAX_PARAMS {
            return Err(format!(
                "total_params={} exceeds cap {MAX_PARAMS}",
                arch.total_params()
            ));
        }
        if arch.flops_per_eval(cfg.cells()) > MAX_FLOPS_PER_EVAL {
            return Err(format!(
                "flops_per_eval={} exceeds cap {MAX_FLOPS_PER_EVAL}",
                arch.flops_per_eval(cfg.cells())
            ));
        }

        let conv1 = obj
            .get("conv1")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing 'conv1'".to_string())?;
        let conv1_w = parse_tensor_4d(
            conv1.get("weight").ok_or("missing conv1.weight")?,
            [c1, expected_in, 3, 3],
            "conv1.weight",
        )?;
        let conv1_b = parse_tensor_1d(
            conv1.get("bias").ok_or("missing conv1.bias")?,
            c1,
            "conv1.bias",
        )?;

        let (conv2_w, conv2_b) = if c2 == 0 {
            (Vec::new(), Vec::new())
        } else {
            let conv2 = obj
                .get("conv2")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "missing 'conv2'".to_string())?;
            (
                parse_tensor_4d(
                    conv2.get("weight").ok_or("missing conv2.weight")?,
                    [c2, c1, 3, 3],
                    "conv2.weight",
                )?,
                parse_tensor_1d(
                    conv2.get("bias").ok_or("missing conv2.bias")?,
                    c2,
                    "conv2.bias",
                )?,
            )
        };

        let (fc1_w, fc1_b) = if hidden == 0 {
            (Vec::new(), Vec::new())
        } else {
            let fc1 = obj
                .get("fc1")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "missing 'fc1'".to_string())?;
            (
                parse_tensor_2d(
                    fc1.get("weight").ok_or("missing fc1.weight")?,
                    [hidden, 2 * arch.c_out()],
                    "fc1.weight",
                )?,
                parse_tensor_1d(
                    fc1.get("bias").ok_or("missing fc1.bias")?,
                    hidden,
                    "fc1.bias",
                )?,
            )
        };

        let fc_out = obj
            .get("fc_out")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing 'fc_out'".to_string())?;
        let fc_out_w = parse_tensor_2d(
            fc_out.get("weight").ok_or("missing fc_out.weight")?,
            [1, arch.last_dim()],
            "fc_out.weight",
        )?;
        let fc_out_b = parse_tensor_1d(
            fc_out.get("bias").ok_or("missing fc_out.bias")?,
            1,
            "fc_out.bias",
        )?[0];

        Ok(Self {
            arch,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            fc1_w,
            fc1_b,
            fc_out_w,
            fc_out_b,
        })
    }

    pub fn from_file(path: &str, cfg: &BoardConfig) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
        Self::from_json_str(&text, cfg)
    }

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

    pub fn weight_std(&self) -> f64 {
        let p = self.flat_params();
        let n = p.len() as f64;
        let mean = p.iter().map(|&x| x as f64).sum::<f64>() / n;
        let var = p
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        var.sqrt()
    }

    pub fn lzma_bytes(&self) -> Result<usize, String> {
        let p = self.flat_params();
        let mut raw = Vec::with_capacity(p.len() * 4);
        for x in p {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        compress_xz_size(&raw)
    }

    pub fn inspect(&self, cfg: &BoardConfig) -> Result<NetStats, String> {
        let params = self.arch.total_params();
        Ok(NetStats {
            arch: self.arch,
            params,
            flops_per_eval: self.arch.flops_per_eval(cfg.cells()),
            raw_bytes: params * 4,
            lzma_bytes: self.lzma_bytes()?,
            weight_std: self.weight_std(),
        })
    }

    pub fn perturbed(&self, seed: u64, sigma_scale: f32) -> Self {
        let sigma = (self.weight_std() as f32) * sigma_scale;
        let mut rng = Rng64::new(seed);
        let mut copy = self.clone();
        let mut add_noise = |slice: &mut [f32]| {
            for x in slice.iter_mut() {
                *x += sigma * rng.next_normal_f32();
            }
        };
        add_noise(&mut copy.conv1_w);
        add_noise(&mut copy.conv1_b);
        add_noise(&mut copy.conv2_w);
        add_noise(&mut copy.conv2_b);
        add_noise(&mut copy.fc1_w);
        add_noise(&mut copy.fc1_b);
        add_noise(&mut copy.fc_out_w);
        copy.fc_out_b += sigma * rng.next_normal_f32();
        copy
    }

    /// Evaluates post-move state `s'` from the perspective of `acting_seat` (who just moved).
    #[inline]
    pub fn eval_state(&self, state: &GameState, acting_seat: u8, scratch: &mut EvalScratch) -> f32 {
        let w = state.cfg.board_w;
        let cells = state.cfg.cells();
        encode_state(state, acting_seat, &mut scratch.input);

        conv2d_3x3_pad1_relu(
            &scratch.input,
            self.arch.in_channels,
            &self.conv1_w,
            &self.conv1_b,
            self.arch.c1,
            w,
            &mut scratch.h1,
        );

        let (h_final, c_out): (&[f32], usize) = if self.arch.c2 > 0 {
            conv2d_3x3_pad1_relu(
                &scratch.h1,
                self.arch.c1,
                &self.conv2_w,
                &self.conv2_b,
                self.arch.c2,
                w,
                &mut scratch.h2,
            );
            (&scratch.h2, self.arch.c2)
        } else {
            (&scratch.h1, self.arch.c1)
        };

        for o in 0..c_out {
            let plane = &h_final[o * cells..(o + 1) * cells];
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

        let mut out = self.fc_out_b;
        for (wt, &x) in self.fc_out_w.iter().zip(last_vec.iter()) {
            out += *wt * x;
        }
        out
    }
}

#[inline]
pub fn encode_state(state: &GameState, acting_seat: u8, buf: &mut [f32]) {
    let cells = state.cfg.cells();
    let cap = state.cfg.cap_height as usize;
    let k = state.cfg.units_per_player;
    buf.fill(0.0);
    for idx in 0..cells {
        let h = state.heights[idx] as usize;
        buf[h * cells + idx] = 1.0;
    }
    let ch_me = cap + 1;
    let ch_partner = cap + 2;
    let ch_next_opp = cap + 3;
    let ch_far_opp = cap + 4;
    let seats = [
        (acting_seat as usize, ch_me),
        (partner_of(acting_seat) as usize, ch_partner),
        (next_opp_of(acting_seat) as usize, ch_next_opp),
        (far_opp_of(acting_seat) as usize, ch_far_opp),
    ];
    for (seat, ch) in seats {
        for u in 0..k {
            buf[ch * cells + state.units[seat][u] as usize] = 1.0;
        }
    }
}

fn conv2d_3x3_pad1_relu(
    input: &[f32],
    c_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    w: usize,
    out: &mut [f32],
) {
    let cells = w * w;
    for (o, &b) in bias.iter().enumerate().take(c_out) {
        let o_w_base = o * c_in * 9;
        let o_out_base = o * cells;
        for r in 0..w {
            let r_start = if r == 0 { 1usize } else { 0usize };
            let r_end = if r + 1 == w { 2usize } else { 3usize };
            for c in 0..w {
                let c_start = if c == 0 { 1usize } else { 0usize };
                let c_end = if c + 1 == w { 2usize } else { 3usize };
                let mut acc = b;
                for i in 0..c_in {
                    let w_base = o_w_base + i * 9;
                    let x_base = i * cells;
                    for kr in r_start..r_end {
                        let rr = r + kr - 1;
                        let x_row = x_base + rr * w;
                        let w_row = w_base + kr * 3;
                        for kc in c_start..c_end {
                            let cc = c + kc - 1;
                            acc += weight[w_row + kc] * input[x_row + cc];
                        }
                    }
                }
                out[o_out_base + r * w + c] = if acc > 0.0 { acc } else { 0.0 };
            }
        }
    }
}

fn compress_xz_size(data: &[u8]) -> Result<usize, String> {
    let py_code = "import sys, lzma; sys.stdout.buffer.write(lzma.compress(sys.stdin.buffer.read(), format=lzma.FORMAT_XZ, preset=6))";
    let mut child = Command::new("python3")
        .args(["-c", py_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch python3 for lzma: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(data)
            .map_err(|e| format!("failed piping weights to python3: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on python3: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "lzma failed: {}",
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
        return Err(format!("non-finite f32 in {ctx}"));
    }
    Ok(f)
}

fn parse_tensor_1d(v: &JsonValue, len: usize, name: &str) -> Result<Vec<f32>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{name} must be 1D array len {len}"))?;
    if arr.len() != len {
        return Err(format!("{name} len {}, expected {len}", arr.len()));
    }
    arr.iter().map(|x| parse_f32(x, name)).collect()
}

fn parse_tensor_2d(v: &JsonValue, shape: [usize; 2], name: &str) -> Result<Vec<f32>, String> {
    let d0 = v
        .as_array()
        .ok_or_else(|| format!("{name} must be 2D array {shape:?}"))?;
    if d0.len() != shape[0] {
        return Err(format!("{name} dim0 {}, expected {}", d0.len(), shape[0]));
    }
    let mut out = Vec::with_capacity(shape[0] * shape[1]);
    for row in d0 {
        let d1 = row.as_array().ok_or_else(|| format!("{name} row"))?;
        if d1.len() != shape[1] {
            return Err(format!("{name} dim1 {}, expected {}", d1.len(), shape[1]));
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
        .ok_or_else(|| format!("{name} must be 4D array {shape:?}"))?;
    if d0.len() != shape[0] {
        return Err(format!("{name} dim0 {}, expected {}", d0.len(), shape[0]));
    }
    let mut out = Vec::with_capacity(shape[0] * shape[1] * shape[2] * shape[3]);
    for a1 in d0 {
        let d1 = a1.as_array().ok_or_else(|| format!("{name} d1"))?;
        if d1.len() != shape[1] {
            return Err(format!("{name} dim1 {}, expected {}", d1.len(), shape[1]));
        }
        for a2 in d1 {
            let d2 = a2.as_array().ok_or_else(|| format!("{name} d2"))?;
            if d2.len() != shape[2] {
                return Err(format!("{name} dim2 {}, expected {}", d2.len(), shape[2]));
            }
            for a3 in d2 {
                let d3 = a3.as_array().ok_or_else(|| format!("{name} d3"))?;
                if d3.len() != shape[3] {
                    return Err(format!("{name} dim3 {}, expected {}", d3.len(), shape[3]));
                }
                for item in d3 {
                    out.push(parse_f32(item, name)?);
                }
            }
        }
    }
    Ok(out)
}
