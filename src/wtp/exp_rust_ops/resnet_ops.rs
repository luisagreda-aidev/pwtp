use std::slice;
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

// Lightweight persistent thread pool (0 spin when idle, ~5 us dispatch)
struct Job {
    func: fn(usize, usize, usize),
    arg: usize,
    total_tasks: usize,
}

struct PoolState {
    gen: u64,
    remaining: usize,
    job: Option<Job>,
}

struct ThreadPool {
    n_workers: usize,
    shared: std::sync::Arc<(Mutex<PoolState>, Condvar, Condvar)>,
}

impl ThreadPool {
    fn new(n_workers: usize) -> Self {
        let shared = std::sync::Arc::new((
            Mutex::new(PoolState {
                gen: 0,
                remaining: 0,
                job: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        for tid in 1..n_workers {
            let sh = shared.clone();
            thread::spawn(move || {
                let (lock, work_cv, done_cv) = &*sh;
                let mut last_gen = 0u64;
                loop {
                    let (func, arg, total_tasks) = {
                        let mut st = lock.lock().unwrap();
                        while st.gen == last_gen {
                            st = work_cv.wait(st).unwrap();
                        }
                        last_gen = st.gen;
                        let j = st.job.as_ref().unwrap();
                        (j.func, j.arg, j.total_tasks)
                    };
                    if tid < total_tasks {
                        func(tid, total_tasks, arg);
                    }
                    let mut st = lock.lock().unwrap();
                    st.remaining -= 1;
                    if st.remaining == 0 {
                        done_cv.notify_one();
                    }
                }
            });
        }
        Self { n_workers, shared }
    }

    fn run(&self, n_threads: usize, func: fn(usize, usize, usize), arg: usize) {
        let nt = n_threads.max(1).min(self.n_workers);
        if nt <= 1 {
            func(0, 1, arg);
            return;
        }
        let (lock, work_cv, done_cv) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.job = Some(Job {
                func,
                arg,
                total_tasks: nt,
            });
            st.remaining = self.n_workers - 1;
            st.gen += 1;
            work_cv.notify_all();
        }
        func(0, nt, arg);
        let mut st = lock.lock().unwrap();
        while st.remaining > 0 {
            st = done_cv.wait(st).unwrap();
        }
    }
}

static POOL: OnceLock<ThreadPool> = OnceLock::new();

fn get_pool() -> &'static ThreadPool {
    POOL.get_or_init(|| {
        let n = thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(12);
        ThreadPool::new(n)
    })
}

const MAX_STACK_C: usize = 256;
const MAX_THREADS: usize = 12;

// ============================================================================
// 1. Fused Channel-RMSNorm (+ optional LeakyReLU) Forward in NHWC
// ============================================================================

struct RmsLreluFwdArgs {
    z: *const f32,
    n_out: *mut f32,
    a_out: *mut f32,
    inv_rms: *mut f32,
    n_pix: usize,
    c: usize,
    neg_slope: f32,
    eps: f32,
}

fn rms_lrelu_fwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const RmsLreluFwdArgs);
        let chunk = (a.n_pix + nt - 1) / nt;
        let p_start = (tid * chunk).min(a.n_pix);
        let p_end = (p_start + chunk).min(a.n_pix);
        let c = a.c;
        let inv_c = 1.0f32 / (c as f32);
        let eps = a.eps;
        let slope = a.neg_slope;
        let has_act = !a.a_out.is_null();

        if has_act {
            for p in p_start..p_end {
                let off = p * c;
                let zs = slice::from_raw_parts(a.z.add(off), c);
                let ns = slice::from_raw_parts_mut(a.n_out.add(off), c);
                let acts = slice::from_raw_parts_mut(a.a_out.add(off), c);
                let mut sum_sq = 0.0f32;
                for &v in zs {
                    sum_sq += v * v;
                }
                let ir = 1.0f32 / (sum_sq * inv_c + eps).sqrt();
                *a.inv_rms.add(p) = ir;
                for i in 0..c {
                    let nv = zs[i] * ir;
                    ns[i] = nv;
                    acts[i] = if nv >= 0.0 { nv } else { nv * slope };
                }
            }
        } else {
            for p in p_start..p_end {
                let off = p * c;
                let zs = slice::from_raw_parts(a.z.add(off), c);
                let ns = slice::from_raw_parts_mut(a.n_out.add(off), c);
                let mut sum_sq = 0.0f32;
                for &v in zs {
                    sum_sq += v * v;
                }
                let ir = 1.0f32 / (sum_sq * inv_c + eps).sqrt();
                *a.inv_rms.add(p) = ir;
                for i in 0..c {
                    ns[i] = zs[i] * ir;
                }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn rmsnorm_lrelu_fwd_nhwc(
    z: *const f32,
    n_out: *mut f32,
    a_out: *mut f32,
    inv_rms: *mut f32,
    n_pix: usize,
    c: usize,
    neg_slope: f32,
    eps: f32,
    n_threads: usize,
) {
    let args = RmsLreluFwdArgs {
        z,
        n_out,
        a_out,
        inv_rms,
        n_pix,
        c,
        neg_slope,
        eps,
    };
    get_pool().run(n_threads, rms_lrelu_fwd_worker, &args as *const _ as usize);
}

// ============================================================================
// 2. Fused Channel-RMSNorm + Residual Add Forward in NHWC: n = RMSNorm(z), y = skip + n
// ============================================================================

struct RmsAddFwdArgs {
    z: *const f32,
    skip: *const f32,
    n_out: *mut f32,
    y_out: *mut f32,
    inv_rms: *mut f32,
    n_pix: usize,
    c: usize,
    eps: f32,
}

fn rms_add_fwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const RmsAddFwdArgs);
        let chunk = (a.n_pix + nt - 1) / nt;
        let p_start = (tid * chunk).min(a.n_pix);
        let p_end = (p_start + chunk).min(a.n_pix);
        let c = a.c;
        let inv_c = 1.0f32 / (c as f32);
        let eps = a.eps;

        for p in p_start..p_end {
            let off = p * c;
            let zs = slice::from_raw_parts(a.z.add(off), c);
            let sk = slice::from_raw_parts(a.skip.add(off), c);
            let ns = slice::from_raw_parts_mut(a.n_out.add(off), c);
            let ys = slice::from_raw_parts_mut(a.y_out.add(off), c);
            let mut sum_sq = 0.0f32;
            for &v in zs {
                sum_sq += v * v;
            }
            let ir = 1.0f32 / (sum_sq * inv_c + eps).sqrt();
            *a.inv_rms.add(p) = ir;
            for i in 0..c {
                let nv = zs[i] * ir;
                ns[i] = nv;
                ys[i] = sk[i] + nv;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn rmsnorm_add_fwd_nhwc(
    z: *const f32,
    skip: *const f32,
    n_out: *mut f32,
    y_out: *mut f32,
    inv_rms: *mut f32,
    n_pix: usize,
    c: usize,
    eps: f32,
    n_threads: usize,
) {
    let args = RmsAddFwdArgs {
        z,
        skip,
        n_out,
        y_out,
        inv_rms,
        n_pix,
        c,
        eps,
    };
    get_pool().run(n_threads, rms_add_fwd_worker, &args as *const _ as usize);
}

// ============================================================================
// 3. Fused MaxPool2x2 (stride 2) + LeakyReLU Forward in NHWC (u8 indices!)
// ============================================================================

struct MaxPoolLreluFwdArgs {
    y: *const f32,
    pz_out: *mut f32,
    h_out: *mut f32,
    idx_out: *mut u8,
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    neg_slope: f32,
}

fn maxpool_lrelu_fwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const MaxPoolLreluFwdArgs);
        let ho = a.h / 2;
        let wo = a.w / 2;
        let total_rows = a.b * ho;
        let chunk = (total_rows + nt - 1) / nt;
        let r_start = (tid * chunk).min(total_rows);
        let r_end = (r_start + chunk).min(total_rows);
        let w = a.w;
        let c = a.c;
        let slope = a.neg_slope;

        for row in r_start..r_end {
            let bi = row / ho;
            let hy = row % ho;
            let y_base0 = (bi * a.h + hy * 2) * w * c;
            let y_base1 = y_base0 + w * c;
            let o_base = row * wo * c;

            for wx in 0..wo {
                let p00 = slice::from_raw_parts(a.y.add(y_base0 + (wx * 2) * c), c);
                let p01 = slice::from_raw_parts(a.y.add(y_base0 + (wx * 2 + 1) * c), c);
                let p10 = slice::from_raw_parts(a.y.add(y_base1 + (wx * 2) * c), c);
                let p11 = slice::from_raw_parts(a.y.add(y_base1 + (wx * 2 + 1) * c), c);
                let pzo = slice::from_raw_parts_mut(a.pz_out.add(o_base + wx * c), c);
                let ho_s = slice::from_raw_parts_mut(a.h_out.add(o_base + wx * c), c);
                let idx = slice::from_raw_parts_mut(a.idx_out.add(o_base + wx * c), c);

                for i in 0..c {
                    let v00 = p00[i];
                    let v01 = p01[i];
                    let v10 = p10[i];
                    let v11 = p11[i];
                    let (mut m, mut id) = if v01 > v00 { (v01, 1u8) } else { (v00, 0u8) };
                    if v10 > m {
                        m = v10;
                        id = 2u8;
                    }
                    if v11 > m {
                        m = v11;
                        id = 3u8;
                    }
                    pzo[i] = m;
                    ho_s[i] = if m >= 0.0 { m } else { m * slope };
                    idx[i] = id;
                }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn maxpool2x2_lrelu_fwd_nhwc(
    y: *const f32,
    pz_out: *mut f32,
    h_out: *mut f32,
    idx_out: *mut u8,
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    neg_slope: f32,
    n_threads: usize,
) {
    let args = MaxPoolLreluFwdArgs {
        y,
        pz_out,
        h_out,
        idx_out,
        b,
        h,
        w,
        c,
        neg_slope,
    };
    get_pool().run(n_threads, maxpool_lrelu_fwd_worker, &args as *const _ as usize);
}

// ============================================================================
// 4. Fused LeakyReLU Gate (+ optional DTP secant) + MaxUnpool2x2 Backward in NHWC
// ============================================================================

struct LreluMaxUnpoolBwdArgs {
    dh: *const f32,
    pz: *const f32,
    idx: *const u8,
    dy_out: *mut f32,
    b: usize,
    ho: usize,
    wo: usize,
    c: usize,
    neg_slope: f32,
    dtp_eps: f32,
}

#[inline(always)]
fn lrelu_secant(dh: f32, pre: f32, slope: f32, dtp_eps: f32, inv_eps: f32) -> f32 {
    let p0 = if pre >= 0.0 { pre } else { pre * slope };
    let shifted = pre - dtp_eps * dh;
    let p1 = if shifted >= 0.0 { shifted } else { shifted * slope };
    (p0 - p1) * inv_eps
}

fn lrelu_maxunpool_bwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const LreluMaxUnpoolBwdArgs);
        let total_rows = a.b * a.ho;
        let chunk = (total_rows + nt - 1) / nt;
        let r_start = (tid * chunk).min(total_rows);
        let r_end = (r_start + chunk).min(total_rows);
        let ho = a.ho;
        let wo = a.wo;
        let w = wo * 2;
        let h = ho * 2;
        let c = a.c;
        let slope = a.neg_slope;
        let eps = a.dtp_eps;
        let use_dtp = eps > 0.0;
        let inv_eps = if use_dtp { 1.0f32 / eps } else { 0.0 };

        for row in r_start..r_end {
            let bi = row / ho;
            let hy = row % ho;
            let i_base = row * wo * c;
            let y_base0 = (bi * h + hy * 2) * w * c;
            let y_base1 = y_base0 + w * c;

            for wx in 0..wo {
                let dhs = slice::from_raw_parts(a.dh.add(i_base + wx * c), c);
                let pzs = slice::from_raw_parts(a.pz.add(i_base + wx * c), c);
                let ids = slice::from_raw_parts(a.idx.add(i_base + wx * c), c);

                let o00 = slice::from_raw_parts_mut(a.dy_out.add(y_base0 + (wx * 2) * c), c);
                let o01 = slice::from_raw_parts_mut(a.dy_out.add(y_base0 + (wx * 2 + 1) * c), c);
                let o10 = slice::from_raw_parts_mut(a.dy_out.add(y_base1 + (wx * 2) * c), c);
                let o11 = slice::from_raw_parts_mut(a.dy_out.add(y_base1 + (wx * 2 + 1) * c), c);

                if !use_dtp {
                    for i in 0..c {
                        let g = if pzs[i] >= 0.0 { dhs[i] } else { dhs[i] * slope };
                        let id = ids[i];
                        o00[i] = if id == 0 { g } else { 0.0 };
                        o01[i] = if id == 1 { g } else { 0.0 };
                        o10[i] = if id == 2 { g } else { 0.0 };
                        o11[i] = if id == 3 { g } else { 0.0 };
                    }
                } else {
                    for i in 0..c {
                        let g = lrelu_secant(dhs[i], pzs[i], slope, eps, inv_eps);
                        let id = ids[i];
                        o00[i] = if id == 0 { g } else { 0.0 };
                        o01[i] = if id == 1 { g } else { 0.0 };
                        o10[i] = if id == 2 { g } else { 0.0 };
                        o11[i] = if id == 3 { g } else { 0.0 };
                    }
                }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn lrelu_maxunpool2x2_bwd_nhwc(
    dh: *const f32,
    pz: *const f32,
    idx: *const u8,
    dy_out: *mut f32,
    b: usize,
    ho: usize,
    wo: usize,
    c: usize,
    neg_slope: f32,
    dtp_eps: f32,
    n_threads: usize,
) {
    let args = LreluMaxUnpoolBwdArgs {
        dh,
        pz,
        idx,
        dy_out,
        b,
        ho,
        wo,
        c,
        neg_slope,
        dtp_eps,
    };
    get_pool().run(n_threads, lrelu_maxunpool_bwd_worker, &args as *const _ as usize);
}

// ============================================================================
// 5. Stack-Resident Single-Pass (optional LeakyReLU gate) + Channel-RMSNorm Proj + Bias Sum
// ============================================================================

struct LreluRmsProjBwdArgs {
    dy: *const f32,
    n: *const f32,
    inv_rms: *const f32,
    dz_out: *mut f32,
    gb_partials: *mut f32,
    n_pix: usize,
    c: usize,
    neg_slope: f32,
    dtp_eps: f32,
    rms_dtp_eps: f32,
    use_lrelu: i32,
}

fn lrelu_rms_proj_bwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const LreluRmsProjBwdArgs);
        let chunk = (a.n_pix + nt - 1) / nt;
        let p_start = (tid * chunk).min(a.n_pix);
        let p_end = (p_start + chunk).min(a.n_pix);
        let c = a.c;
        let inv_c = 1.0f32 / (c as f32);
        let slope = a.neg_slope;
        let dtp_eps = a.dtp_eps;
        let rms_dtp = a.rms_dtp_eps;
        let do_lrelu = a.use_lrelu != 0;

        let mut gb_acc = [0.0f32; MAX_STACK_C];
        let mut tmp = [0.0f32; MAX_STACK_C];

        if rms_dtp <= 0.0 {
            if !do_lrelu {
                for p in p_start..p_end {
                    let off = p * c;
                    let dys = slice::from_raw_parts(a.dy.add(off), c);
                    let ns = slice::from_raw_parts(a.n.add(off), c);
                    let dzs = slice::from_raw_parts_mut(a.dz_out.add(off), c);
                    let ir = *a.inv_rms.add(p);
                    let mut dot = 0.0f32;
                    for i in 0..c {
                        dot += dys[i] * ns[i];
                    }
                    let dm = dot * inv_c;
                    for i in 0..c {
                        let v = (dys[i] - ns[i] * dm) * ir;
                        dzs[i] = v;
                        gb_acc[i] += v;
                    }
                }
            } else if dtp_eps <= 0.0 {
                // Fast exact path: keep gated values in stack L1 array `tmp` (single DRAM write to `dzs`!)
                for p in p_start..p_end {
                    let off = p * c;
                    let dys = slice::from_raw_parts(a.dy.add(off), c);
                    let ns = slice::from_raw_parts(a.n.add(off), c);
                    let dzs = slice::from_raw_parts_mut(a.dz_out.add(off), c);
                    let ir = *a.inv_rms.add(p);
                    let mut dot = 0.0f32;
                    for i in 0..c {
                        let nv = ns[i];
                        let g = if nv >= 0.0 { dys[i] } else { dys[i] * slope };
                        tmp[i] = g;
                        dot += g * nv;
                    }
                    let dm = dot * inv_c;
                    for i in 0..c {
                        let v = (tmp[i] - ns[i] * dm) * ir;
                        dzs[i] = v;
                        gb_acc[i] += v;
                    }
                }
            } else {
                let inv_eps = 1.0f32 / dtp_eps;
                for p in p_start..p_end {
                    let off = p * c;
                    let dys = slice::from_raw_parts(a.dy.add(off), c);
                    let ns = slice::from_raw_parts(a.n.add(off), c);
                    let dzs = slice::from_raw_parts_mut(a.dz_out.add(off), c);
                    let ir = *a.inv_rms.add(p);
                    let mut dot = 0.0f32;
                    for i in 0..c {
                        let nv = ns[i];
                        let g = lrelu_secant(dys[i], nv, slope, dtp_eps, inv_eps);
                        tmp[i] = g;
                        dot += g * nv;
                    }
                    let dm = dot * inv_c;
                    for i in 0..c {
                        let v = (tmp[i] - ns[i] * dm) * ir;
                        dzs[i] = v;
                        gb_acc[i] += v;
                    }
                }
            }
        } else {
            // Geodesic DTP projection on RMSNorm sphere
            let inv_re = 1.0f32 / rms_dtp;
            let use_dtp = dtp_eps > 0.0;
            let inv_eps = if use_dtp { 1.0f32 / dtp_eps } else { 0.0 };
            for p in p_start..p_end {
                let off = p * c;
                let dys = slice::from_raw_parts(a.dy.add(off), c);
                let ns = slice::from_raw_parts(a.n.add(off), c);
                let dzs = slice::from_raw_parts_mut(a.dz_out.add(off), c);
                let ir = *a.inv_rms.add(p);
                let mut sq_t = 0.0f32;
                if !do_lrelu {
                    for i in 0..c {
                        let t = ns[i] - rms_dtp * dys[i];
                        tmp[i] = t;
                        sq_t += t * t;
                    }
                } else if !use_dtp {
                    for i in 0..c {
                        let nv = ns[i];
                        let g = if nv >= 0.0 { dys[i] } else { dys[i] * slope };
                        let t = nv - rms_dtp * g;
                        tmp[i] = t;
                        sq_t += t * t;
                    }
                } else {
                    for i in 0..c {
                        let nv = ns[i];
                        let g = lrelu_secant(dys[i], nv, slope, dtp_eps, inv_eps);
                        let t = nv - rms_dtp * g;
                        tmp[i] = t;
                        sq_t += t * t;
                    }
                }
                let ir_t = 1.0f32 / (sq_t * inv_c + 1e-5f32).sqrt();
                let sc = inv_re * ir;
                for i in 0..c {
                    let v = (ns[i] - tmp[i] * ir_t) * sc;
                    dzs[i] = v;
                    gb_acc[i] += v;
                }
            }
        }

        let gb_loc = slice::from_raw_parts_mut(a.gb_partials.add(tid * c), c);
        gb_loc.copy_from_slice(&gb_acc[..c]);
    }
}

#[no_mangle]
pub extern "C" fn lrelu_rmsnorm_proj_bwd_nhwc(
    dy: *const f32,
    n: *const f32,
    inv_rms: *const f32,
    dz_out: *mut f32,
    gb_out: *mut f32,
    n_pix: usize,
    c: usize,
    neg_slope: f32,
    dtp_eps: f32,
    rms_dtp_eps: f32,
    use_lrelu: i32,
    n_threads: usize,
) {
    let pool = get_pool();
    let nt = n_threads.max(1).min(pool.n_workers).min(MAX_THREADS);
    let mut partials = [0.0f32; MAX_THREADS * MAX_STACK_C];
    let args = LreluRmsProjBwdArgs {
        dy,
        n,
        inv_rms,
        dz_out,
        gb_partials: partials.as_mut_ptr(),
        n_pix,
        c,
        neg_slope,
        dtp_eps,
        rms_dtp_eps,
        use_lrelu,
    };
    pool.run(nt, lrelu_rms_proj_bwd_worker, &args as *const _ as usize);
    unsafe {
        let gbo = slice::from_raw_parts_mut(gb_out, c);
        for i in 0..c {
            let mut s = 0.0f32;
            for t in 0..nt {
                s += partials[t * c + i];
            }
            gbo[i] = s;
        }
    }
}

// ============================================================================
// 6. Ultra-Fast NHWC 3x3 pad=1 im2col (3*Ci contiguous memcpy for interior pixels!)
// ============================================================================

struct Im2ColArgs {
    x: *const f32,
    col: *mut f32,
    b_count: usize,
    h: usize,
    w: usize,
    c_in: usize,
}

fn im2col_3x3_nhwc_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const Im2ColArgs);
        let total_rows = a.b_count * a.h;
        let chunk = (total_rows + nt - 1) / nt;
        let r_start = (tid * chunk).min(total_rows);
        let r_end = (r_start + chunk).min(total_rows);
        let h = a.h;
        let w = a.w;
        let ci = a.c_in;
        let ci3 = 3 * ci;
        let row_stride_col = 9 * ci;
        let row_stride_x = w * ci;

        for row in r_start..r_end {
            let bi = row / h;
            let hy = row % h;
            let x_b_base = bi * h * row_stride_x;

            let has_top = hy > 0;
            let has_bot = hy + 1 < h;
            let y_top = if has_top { x_b_base + (hy - 1) * row_stride_x } else { 0 };
            let y_mid = x_b_base + hy * row_stride_x;
            let y_bot = if has_bot { x_b_base + (hy + 1) * row_stride_x } else { 0 };

            let col_row_base = row * w * row_stride_col;

            // Left border pixel wx = 0
            {
                let dst = slice::from_raw_parts_mut(a.col.add(col_row_base), row_stride_col);
                // Top row (kh=0)
                if has_top {
                    dst[0..ci].fill(0.0);
                    let src = slice::from_raw_parts(a.x.add(y_top), 2 * ci);
                    dst[ci..ci3].copy_from_slice(src);
                } else {
                    dst[0..ci3].fill(0.0);
                }
                // Mid row (kh=1)
                dst[ci3..ci3 + ci].fill(0.0);
                let src_m = slice::from_raw_parts(a.x.add(y_mid), 2 * ci);
                dst[ci3 + ci..2 * ci3].copy_from_slice(src_m);
                // Bot row (kh=2)
                if has_bot {
                    dst[2 * ci3..2 * ci3 + ci].fill(0.0);
                    let src_b = slice::from_raw_parts(a.x.add(y_bot), 2 * ci);
                    dst[2 * ci3 + ci..row_stride_col].copy_from_slice(src_b);
                } else {
                    dst[2 * ci3..row_stride_col].fill(0.0);
                }
            }

            // Interior pixels wx = 1 .. w-1: ONLY 3 contiguous 3*Ci copies per pixel!
            for wx in 1..(w - 1) {
                let dst = slice::from_raw_parts_mut(a.col.add(col_row_base + wx * row_stride_col), row_stride_col);
                let x_off = (wx - 1) * ci;
                if has_top {
                    let src = slice::from_raw_parts(a.x.add(y_top + x_off), ci3);
                    dst[0..ci3].copy_from_slice(src);
                } else {
                    dst[0..ci3].fill(0.0);
                }
                let src_m = slice::from_raw_parts(a.x.add(y_mid + x_off), ci3);
                dst[ci3..2 * ci3].copy_from_slice(src_m);
                if has_bot {
                    let src_b = slice::from_raw_parts(a.x.add(y_bot + x_off), ci3);
                    dst[2 * ci3..row_stride_col].copy_from_slice(src_b);
                } else {
                    dst[2 * ci3..row_stride_col].fill(0.0);
                }
            }

            // Right border pixel wx = w - 1
            if w > 1 {
                let wx = w - 1;
                let dst = slice::from_raw_parts_mut(a.col.add(col_row_base + wx * row_stride_col), row_stride_col);
                let x_off = (wx - 1) * ci;
                if has_top {
                    let src = slice::from_raw_parts(a.x.add(y_top + x_off), 2 * ci);
                    dst[0..2 * ci].copy_from_slice(src);
                    dst[2 * ci..ci3].fill(0.0);
                } else {
                    dst[0..ci3].fill(0.0);
                }
                let src_m = slice::from_raw_parts(a.x.add(y_mid + x_off), 2 * ci);
                dst[ci3..ci3 + 2 * ci].copy_from_slice(src_m);
                dst[ci3 + 2 * ci..2 * ci3].fill(0.0);
                if has_bot {
                    let src_b = slice::from_raw_parts(a.x.add(y_bot + x_off), 2 * ci);
                    dst[2 * ci3..2 * ci3 + 2 * ci].copy_from_slice(src_b);
                    dst[2 * ci3 + 2 * ci..row_stride_col].fill(0.0);
                } else {
                    dst[2 * ci3..row_stride_col].fill(0.0);
                }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn im2col_3x3_nhwc(
    x: *const f32,
    col_out: *mut f32,
    b_count: usize,
    h: usize,
    w: usize,
    c_in: usize,
    n_threads: usize,
) {
    let args = Im2ColArgs {
        x,
        col: col_out,
        b_count,
        h,
        w,
        c_in,
    };
    get_pool().run(n_threads, im2col_3x3_nhwc_worker, &args as *const _ as usize);
}

// ============================================================================
// 7. Standalone LeakyReLU Gate Backward (for non-pooled block 3)
// ============================================================================

struct LreluBwdArgs {
    dh: *const f32,
    pre: *const f32,
    out: *mut f32,
    n: usize,
    neg_slope: f32,
    dtp_eps: f32,
}

fn lrelu_bwd_worker(tid: usize, nt: usize, arg_ptr: usize) {
    unsafe {
        let a = &*(arg_ptr as *const LreluBwdArgs);
        let chunk = (a.n + nt - 1) / nt;
        let s = (tid * chunk).min(a.n);
        let e = (s + chunk).min(a.n);
        let dh = slice::from_raw_parts(a.dh.add(s), e - s);
        let pre = slice::from_raw_parts(a.pre.add(s), e - s);
        let out = slice::from_raw_parts_mut(a.out.add(s), e - s);
        let slope = a.neg_slope;
        let eps = a.dtp_eps;
        if eps <= 0.0 {
            for i in 0..(e - s) {
                out[i] = if pre[i] >= 0.0 { dh[i] } else { dh[i] * slope };
            }
        } else {
            let inv_eps = 1.0f32 / eps;
            for i in 0..(e - s) {
                out[i] = lrelu_secant(dh[i], pre[i], slope, eps, inv_eps);
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn lrelu_bwd_flat(
    dh: *const f32,
    pre: *const f32,
    out: *mut f32,
    n: usize,
    neg_slope: f32,
    dtp_eps: f32,
    n_threads: usize,
) {
    let args = LreluBwdArgs {
        dh,
        pre,
        out,
        n,
        neg_slope,
        dtp_eps,
    };
    get_pool().run(n_threads, lrelu_bwd_worker, &args as *const _ as usize);
}
