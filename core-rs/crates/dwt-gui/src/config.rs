//! GUI settings persisted as `config.toml`.
//!
//! Keys intentionally match the Python front end's `_collect` dictionary so a
//! settings file can be exchanged between the two implementations.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use dwt_backend::JobConfig;

#[derive(Debug, Clone)]
pub struct Params {
    pub photos: String,
    pub out: String,
    pub tag: String,
    pub a: String,
    pub rej_k: String,
    pub n_star: String,
    pub limit: String,
    pub crop: String,
    pub drizzle: bool,
    pub scale: String,
    pub pix: String,
    pub r_blur: String,
    pub bgdeg: String,
    pub r_mode: String,
    pub sharp_w: String,
    pub fwhm_max: String,
    pub xdrz: String,
    pub match_path: String,
    pub flux_pow: String,
    pub crop_cover: String,
    pub bg_r: String,
    /// 「输出网格」——唯一一个画布来源，取值二选一（见 `dwt_backend::canvas_spec`）：
    /// `5516×4408` ⇒ 画布就是这个尺寸；XISF 路径 ⇒ 画布就是该文件的像素栅格
    /// （等价 CLI `--frame` / `--canvas-from`，`s=1`、`ox=oy=0`）；空 ⇒ 自动。
    /// 与 Python `gui.py` 的 `输出网格` 一一对应，界面上不再有第二个参考框。
    pub frame: String,
    pub gpu: String,
    pub tune_a: String,
    pub native_1x: bool,
    pub aligned: bool,
    pub cfa: String,
    pub cfa_debayer: String,
    pub cfa_weights: String,
    pub cache: bool,
    pub cache_dir: String,
    pub rej_z: bool,
    pub max_share: String,
    pub ref_k: String,
    pub cfa_grid: String,
    pub cfa_align: String,
    pub jobs: String,
    pub cfa_ref: String,
    pub cfa_raw: String,
    pub rej_mode: String,
    pub kernel: String,
    pub psf_target: String,
    pub detail_snr: bool,
    pub rgb_balance: String,
    pub two_pass: bool,
    pub env_win_mult: String,
    pub env_eps: String,
    pub env_p: String,
    pub r_win: String,
    pub r_k: String,
    pub fwhm_search: String,
    pub star_grow_pct: String,
    pub r_floor: String,
    pub c_star: String,
    pub snr_clip: String,
    pub tune: String,
    pub tune_jobs: String,
    pub frames_dir: String,
    pub keep_frames: bool,
    pub sharp_tiles: String,
    pub center: String,
    pub cfa_drizzle: bool,
    pub cfa_drizzle_scale: String,
    pub ln: bool,
    pub match_scale: bool,
    pub pick: String,
    pub b: String,
    /// 内存预算（MB）：`0` = 自动。留空/0 时后端按可用内存自己决定
    /// 「分带行数 / 排异整幅还是分带 / 并发帧组 / 帧驻留还是落盘」。
    pub mem_budget: String,
    /// 累加画布向外扩的 halo（像素）：终校重采样落在框外的样本改吃 halo 里的真数据，
    /// 不再被 `refwarp::warp` clamp 成复制行/列。0 = 关（老行为）。
    pub edge_halo: String,
    /// 覆盖率内缩阈值（配合 `edge_trim`）：ncov 低于 `edge_cover × 中位` 的外圈才内缩。
    pub edge_cover: String,
    /// 是否按覆盖率裁掉不足的外圈。默认 false —— 成品必须与输出网格逐像素同尺寸。
    pub edge_trim: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            // The first-run values mirror gui.py's DEFAULTS.
            photos: r"G:\HFG1-2\calibrated".into(),
            out: r"G:\HFG1\drz".into(),
            tag: "drz".into(),
            a: "20".into(),
            rej_k: "3.5".into(),
            n_star: "120".into(),
            limit: "0".into(),
            crop: "0".into(),
            drizzle: true,
            scale: "2".into(),
            pix: "0.8".into(),
            r_blur: "0".into(),
            bgdeg: "1".into(),
            r_mode: "max".into(),
            sharp_w: String::new(),
            fwhm_max: String::new(),
            xdrz: String::new(),
            match_path: String::new(),
            flux_pow: "0.0".into(),
            crop_cover: "0.9".into(),
            bg_r: "0".into(),
            frame: String::new(),
            gpu: "auto".into(),
            tune_a: "10,14,20".into(),
            native_1x: false,
            aligned: false,
            cfa: "off".into(),
            cfa_debayer: "bilinear".into(),
            cfa_weights: "auto".into(),
            cache: true,
            cache_dir: String::new(),
            rej_z: true,
            max_share: "0.25".into(),
            ref_k: "0".into(),
            cfa_grid: "shared".into(),
            cfa_align: "auto".into(),
            jobs: "0".into(),
            cfa_ref: String::new(),
            cfa_raw: "auto".into(),
            rej_mode: "winsor".into(),
            kernel: "box".into(),
            psf_target: "50".into(),
            detail_snr: false,
            rgb_balance: "off".into(),
            two_pass: false,
            env_win_mult: "2.0".into(),
            env_eps: "16.0".into(),
            env_p: "1.0".into(),
            r_win: "0".into(),
            r_k: "3.0".into(),
            fwhm_search: "32".into(),
            star_grow_pct: "100".into(),
            r_floor: "0".into(),
            c_star: "64".into(),
            snr_clip: "3".into(),
            tune: "0".into(),
            tune_jobs: "2".into(),
            frames_dir: String::new(),
            keep_frames: false,
            sharp_tiles: "0".into(),
            center: String::new(),
            cfa_drizzle: false,
            cfa_drizzle_scale: "2".into(),
            ln: false,
            match_scale: false,
            pick: "H".into(),
            b: "2".into(),
            mem_budget: "0".into(),
            edge_halo: "32".into(),
            edge_cover: "0.95".into(),
            edge_trim: false,
        }
    }
}

/// 「输出网格」字段里是路径（彩色 master）还是尺寸文本？
pub fn looks_like_path(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    t.contains('\\')
        || t.contains('/')
        || t.contains(':')
        || t.ends_with(".xisf")
        || t.ends_with(".XISF")
        || t.ends_with(".fit")
        || t.ends_with(".fits")
}

/// 从参考产品路径里认出「这层网格是哪个通道的」。
///
/// 只认 WBPP / 本程序自己写进文件名的 `FILTER-<通道>` 标记（大小写都行），
/// 因为那是唯一稳定的约定；认不出来就返回 `None`，调用方据此**不**告警——
/// 宁可漏报也不要对着 `masterLight.xisf` 这种没通道名的文件瞎猜。
///
/// 例：`masterLight_BIN-1_2758x2204_EXPOSURE-1200.00s_FILTER-O_mono_drizzle_2x.xisf` → `Some("O")`
pub fn channel_of(path: &str) -> Option<String> {
    let t = path.trim();
    if t.is_empty() {
        return None;
    }
    // 只看文件名，避免目录名里恰好带 FILTER-。
    let name = t.rsplit(['/', '\\']).next().unwrap_or(t);
    let up = name.to_ascii_uppercase();
    let rest = match up.find("FILTER-").or_else(|| up.find("FILTER_")) {
        Some(i) => &up[i + 7..],
        None => return None,
    };
    let tok: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect();
    if tok.is_empty() {
        None
    } else {
        Some(tok)
    }
}

/// 解析 `5516×4408` / `5516x4408` / `5516X4408` / `5516*4408` → `(5516, 4408)`。
pub fn parse_grid(s: &str) -> Option<(usize, usize)> {
    let t = s.trim();
    let low = t.to_ascii_lowercase();
    for sep in ['×', 'x', '*', '╳'] {
        if let Some((a, b)) = low.split_once(sep) {
            let w: usize = a.trim().parse().ok()?;
            let h: usize = b.trim().parse().ok()?;
            if w >= 16 && h >= 16 {
                return Some((w, h));
            }
        }
    }
    None
}

impl Params {
    pub fn config_path() -> PathBuf {
        if let Ok(p) = std::env::var("DWT_CONFIG") {
            if !p.trim().is_empty() {
                return PathBuf::from(p);
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata).join("DWT_Drizzle").join("config.toml");
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                return dir.join("config.toml");
            }
        }
        PathBuf::from("config.toml")
    }

    pub fn load() -> (Self, Option<String>) {
        let path = Self::config_path();
        if !path.exists() {
            return (Self::default(), None);
        }
        match fs::read_to_string(&path) {
            Ok(text) => {
                // 2.7.137-D 合并 `frame_master` → `frame`：迁移前先把原文件原样
                // 留一份（用户设置了什么不能被这次改动吞掉），迁移后立刻回写，
                // 之后 `frame_master` 就不在文件里了。
                let legacy = text
                    .lines()
                    .any(|l| l.trim_start().starts_with("frame_master"));
                match Self::from_toml(&text) {
                    Ok(p) => {
                        let mut note = format!("已载入设置：{}", path.display());
                        if legacy {
                            let bak = PathBuf::from("H:/Temp/config_pre_unify.toml");
                            if let Some(dir) = bak.parent() {
                                let _ = fs::create_dir_all(dir);
                            }
                            let _ = fs::write(&bak, text.as_bytes());
                            note.push_str(match p.save() {
                                Ok(_) => "（输出网格已合并参考 master，原文件备份在 H:/Temp/config_pre_unify.toml）",
                                Err(_) => "（提示：设置未能回写，本次仍按合并后的值运行）",
                            });
                        }
                        (p, Some(note))
                    }
                    Err(e) => (Self::default(), Some(format!("读取 {} 失败（使用默认值）：{e}", path.display()))),
                }
            }
            Err(e) => (Self::default(), Some(format!("读取 {} 失败（使用默认值）：{e}", path.display()))),
        }
    }

    pub fn save(&self) -> Result<PathBuf, String> {
        let path = Self::config_path();
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("创建设置目录失败: {e}"))?;
        }
        let text = self.to_toml().map_err(|e| format!("序列化设置失败: {e}"))?;
        fs::write(&path, text).map_err(|e| format!("写设置失败: {e}"))?;
        Ok(path)
    }

    pub fn from_toml(text: &str) -> Result<Self, String> {
        let table: toml::Table = toml::from_str(text).map_err(|e| e.to_string())?;
        let mut p = Self::default();
        p.apply_table(&table);
        // 2.7.137-D：`frame_master` 这个键没了——「输出网格」一个框同时接受
        // `宽×高` 和参考 master 路径，跟 Python 版一样只有一处填画布来源。
        // 老配置把 master 路径单独存在 `frame_master` 里，这里并进 `frame`：
        //   · `frame` 已经是路径 ⇒ 保留它（用户最近一次填的就是它）；
        //   · 否则 `frame_master` 非空 ⇒ 路径优先，搬进 `frame`（路径能对齐
        //     WBPP 参考栅格，`5516×4408` 只是同一件事的手抄版）；
        //   · 两者都空 ⇒ 留空（自动）。
        if !looks_like_path(&p.frame) {
            if let Some(toml::Value::String(old)) = table.get("frame_master") {
                let old = old.trim();
                if !old.is_empty() {
                    p.frame = old.to_string();
                }
            }
        }
        Ok(p)
    }

    fn apply_table(&mut self, t: &toml::Table) {
        let get = |k: &str| -> Option<String> {
            t.get(k).map(|v| match v {
                toml::Value::String(s) => s.clone(),
                toml::Value::Boolean(b) => if *b { "1".into() } else { "0".into() },
                toml::Value::Integer(i) => i.to_string(),
                toml::Value::Float(f) => f.to_string(),
                other => other.to_string(),
            })
        };
        let get_bool = |k: &str, d: bool| -> bool {
            match get(k).map(|v| v.to_ascii_lowercase()) {
                Some(v) => matches!(v.as_str(), "1" | "true" | "yes" | "on"),
                None => d,
            }
        };
        let str_fields: [(&str, &mut String); 49] = [
            ("photos", &mut self.photos),
            ("out", &mut self.out),
            ("tag", &mut self.tag),
            ("A", &mut self.a),
            ("rej_k", &mut self.rej_k),
            ("n_star", &mut self.n_star),
            ("limit", &mut self.limit),
            ("crop", &mut self.crop),
            ("scale", &mut self.scale),
            ("pix", &mut self.pix),
            ("r_blur", &mut self.r_blur),
            ("bgdeg", &mut self.bgdeg),
            ("r_mode", &mut self.r_mode),
            ("sharp_w", &mut self.sharp_w),
            ("fwhm_max", &mut self.fwhm_max),
            ("xdrz", &mut self.xdrz),
            ("match", &mut self.match_path),
            ("flux_pow", &mut self.flux_pow),
            ("crop_cover", &mut self.crop_cover),
            ("bg_r", &mut self.bg_r),
            ("frame", &mut self.frame),
            ("gpu", &mut self.gpu),
            ("tune_a", &mut self.tune_a),
            ("cache_dir", &mut self.cache_dir),
            ("cfa", &mut self.cfa),
            ("cfa_debayer", &mut self.cfa_debayer),
            ("cfa_weights", &mut self.cfa_weights),
            ("max_share", &mut self.max_share),
            ("ref_k", &mut self.ref_k),
            ("cfa_grid", &mut self.cfa_grid),
            ("cfa_align", &mut self.cfa_align),
            ("jobs", &mut self.jobs),
            ("cfa_ref", &mut self.cfa_ref),
            ("cfa_raw", &mut self.cfa_raw),
            ("rej_mode", &mut self.rej_mode),
            ("kernel", &mut self.kernel),
            ("psf_target", &mut self.psf_target),
            ("rgb_balance", &mut self.rgb_balance),
            ("env_win_mult", &mut self.env_win_mult),
            ("env_eps", &mut self.env_eps),
            ("env_p", &mut self.env_p),
            ("r_win", &mut self.r_win),
            ("r_k", &mut self.r_k),
            ("fwhm_search", &mut self.fwhm_search),
            ("star_grow_pct", &mut self.star_grow_pct),
            ("r_floor", &mut self.r_floor),
            ("c_star", &mut self.c_star),
            ("snr_clip", &mut self.snr_clip),
            ("pick", &mut self.pick),
        ];
        for (k, dst) in str_fields {
            if let Some(v) = get(k) {
                *dst = v;
            }
        }
        if let Some(v) = get("B") {
            self.b = v;
        }
        if let Some(v) = get("mem_budget") {
            self.mem_budget = v;
        }
        if let Some(v) = get("tune") {
            self.tune = v;
        }
        if let Some(v) = get("tune_jobs") {
            self.tune_jobs = v;
        }
        if let Some(v) = get("frames_dir") {
            self.frames_dir = v;
        }
        if let Some(v) = get("sharp_tiles") {
            self.sharp_tiles = v;
        }
        if let Some(v) = get("center") {
            self.center = v;
        }
        if let Some(v) = get("cfa_drizzle_scale") {
            self.cfa_drizzle_scale = v;
        }
        if let Some(v) = get("edge_halo") {
            self.edge_halo = v;
        }
        if let Some(v) = get("edge_cover") {
            self.edge_cover = v;
        }
        // 老配置里可能存着 `superpixel`（2.7.132-D 已从下拉移除）。不映射回
        // bilinear 的话，`choice_row` 一个按钮都选不中，界面上看起来像「没设」。
        if self.cfa_debayer.trim().eq_ignore_ascii_case("superpixel") {
            self.cfa_debayer = "bilinear".into();
        }
        self.drizzle = get_bool("drizzle", self.drizzle);
        self.native_1x = get_bool("native_1x", self.native_1x);
        self.aligned = get_bool("aligned", self.aligned);
        self.cache = get_bool("cache", self.cache);
        self.rej_z = get_bool("rej_z", self.rej_z);
        self.detail_snr = get_bool("detail_snr", self.detail_snr);
        self.two_pass = get_bool("two_pass", self.two_pass);
        self.keep_frames = get_bool("keep_frames", self.keep_frames);
        self.cfa_drizzle = get_bool("cfa_drizzle", self.cfa_drizzle);
        self.ln = get_bool("ln", self.ln);
        self.match_scale = get_bool("match_scale", self.match_scale);
        self.edge_trim = get_bool("edge_trim", self.edge_trim);
    }

    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        let mut t = BTreeMap::new();
        let mut put_s = |k: &str, v: &str| {
            t.insert(k.to_string(), toml::Value::String(v.to_string()));
        };
        put_s("photos", &self.photos);
        put_s("out", &self.out);
        put_s("tag", &self.tag);
        put_s("A", &self.a);
        put_s("mem_budget", &self.mem_budget);
        put_s("rej_k", &self.rej_k);
        put_s("n_star", &self.n_star);
        put_s("limit", &self.limit);
        put_s("crop", &self.crop);
        put_s("scale", &self.scale);
        put_s("pix", &self.pix);
        put_s("r_blur", &self.r_blur);
        put_s("bgdeg", &self.bgdeg);
        put_s("r_mode", &self.r_mode);
        put_s("sharp_w", &self.sharp_w);
        put_s("fwhm_max", &self.fwhm_max);
        put_s("xdrz", &self.xdrz);
        put_s("match", &self.match_path);
        put_s("flux_pow", &self.flux_pow);
        put_s("crop_cover", &self.crop_cover);
        put_s("bg_r", &self.bg_r);
        put_s("frame", &self.frame);
        put_s("gpu", &self.gpu);
        put_s("tune_a", &self.tune_a);
        put_s("cache_dir", &self.cache_dir);
        put_s("cfa", &self.cfa);
        put_s("cfa_debayer", &self.cfa_debayer);
        put_s("cfa_weights", &self.cfa_weights);
        put_s("max_share", &self.max_share);
        put_s("ref_k", &self.ref_k);
        put_s("cfa_grid", &self.cfa_grid);
        put_s("cfa_align", &self.cfa_align);
        put_s("jobs", &self.jobs);
        put_s("cfa_ref", &self.cfa_ref);
        put_s("cfa_raw", &self.cfa_raw);
        put_s("rej_mode", &self.rej_mode);
        put_s("kernel", &self.kernel);
        put_s("psf_target", &self.psf_target);
        put_s("rgb_balance", &self.rgb_balance);
        put_s("env_win_mult", &self.env_win_mult);
        put_s("env_eps", &self.env_eps);
        put_s("env_p", &self.env_p);
        put_s("r_win", &self.r_win);
        put_s("r_k", &self.r_k);
        put_s("fwhm_search", &self.fwhm_search);
        put_s("star_grow_pct", &self.star_grow_pct);
        put_s("r_floor", &self.r_floor);
        put_s("c_star", &self.c_star);
        put_s("snr_clip", &self.snr_clip);
        put_s("tune", &self.tune);
        put_s("tune_jobs", &self.tune_jobs);
        put_s("frames_dir", &self.frames_dir);
        put_s("sharp_tiles", &self.sharp_tiles);
        put_s("center", &self.center);
        put_s("cfa_drizzle_scale", &self.cfa_drizzle_scale);
        put_s("pick", &self.pick);
        put_s("B", &self.b);
        put_s("edge_halo", &self.edge_halo);
        put_s("edge_cover", &self.edge_cover);
        for (k, v) in [
            ("drizzle", self.drizzle),
            ("native_1x", self.native_1x),
            ("aligned", self.aligned),
            ("cache", self.cache),
            ("rej_z", self.rej_z),
            ("detail_snr", self.detail_snr),
            ("two_pass", self.two_pass),
            ("keep_frames", self.keep_frames),
            ("cfa_drizzle", self.cfa_drizzle),
            ("ln", self.ln),
            ("match_scale", self.match_scale),
            ("edge_trim", self.edge_trim),
        ] {
            t.insert(k.to_string(), toml::Value::Boolean(v));
        }
        let mut out = String::from("# DWT · Drizzle settings (Python-compatible keys)\n");
        out.push_str(&toml::to_string(&t)?);
        Ok(out)
    }

    pub fn job_config(&self) -> Result<JobConfig, String> {
        let mut c = JobConfig::default();
        c.photos = self.photos.trim().to_string();
        c.out = self.out.trim().to_string();
        c.tag = self.tag.trim().to_string();
        c.a = f32v(&self.a, "清晰度 A")?;
        c.rej_k = f32v(&self.rej_k, "排异 κ")?;
        c.snr_clip = f32v(&self.snr_clip, "信噪比裁剪")?;
        c.detail_snr = if self.detail_snr { 1.0 } else { 0.0 };
        c.limit = usizev(&self.limit, 0);
        c.pick = self.pick.trim().to_string();
        c.tune = usizev(&self.tune, 0);
        c.tune_a = self.tune_a.clone();
        c.tune_jobs = usizev(&self.tune_jobs, 2);
        c.frames_dir = self.frames_dir.clone();
        c.keep_frames = self.keep_frames;
        c.crop = usizev(&self.crop, 0);
        c.sharp_tiles = usizev(&self.sharp_tiles, 0);
        c.center = self.center.clone();
        c.b = f32v(&self.b, "S 指数 B")?;
        c.flux_pow = f32v(&self.flux_pow, "吞吐权重")?;
        c.fwhm_search = usizev(&self.fwhm_search, 32);
        // 边缘修复：halo 默认 32（终校 |t| ≈ 6 px + 旋转楔形，16 会剩 19 px 越界），
        // 覆盖率内缩默认关——成品必须与输出网格逐像素同尺寸。
        c.edge_halo = usizev(&self.edge_halo, 32);
        c.edge_cover = f32v(&self.edge_cover, "覆盖率内缩阈值")?;
        if c.edge_cover <= 0.0 || c.edge_cover > 1.0 {
            c.edge_cover = 0.95;
        }
        c.edge_trim = self.edge_trim;
        // 0 = 自动：后端探测可用内存后自己定预算。
        c.mem_budget = usizev(&self.mem_budget, 0) as u64;
        c.gpu = self.gpu.clone();
        // 「输出网格」原样交给后端，由 `dwt_backend::canvas_spec` 一处解析：
        // 空 = 自动、`W×H` = 画布尺寸、其它 = 参考文件路径。GUI 不再做第二套判断，
        // 否则界面显示和真正用的画布又会分叉（2.7.136-D 双框错位就是这么来的）。
        c.frame = self.frame.trim().to_string();
        c.crop_cover = f32v(&self.crop_cover, "自动裁边")?;
        c.native_1x = self.native_1x;
        c.bgdeg = i32v(&self.bgdeg, 1);
        c.bg_r = f32v(&self.bg_r, "径向背景")?;
        c.env_win_mult = f32v(&self.env_win_mult, "包络窗")?;
        c.env_eps = f32v(&self.env_eps, "包络噪声项")?;
        c.env_p = f32v(&self.env_p, "包络形状幂")?;
        c.star_grow_pct = f32v(&self.star_grow_pct, "星点生长")?;
        c.aligned = self.aligned;
        c.cfa = self.cfa.clone();
        c.cfa_debayer = self.cfa_debayer.clone();
        c.cfa_weights = self.cfa_weights.clone();
        c.cfa_ref = self.cfa_ref.clone();
        c.cfa_raw = self.cfa_raw.clone();
        c.cfa_align = self.cfa_align.clone();
        c.rgb_balance = self.rgb_balance.clone();
        c.cfa_grid = self.cfa_grid.clone();
        c.ref_k = usizev(&self.ref_k, 0);
        c.cfa_drizzle = self.cfa_drizzle;
        c.cfa_drizzle_scale = f32v(&self.cfa_drizzle_scale, "彩机 drizzle 倍率")?;
        c.r_floor = f32v(&self.r_floor, "R 场下限")?;
        c.n_star = usizev(&self.n_star, 120);
        c.c_star = usizev(&self.c_star, 64);
        c.jobs = usizev(&self.jobs, 0);
        c.rej_mode = self.rej_mode.clone();
        c.rej_z = self.rej_z;
        c.max_share = f32v(&self.max_share, "单帧份额上限")?;
        c.kernel = self.kernel.clone();
        c.two_pass = self.two_pass;
        c.cache = self.cache;
        c.cache_dir = self.cache_dir.clone();
        c.psf_target = f32v(&self.psf_target, "PSF 目标")?;
        c.rej_gate = 1.0 / 3.0;
        c.drizzle = self.drizzle;
        c.drizzle_scale = f32v(&self.scale, "输出倍率")?;
        c.drizzle_pix = f32v(&self.pix, "pixfrac")?;
        c.sharp_w = f32v(&self.sharp_w, "清晰度范围")?;
        c.fwhm_max = f32v(&self.fwhm_max, "FWHM 上限")?;
        c.r_blur = f32v(&self.r_blur, "R 场平滑")?;
        c.r_mode = self.r_mode.clone();
        c.r_win = f32v(&self.r_win, "R 带通窗宽")?;
        c.r_k = f32v(&self.r_k, "对比度阈值")?;
        c.ln = self.ln;
        c.xdrz = self.xdrz.clone();
        c.match_path = self.match_path.clone();
        c.match_scale = self.match_scale;
        Ok(c)
    }

    /// Last product stem, used by "查看权重场" before a run in this session.
    pub fn last_stem(&self) -> String {
        let tag = self.tag.trim();
        let pick = self.pick.trim();
        let mut stem = if tag.is_empty() { "PWS".to_string() } else { format!("PWS_{tag}") };
        if !pick.is_empty() {
            stem.push('_');
            stem.push_str(pick);
        }
        stem
    }

    pub fn open_dir(path: &Path) {
        let _ = std::process::Command::new("explorer").arg(path).spawn();
    }
}

fn f32v(s: &str, name: &str) -> Result<f32, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(0.0);
    }
    s.parse::<f32>().map_err(|_| format!("{name} 不是数字：{s}"))
}

fn usizev(s: &str, def: usize) -> usize {
    let s = s.trim();
    if s.is_empty() { def } else { s.parse::<usize>().unwrap_or(def) }
}

fn i32v(s: &str, def: i32) -> i32 {
    let s = s.trim();
    if s.is_empty() { def } else { s.parse::<i32>().unwrap_or(def) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_python_keys() {
        let p = Params::default();
        let text = p.to_toml().unwrap();
        for key in [
            "photos", "out", "tag", "A", "rej_k", "n_star", "limit", "crop", "drizzle",
            "scale", "pix", "r_blur", "bgdeg", "r_mode", "sharp_w", "fwhm_max", "xdrz",
            "match", "flux_pow", "crop_cover", "bg_r", "frame", "gpu", "tune_a", "native_1x",
            "aligned", "cfa", "cfa_debayer", "cfa_weights", "cache", "rej_z", "max_share",
            "ref_k", "cfa_grid", "cfa_align", "jobs", "cfa_ref", "cfa_raw", "rej_mode",
            "kernel", "psf_target", "detail_snr", "rgb_balance", "two_pass", "env_win_mult",
            "env_eps", "env_p", "r_win", "r_k", "fwhm_search", "star_grow_pct", "r_floor",
            "c_star", "snr_clip", "tune", "tune_jobs", "frames_dir", "keep_frames",
            "sharp_tiles", "center", "cfa_drizzle", "cfa_drizzle_scale", "ln", "match_scale",
            "pick", "B", "edge_halo", "edge_cover", "edge_trim",
        ] {
            assert!(text.contains(&format!("{key} =")), "missing {key}");
        }
        let q = Params::from_toml(&text).unwrap();
        assert_eq!(q.a, p.a);
        assert_eq!(q.drizzle, p.drizzle);
        assert_eq!(q.photos, p.photos);
    }

    #[test]
    fn job_config_parses_defaults() {
        let c = Params::default().job_config().unwrap();
        assert_eq!(c.a, 20.0);
        assert_eq!(c.n_star, 120);
        assert!(c.drizzle);
        assert_eq!(c.r_mode, "max");
        // 与 CLI 对齐的默认值（GUI 空框以前是 0，读数偏小、拖线阈值被放大）
        assert_eq!(c.fwhm_search, 32);
        assert_eq!(c.cfa_raw, "auto");
        assert_eq!(c.gpu, "auto");
    }

    /// 常用页 Drizzle 五个控件必须真的落到 `JobConfig`（不是只改界面）。
    /// 2.7.134-D 把它们压到折叠线以下，界面上看不见；2.7.135-D 恢复到常用页。
    #[test]
    fn drizzle_controls_feed_job_config() {
        let p = Params::default();
        let c = p.job_config().unwrap();
        assert!(c.drizzle);
        assert_eq!(c.drizzle_scale, 2.0);
        assert_eq!(c.drizzle_pix, 0.8);
        assert_eq!(c.crop, 0);
        assert_eq!(c.r_blur, 0.0);

        let mut p = Params::default();
        p.drizzle = false;
        p.scale = "1.5".into();
        p.pix = "1.0".into();
        p.crop = "500".into();
        p.r_blur = "8".into();
        let c = p.job_config().unwrap();
        assert!(!c.drizzle);
        assert_eq!(c.drizzle_scale, 1.5);
        assert_eq!(c.drizzle_pix, 1.0);
        assert_eq!(c.crop, 500);
        assert_eq!(c.r_blur, 8.0);
    }

    /// 端到端自证：常用页的 pixfrac 控件 → `JobConfig` → 后端真叠，
    /// 两次不同 pixfrac 必须写出不同产物。带真素材才跑，平时自动跳过：
    /// `DWT_GUI_E2E_DIR=G:/HFG1-3/master3/calibrated cargo test -p dwt-gui --release gui_controls_drive_real_stack -- --nocapture`
    #[test]
    fn gui_controls_drive_real_stack() {
        let dir = std::env::var("DWT_GUI_E2E_DIR").unwrap_or_default();
        if dir.trim().is_empty() {
            eprintln!("跳过 gui_controls_drive_real_stack：未设 DWT_GUI_E2E_DIR");
            return;
        }
        let run = |pix: &str| {
            let mut p = Params::default();
            p.photos = dir.clone();
            p.out = std::env::temp_dir()
                .join(format!("dwt-gui-e2e-pix{}", pix.replace('.', "")))
                .display()
                .to_string();
            p.tag = format!("e2e{}", pix.replace('.', ""));
            p.pick = "O".into();
            p.limit = "4".into();
            p.drizzle = true;
            p.scale = "2".into();
            p.pix = pix.into();
            let cfg = p.job_config().unwrap();
            assert_eq!(cfg.drizzle_pix, pix.parse::<f32>().unwrap());
            assert_eq!(cfg.drizzle_scale, 2.0);
            let res = dwt_backend::run_job(&cfg, |_| {}).expect("后端叠加失败");
            let bytes = std::fs::read(&res.image_path).expect("读产物失败");
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&bytes, &mut h);
            (std::hash::Hasher::finish(&h), res.reject_rate, bytes.len())
        };
        let a = run("0.8");
        let b = run("1.0");
        eprintln!("pixfrac 0.8 → hash {:016x}  排异 {:.4}%  {} B", a.0, a.1 * 100.0, a.2);
        eprintln!("pixfrac 1.0 → hash {:016x}  排异 {:.4}%  {} B", b.0, b.1 * 100.0, b.2);
        assert_ne!(a.0, b.0, "pixfrac 0.8 / 1.0 产物字节完全相同：控件没接到 drizzle 落点核");
    }

    /// 面板上的控制项必须真的走到 `JobConfig`，不能只是存进 toml。
    #[test]
    fn job_config_passes_wired_parameters_through() {
        let mut p = Params::default();
        p.snr_clip = "5".into();
        p.rej_z = false;
        p.rej_mode = "mad".into();
        p.flux_pow = "2".into();
        p.sharp_w = "5".into();
        p.r_mode = "band".into();
        p.r_win = "21".into();
        p.r_k = "8".into();
        p.bg_r = "2".into();
        p.kernel = "psfmatch".into();
        p.psf_target = "60".into();
        p.two_pass = true;
        p.fwhm_max = "5".into();
        let c = p.job_config().unwrap();
        assert_eq!(c.snr_clip, 5.0);
        assert!(!c.rej_z);
        assert_eq!(c.rej_mode, "mad");
        assert_eq!(c.flux_pow, 2.0);
        assert_eq!(c.sharp_w, 5.0);
        assert_eq!(c.r_mode, "band");
        assert_eq!(c.r_win, 21.0);
        assert_eq!(c.r_k, 8.0);
        assert_eq!(c.bg_r, 2.0);
        assert_eq!(c.kernel, "psfmatch");
        assert_eq!(c.psf_target, 60.0);
        assert!(c.two_pass);
        assert_eq!(c.fwhm_max, 5.0);
    }

    /// 拆色算法要原样透传到后端：GUI 选了 vng，`JobConfig` 里就必须是 vng
    /// （job.rs 只在 `!= "bilinear"` 时才拼 `--cfa-debayer`，所以这里同时锁住
    /// 「默认值不会被误传」和「vng 不会被吞」两件事）。
    #[test]
    fn cfa_debayer_vng_survives_config_round_trip() {
        assert_eq!(Params::default().cfa_debayer, "bilinear");
        let mut p = Params::default();
        p.cfa = "RGGB".into();
        p.cfa_debayer = "vng".into();
        let text = p.to_toml().unwrap();
        assert!(text.contains("cfa_debayer = \"vng\""), "{text}");
        let q = Params::from_toml(&text).unwrap();
        assert_eq!(q.cfa_debayer, "vng");
        assert_eq!(q.job_config().unwrap().cfa_debayer, "vng");
    }

    /// 2.7.137-D：「输出网格」一个框同时接受 `宽×高` 和参考 master 路径，
    /// `frame_master` 这个键彻底消失。老配置里两条都写着时路径优先搬进单字段。
    #[test]
    fn legacy_frame_master_folds_into_frame() {
        // 用户真实配置的形态：frame = 尺寸、frame_master = 路径。
        let old = r#"
frame = "5516×4408"
frame_master = 'G:\HFG1-3\master3\master\masterLight_BIN-1_2758x2204_EXPOSURE-1200.00s_FILTER-O_mono_drizzle_2x.xisf'
photos = 'G:\HFG1-3\master3\calibrated'
"#;
        let p = Params::from_toml(old).unwrap();
        assert!(p.frame.ends_with("_drizzle_2x.xisf"), "路径没搬进 frame：{}", p.frame);
        assert_eq!(p.photos, r"G:\HFG1-3\master3\calibrated", "别的字段不能丢");
        // 落盘后不再写 frame_master，且 frame 仍是那条路径。
        let text = p.to_toml().unwrap();
        assert!(!text.contains("frame_master"), "{text}");
        assert!(text.contains("_drizzle_2x.xisf"), "{text}");

        // frame 本身就是路径 ⇒ 原样保留（哪怕 frame_master 有别的值）。
        let both = p.to_toml().unwrap();
        let q = Params::from_toml(&both).unwrap();
        assert_eq!(q.frame, p.frame);

        // 两者都空 ⇒ 留空（自动）。
        let empty = Params::from_toml("frame = \"\"").unwrap();
        assert_eq!(empty.frame, "");
        // 只有 frame_master ⇒ 搬过来。
        let only = Params::from_toml("frame_master = 'D:/x/masterLight_a_drizzle_2x.xisf'").unwrap();
        assert_eq!(only.frame, "D:/x/masterLight_a_drizzle_2x.xisf");
    }

    /// 单一字段原样进 `JobConfig`：尺寸形态给尺寸，路径形态给路径，空给空。
    /// 解析只发生在 `dwt_rs::canvas`，GUI 不再自己判断一遍。
    #[test]
    fn frame_field_is_passed_through_verbatim() {
        for (raw, want) in [
            ("5516×4408", "5516×4408"),
            (r"G:\HFG1-3\master3\master\masterLight_BIN-1_2758x2204_EXPOSURE-1200.00s_FILTER-O_mono_drizzle_2x.xisf", r"G:\HFG1-3\master3\master\masterLight_BIN-1_2758x2204_EXPOSURE-1200.00s_FILTER-O_mono_drizzle_2x.xisf"),
            ("", ""),
        ] {
            let mut p = Params::default();
            p.frame = raw.into();
            assert_eq!(p.job_config().unwrap().frame, want, "{raw}");
        }
        // 同一个字符串在两种解析里必须互斥：尺寸 ∉ 路径，路径 ∉ 尺寸。
        use dwt_backend::{CanvasSpec, canvas_spec};
        assert_eq!(canvas_spec("5516×4408"), CanvasSpec::Size(5516, 4408));
        assert!(matches!(
            canvas_spec("G:/x/masterLight_a_drizzle_2x.xisf"),
            CanvasSpec::File(_)
        ));
        assert_eq!(canvas_spec("  "), CanvasSpec::Auto);
    }

    /// 老配置里的 `superpixel` 必须落到 bilinear：它已经不在下拉里，原样留着
    /// 会让 `choice_row` 一个都不选中（后端本来也只会回落到 bilinear）。
    #[test]
    fn legacy_superpixel_config_falls_back_to_bilinear() {
        let mut p = Params::default();
        p.cfa = "RGGB".into();
        p.cfa_debayer = "superpixel".into();
        let text = p.to_toml().unwrap();
        assert!(text.contains("cfa_debayer = \"superpixel\""));
        let q = Params::from_toml(&text).unwrap();
        assert_eq!(q.cfa_debayer, "bilinear");
        assert!(crate::app::CFA_DEBAYER_CHOICES.iter().any(|(v, _)| *v == q.cfa_debayer));
    }
}
