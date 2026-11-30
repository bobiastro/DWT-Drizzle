//! 「输出网格」这个单一字段的解析：一个字符串既可以是画布尺寸，也可以是参考
//! 产品的路径。
//!
//! GUI（`dwt-gui` 的 `config.rs`）、后端单色 in-process 管线（`dwt-backend` 的
//! `job.rs`）和 CLI（`dwt-rs` 的 `--frame` / `--canvas-from`）共用这一条规则，
//! 三处不许各写一套判断——2.7.136-D 的「成品与参考栅格没对齐」就是同一个语义被
//! 两个输入框分着解读造成的。

/// 「输出网格」的三种取值。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanvasSpec {
    /// 空：画布 = 素材尺寸 × 输出倍率。
    Auto,
    /// `5516×4408`：画布就是这个像素尺寸。
    Size(usize, usize),
    /// 其它任何非空串：参考文件路径，画布 = 该文件的像素栅格。
    File(String),
}

/// 去空白 → 空 ⇒ `Auto`；整串恰好是 `数字 × 数字`（分隔符 `×`/`x`/`X`/`✕`/
/// `*`/`╳`，两侧空格随意，宽高各 ≥16）⇒ `Size`；其余一律当参考文件路径 ⇒
/// `File`。路径里的 `..._drizzle_2x.xisf` 因为不是纯数字而不会被误判成尺寸。
pub fn canvas_spec(raw: &str) -> CanvasSpec {
    let t = raw.trim();
    if t.is_empty() {
        return CanvasSpec::Auto;
    }
    match split_size(t) {
        Some((w, h)) => CanvasSpec::Size(w, h),
        None => CanvasSpec::File(t.to_string()),
    }
}

/// `5516×4408` / `5516x4408` / `5516 X 4408` / `5516*4408` → `(5516, 4408)`。
pub fn split_size(t: &str) -> Option<(usize, usize)> {
    for sep in ['×', 'x', 'X', '✕', '*', '╳'] {
        if let Some((a, b)) = t.split_once(sep) {
            let w: usize = a.trim().parse().ok()?;
            let h: usize = b.trim().parse().ok()?;
            return (w >= 16 && h >= 16).then_some((w, h));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_auto() {
        assert_eq!(canvas_spec("   "), CanvasSpec::Auto);
    }

    #[test]
    fn sizes_in_every_separator() {
        for s in ["5516×4408", "5516x4408", "5516X4408", "5516*4408", "5516 ╳ 4408", " 5516 × 4408 "] {
            assert_eq!(canvas_spec(s), CanvasSpec::Size(5516, 4408), "{s}");
        }
    }

    #[test]
    fn reference_paths_are_paths() {
        // Windows 路径里的 `2x` 不能把整串判成尺寸。
        let p = r"G:\HFG1-3\master3\master\masterLight_BIN-1_2758x2204_EXPOSURE-1200.00s_FILTER-O_mono_drizzle_2x.xisf";
        assert_eq!(canvas_spec(p), CanvasSpec::File(p.to_string()));
        assert_eq!(
            canvas_spec("/data/masterLight_drizzle_2x.xisf"),
            CanvasSpec::File("/data/masterLight_drizzle_2x.xisf".into())
        );
        // 只有一侧是数字 / 有第三个数字，都不是尺寸形态。
        assert_eq!(canvas_spec("5520x"), CanvasSpec::File("5520x".into()));
        assert_eq!(canvas_spec("5516x4408x2"), CanvasSpec::File("5516x4408x2".into()));
        // 8×8 这种小网格不算（最小 16），当成路径交给下游报错更好过静默出错。
        assert_eq!(canvas_spec("8x8"), CanvasSpec::File("8x8".into()));
    }
}
