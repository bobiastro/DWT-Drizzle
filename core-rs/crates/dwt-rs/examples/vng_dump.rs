//! Dev-only helper for the VNG cross-check against the Python transcription of
//! dcraw: dumps one mosaic plus its bilinear and VNG planes as raw little-endian
//! f32.  Not part of the shipped binary.
//!
//! usage:
//!   vng_dump raw  <in.f32> <w> <h> <pattern> <x0> <y0> <outdir>
//!   vng_dump xisf <in.xisf> <x> <y> <w> <h> <pattern> <outdir>

use dwt_rs::cfa;
use dwt_rs::image::Img;
use std::io::Write;
use std::path::{Path, PathBuf};

fn wr(dir: &Path, name: &str, img: &Img) -> Result<(), String> {
    let path = dir.join(name);
    let mut f = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes: &[u8] = bytemuck::cast_slice(&img.d);
    f.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let (mosaic, y0, x0, pattern, outdir): (Img, usize, usize, String, PathBuf) = match a.get(1)
        .map(|s| s.as_str())
    {
        Some("raw") if a.len() == 9 => {
            let w: usize = a[3].parse().map_err(|_| "bad w")?;
            let h: usize = a[4].parse().map_err(|_| "bad h")?;
            let x0: usize = a[6].parse().map_err(|_| "bad x0")?;
            let y0: usize = a[7].parse().map_err(|_| "bad y0")?;
            let mut bytes = std::fs::read(&a[2]).map_err(|e| format!("{}: {e}", a[2]))?;
            if bytes.len() != w * h * 4 {
                return Err(format!("{}: {} bytes, want {}", a[2], bytes.len(), w * h * 4));
            }
            let d: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&bytes).to_vec();
            bytes.clear();
            (Img::from_vec(w, h, d), y0, x0, a[5].clone(), PathBuf::from(&a[8]))
        }
        Some("xisf") if a.len() == 9 => {
            let x: usize = a[3].parse().map_err(|_| "bad x")?;
            let y: usize = a[4].parse().map_err(|_| "bad y")?;
            let w: usize = a[5].parse().map_err(|_| "bad w")?;
            let h: usize = a[6].parse().map_err(|_| "bad h")?;
            let (_m, src) = dwt_rs::xisf::read_xisf(Path::new(&a[2]))?;
            let crop = src.crop(x, y, w.min(src.w - x), h.min(src.h - y));
            (crop, y, x, a[7].clone(), PathBuf::from(&a[8]))
        }
        _ => {
            return Err(
                "usage: vng_dump raw <in.f32> <w> <h> <pattern> <x0> <y0> <outdir>\n       \
                 vng_dump xisf <in.xisf> <x> <y> <w> <h> <pattern> <outdir>"
                    .into(),
            )
        }
    };
    std::fs::create_dir_all(&outdir).map_err(|e| format!("{}: {e}", outdir.display()))?;
    wr(&outdir, "mosaic.f32", &mosaic)?;
    for (i, ch) in ['R', 'G', 'B'].iter().enumerate() {
        let b = cfa::plane(&mosaic, &pattern, *ch, y0, x0)?;
        wr(&outdir, &format!("bil{}.f32", i), &b)?;
        let v = cfa::vng_plane(&mosaic, &pattern, *ch, y0, x0)?;
        wr(&outdir, &format!("vng{}.f32", i), &v)?;
    }
    println!(
        "dumped {}x{} phase=({},{}) pattern={} -> {}",
        mosaic.w,
        mosaic.h,
        y0 % 2,
        x0 % 2,
        pattern,
        outdir.display()
    );
    Ok(())
}
