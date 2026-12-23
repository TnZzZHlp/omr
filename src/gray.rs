//! Minimal 8-bit grayscale raster with bilinear sampling.

use crate::error::{Error, Result};
use crate::geometry::{Point, Rect};

/// An 8-bit grayscale raster, the input of every stage of the reader.
///
/// The scan is converted to luma as soon as it is loaded: registration,
/// measurement and drawing all work on one plane. Pixel access is
/// row-major with clamped indexing — sampling a point outside the raster
/// returns the nearest edge pixel, which keeps the bilinear sampler and the
/// blur sweeps free of branches.
#[derive(Clone, Debug)]
pub struct Gray {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Gray {
    /// Builds a raster from raw luma bytes; `pixels` must be exactly
    /// `width * height` long, row-major from the top-left corner.
    pub fn new(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        if pixels.len() != width * height {
            return Err(Error::Image(format!(
                "expected {} pixels, found {}",
                width * height,
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Loads an image file and converts it to luma. Any format the `image`
    /// crate supports with the enabled features works; the scans use JPEG.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let image = image::open(path)?;
        Ok(Self::from_dynamic(image))
    }

    /// Converts an already loaded image to luma.
    pub fn from_dynamic(image: image::DynamicImage) -> Self {
        let gray = image.into_luma8();
        let (width, height) = gray.dimensions();
        Self {
            width: width as usize,
            height: height as usize,
            pixels: gray.into_raw(),
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Pixel at `(x, y)`, clamped to the raster bounds.
    pub fn get(&self, x: usize, y: usize) -> u8 {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        self.pixels[y * self.width + x]
    }

    /// Pixel at signed coordinates, clamped to the raster bounds. The
    /// bilinear sampler and the mark searches walk windows that may poke
    /// past the edges; the clamp replicates the nearest edge pixel.
    pub fn get_signed(&self, x: isize, y: isize) -> u8 {
        let x = x.clamp(0, self.width.saturating_sub(1) as isize) as usize;
        let y = y.clamp(0, self.height.saturating_sub(1) as isize) as usize;
        self.pixels[y * self.width + x]
    }

    /// Fast in-bounds bilinear sample (`f32`) from `f32` pixel coordinates
    /// when the caller has already verified `0.5 <= px < width - 1.5` and `0.5 <= py < height - 1.5`.
    #[inline(always)]
    pub(crate) fn sample_in_bounds_f32_xy(&self, px_f: f32, py_f: f32) -> f32 {
        let x = px_f - 0.5;
        let y = py_f - 0.5;
        let xi = x as i32;
        let yi = y as i32;
        let fx = x - xi as f32;
        let fy = y - yi as f32;
        let ux = xi as usize;
        let uy = yi as usize;
        let w = self.width;
        let row0 = uy * w + ux;
        // Single bounds check for all 4 bilinear neighbors.
        let s = &self.pixels[row0..row0 + w + 2];
        let p00 = f32::from(s[0]);
        let p10 = f32::from(s[1]);
        let p01 = f32::from(s[w]);
        let p11 = f32::from(s[w + 1]);
        let top = p00 + (p10 - p00) * fx;
        let bottom = p01 + (p11 - p01) * fx;
        top + (bottom - top) * fy
    }

    /// Fast in-bounds bilinear sample (`f32`) when the caller has already verified
    /// `0.5 <= p.x < width - 1.5` and `0.5 <= p.y < height - 1.5`.
    #[inline(always)]
    pub(crate) fn sample_in_bounds_f32(&self, px_f: f64, py_f: f64) -> f32 {
        self.sample_in_bounds_f32_xy(px_f as f32, py_f as f32)
    }

    /// Bilinear sample at a template-space point, in 0..255. The half-pixel
    /// offset aligns the sample with the centre of the pixel grid.
    #[inline]
    pub fn sample(&self, p: Point) -> f64 {
        let x = p.x - 0.5;
        let y = p.y - 0.5;
        if x >= 0.0 && y >= 0.0 {
            let ux = x as usize;
            let uy = y as usize;
            let w = self.width;
            if ux + 1 < w && uy + 1 < self.height {
                let fx = x - ux as f64;
                let fy = y - uy as f64;
                let row0 = uy * w + ux;
                let row1 = row0 + w;
                let px = &self.pixels;
                let p00 = f64::from(px[row0]);
                let p10 = f64::from(px[row0 + 1]);
                let p01 = f64::from(px[row1]);
                let p11 = f64::from(px[row1 + 1]);
                let top = p00 + (p10 - p00) * fx;
                let bottom = p01 + (p11 - p01) * fx;
                return top + (bottom - top) * fy;
            }
        }
        self.sample_clamped(x, y)
    }

    #[cold]
    fn sample_clamped(&self, x: f64, y: f64) -> f64 {
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let x0i = x0 as isize;
        let y0i = y0 as isize;
        let p00 = f64::from(self.get_signed(x0i, y0i));
        let p10 = f64::from(self.get_signed(x0i + 1, y0i));
        let p01 = f64::from(self.get_signed(x0i, y0i + 1));
        let p11 = f64::from(self.get_signed(x0i + 1, y0i + 1));
        let top = p00 + (p10 - p00) * fx;
        let bottom = p01 + (p11 - p01) * fx;
        top + (bottom - top) * fy
    }

    /// Copies the rectangle out as a new raster. Used for the crop of a
    /// two-page spread: everything downstream (registration, measurement,
    /// annotation) then works in the cropped coordinate space.
    pub fn sub_image(&self, rect: Rect) -> Gray {
        let (x0, y0, x1, y1) = rect.pixel_bounds();
        let x1 = x1.min(self.width.saturating_sub(1));
        let y1 = y1.min(self.height.saturating_sub(1));
        if x1 < x0 || y1 < y0 {
            return Gray::new(1, 1, vec![255]).expect("1x1 raster");
        }
        let w = x1 - x0 + 1;
        let h = y1 - y0 + 1;
        let mut pixels = Vec::with_capacity(w * h);
        for y in y0..=y1 {
            let start = y * self.width + x0;
            pixels.extend_from_slice(&self.pixels[start..start + w]);
        }
        Gray::new(w, h, pixels).expect("consistent raster")
    }

    /// Rotates the raster 90 degrees clockwise (`width x height` -> `height x width`).
    pub fn rotate_90(&self) -> Self {
        let (w, h) = (self.width, self.height);
        let mut pixels = vec![0u8; w * h];
        for y in 0..h {
            let dst_x = h - 1 - y;
            let row = &self.pixels[y * w..(y + 1) * w];
            for (x, &px) in row.iter().enumerate() {
                pixels[x * h + dst_x] = px;
            }
        }
        Self {
            width: h,
            height: w,
            pixels,
        }
    }

    /// Rotates the raster 180 degrees (`width x height` -> `width x height`).
    pub fn rotate_180(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            pixels: self.pixels.iter().rev().copied().collect(),
        }
    }

    /// Rotates the raster 270 degrees clockwise / 90 degrees counter-clockwise
    /// (`width x height` -> `height x width`).
    pub fn rotate_270(&self) -> Self {
        let (w, h) = (self.width, self.height);
        let mut pixels = vec![0u8; w * h];
        for y in 0..h {
            let row = &self.pixels[y * w..(y + 1) * w];
            for (x, &px) in row.iter().enumerate() {
                pixels[(w - 1 - x) * h + y] = px;
            }
        }
        Self {
            width: h,
            height: w,
            pixels,
        }
    }

    /// Writes a binary PGM (`P5`) dump, which keeps debug output dependency
    /// free.
    pub fn save_pgm(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        use std::io::Write;
        let mut out = std::fs::File::create(path)?;
        write!(out, "P5\n{} {}\n255\n", self.width, self.height)?;
        out.write_all(&self.pixels)?;
        Ok(())
    }
}
