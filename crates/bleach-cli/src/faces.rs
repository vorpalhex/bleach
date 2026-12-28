mod yunet;
use bleach_core::{BleachError, sha256_hex};
use image::{Rgba, RgbaImage, imageops};
use rustface::{ImageData, create_detector_with_model, read_model};

const MODEL: &[u8] = include_bytes!("../../../models/seeta_fd_frontal_v1.0.bin");
const HASH: &str = "c4619d066ed35e84d9a8e842860b0dff567aba0cbb139881075538761db3ff5d";

struct Candidate {
    edges: [i64; 4],
    strong: bool,
}

fn refuse(reason: &str) -> BleachError {
    BleachError::DecodeError(format!("face masking refused: {reason}"))
}

pub fn mask(image: &mut RgbaImage) -> Result<String, BleachError> {
    mask_with_observer(image, |_| {})
}

struct Cluster {
    strong: bool,
    bounds: [u32; 4],
    sums: [u64; 4],
    votes: u64,
}

impl Cluster {
    // Move halfway toward the mean edge, rounding outwards. Protect clipped edges.
    fn fused(self, frame: [u32; 2]) -> [u32; 4] {
        let mut edges = self.bounds;
        if self.votes < 3 {
            return edges;
        }
        for (i, edge) in edges.iter_mut().enumerate() {
            let axis = i % 2;
            if *edge == 0 || *edge == frame[axis] {
                continue;
            }
            let span = self.bounds[axis + 2] - self.bounds[axis];
            let delta = self.sums[i].abs_diff(u64::from(*edge) * self.votes);
            let trim = ((delta / (2 * self.votes)) as u32).min(span / 10);
            if i < 2 {
                *edge += trim;
            } else {
                *edge -= trim;
            }
        }
        edges
    }
}

fn area([l, t, r, b]: [u32; 4]) -> u64 {
    u64::from(r - l) * u64::from(b - t)
}

fn intersection([l, t, r, b]: [u32; 4], [x, y, right, bottom]: [u32; 4]) -> u64 {
    u64::from(r.min(right).saturating_sub(l.max(x)))
        * u64::from(b.min(bottom).saturating_sub(t.max(y)))
}

fn consolidate(mut boxes: Vec<([u32; 4], bool)>, frame: [u32; 2]) -> Vec<[u32; 4]> {
    boxes.sort_unstable();
    let mut masks: Vec<Cluster> = Vec::new();
    for (bounds @ [l, t, r, b], strong) in boxes {
        let duplicate = masks.iter_mut().find(|cluster| {
            let overlap = intersection(bounds, cluster.bounds);
            overlap * 3 >= area(bounds) + area(cluster.bounds)
        });
        if let Some(cluster) = duplicate {
            let [x, y, right, bottom] = cluster.bounds;
            cluster.bounds = [l.min(x), t.min(y), r.max(right), b.max(bottom)];
            cluster.votes += 1;
            cluster.strong |= strong;
            for (sum, edge) in cluster.sums.iter_mut().zip([l, t, r, b]) {
                *sum += u64::from(edge);
            }
        } else {
            masks.push(Cluster {
                bounds,
                strong,
                sums: bounds.map(u64::from),
                votes: 1,
            });
        }
    }
    // Only retained, better-supported clusters can suppress weak duplicates.
    masks.sort_by_key(|m| std::cmp::Reverse((m.strong, m.votes)));
    let mut kept: Vec<Cluster> = Vec::new();
    for candidate in masks {
        let redundant = !candidate.strong && kept.iter().any(|anchor| {
            if anchor.votes < 3 || anchor.votes <= candidate.votes {
                return false;
            }
            let a = area(anchor.bounds);
            let b = area(candidate.bounds);
            let overlap = intersection(anchor.bounds, candidate.bounds);
            if b >= 4 * a {
                // A lone oversized hypothesis enclosing a confirmed face.
                return candidate.votes == 1 && anchor.strong && overlap == a;
            }
            // Offset duplicates of similar scale. Do not suppress small nested faces.
            a <= 2 * b && b <= 2 * a && overlap * 5 >= 2 * a.min(b)
        });
        if !redundant {
            kept.push(candidate);
        }
    }
    let mut result: Vec<_> = kept.into_iter().map(|m| m.fused(frame)).collect();
    result.sort_unstable();
    result
}

fn mask_with_observer(
    image: &mut RgbaImage,
    mut observe: impl FnMut([u32; 4]),
) -> Result<String, BleachError> {
    if sha256_hex(MODEL) != HASH {
        return Err(refuse("model checksum mismatch"));
    }
    let model = read_model(MODEL).map_err(|_| refuse("invalid embedded model"))?;
    let mut detector = create_detector_with_model(model);
    detector.set_score_thresh(2.0);
    detector.set_slide_window_step(2, 2);

    // Detect exactly the visible composite we will export, including translucent edges.
    for p in image.pixels_mut() {
        let a = u32::from(p[3]);
        for c in &mut p.0[..3] {
            *c = ((u32::from(*c) * a + 255 * (255 - a) + 127) / 255) as u8;
        }
        p[3] = 255;
    }
    let (w, h) = image.dimensions();
    let long = w.max(h);
    // rustface 0.1.7 starts with 40px windows. Upsample thumbnails more
    // aggressively while bounding both magnification and scan cost.
    let target = (long * 2).clamp(384, 1280).min(long * 6);
    let scale = |n, target: u32| (u64::from(n) * u64::from(target) / u64::from(long)) as u32;
    let (sw, sh) = (scale(w, target), scale(h, target));
    if sw.min(sh) < 48 {
        return Err(refuse("too small or narrow for detector"));
    }
    let mut gray = imageops::resize(&imageops::grayscale(image), sw, sh, imageops::Triangle);
    let mut boxes = Vec::new();
    let mut strong = false;
    let (nw, nh) = (scale(w, 576), scale(h, 576));
    let neural = yunet::scan(image, (nw, nh))?;
    let neural_count: usize = neural.iter().map(Vec::len).sum();
    for (turn, hits) in neural.into_iter().enumerate() {
        let (rw, rh) = gray.dimensions();
        let frontal = detector.detect(&ImageData::new(&gray, rw, rh));
        let mut candidates = Vec::new();
        for face in frontal {
            if !face.score().is_finite() {
                return Err(refuse("invalid score"));
            }
            let b = face.bbox();
            let (x, y) = (i64::from(b.x()), i64::from(b.y()));
            candidates.push((
                Candidate {
                    edges: [x, y, x + i64::from(b.width()), y + i64::from(b.height())],
                    strong: face.score() >= 3.85,
                },
                sw,
                sh,
            ));
        }
        candidates.extend(hits.into_iter().map(|hit| (hit, nw, nh)));
        for (hit, sw, sh) in candidates {
            if boxes.len() >= 256 {
                return Err(refuse("too many candidates"));
            }
            strong |= hit.strong;
            let [mut l, mut t, mut r, mut bottom] = hit.edges;
            let (rw, rh) = if turn % 2 == 0 { (sw, sh) } else { (sh, sw) };
            // Invert clockwise quarter turns on half-open edges before scaling outwards.
            let mut width = i64::from(rw);
            for i in 0..turn {
                (l, t, r, bottom) = (t, width - r, bottom, width - l);
                width = i64::from(if i % 2 == 0 { rh } else { rw });
            }
            if l >= r || t >= bottom || r <= 0 || bottom <= 0 || l >= sw.into() || t >= sh.into() {
                return Err(refuse("invalid detection bounds"));
            }
            let expand = |low: i64, high: i64, src: u32, dst: u32| {
                let pad = (2 * (high - low) + 4) / 5;
                let s = i64::from(src);
                let d = i64::from(dst);
                (
                    ((low - pad).max(0) * d / s) as u32,
                    (((high + pad).min(s) * d + s - 1) / s) as u32,
                )
            };
            let (left, right) = expand(l, r, sw, w);
            let (top, end) = expand(t, bottom, sh, h);
            boxes.push(([left, top, right, end], hit.strong));
        }
        if turn < 3 {
            gray = imageops::rotate90(&gray);
        }
    }
    if !strong {
        return Err(refuse("no confident detection; faces may still be present"));
    }
    let count = boxes.len();
    let masks = consolidate(boxes, [w, h]);
    let painted = masks.len();
    for [left, top, right, end] in masks {
        observe([left, top, right, end]);
        for row in top..end {
            for col in left..right {
                image.put_pixel(col, row, Rgba([0, 0, 0, 255]));
            }
        }
    }
    Ok(format!(
        "Experimental Seeta + YuNet masking v5: {count} candidate boxes ({neural_count} YuNet, including overlaps), {painted} masks, 40% padding per side before weak duplicate suppression and consensus fusion, opaque white composite, black masks. Four rotations at {sw}x{sh} and {nw}x{nh}. Can miss small, partial, tilted or profile faces. Visual review required before sharing. Metadata verification does not verify anonymity."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bleach_core::{ScrubOptions, scrub_with_image_filter, verify_receipt_json};
    use image::{ImageEncoder, codecs::jpeg::JpegEncoder};

    #[test]
    #[ignore = "local benchmark; requires BLEACH_SCORE_IMAGE"]
    fn dump_scoring_boxes() {
        let bytes = std::fs::read(std::env::var_os("BLEACH_SCORE_IMAGE").unwrap()).unwrap();
        let filter = |image: &mut RgbaImage| {
            let mut boxes = Vec::new();
            let note = mask_with_observer(image, |b| boxes.push(b))?;
            println!("FACE_BOXES={}", serde_json::to_string(&boxes).unwrap());
            Ok(note)
        };
        scrub_with_image_filter(&bytes, ScrubOptions::default(), None, None, Some(filter)).unwrap();
    }

    #[test]
    fn reject_weak_enclosure_and_satellites() {
        let face = [40, 40, 80, 80];
        let giant = [0, 0, 120, 120];
        let shifted = [64, 40, 104, 80];
        let neighbor = [79, 40, 119, 80];
        let mut boxes = vec![(face, true); 6];
        boxes.extend([(giant, false), (shifted, false), (neighbor, false)]);
        assert_eq!(consolidate(boxes, [120, 120]), vec![face, neighbor]);
        for other in [giant, shifted, [50, 50, 60, 60]] {
            let mut boxes = vec![(face, true); 6];
            boxes.push((other, true));
            assert_eq!(consolidate(boxes, [120, 120]).len(), 2);
        }
    }

    #[test]
    fn consensus_limits_outlier_padding() {
        let a = ([10, 10, 50, 50], false);
        let b = ([16, 10, 56, 50], false);
        assert_eq!(consolidate(vec![a, a, b], [80, 80]), vec![[11, 10, 54, 50]]);
        assert_eq!(consolidate(vec![a, b], [80, 80]), vec![[10, 10, 56, 50]]);
        assert_eq!(consolidate(vec![a, a, b], [56, 80]), vec![[11, 10, 56, 50]]);
    }

    #[test]
    fn consolidate_preserves_edges_and_neighbors() {
        let a = [0, 0, 20, 20];
        let b = [2, 1, 22, 21];
        let neighbor = [18, 0, 38, 20];
        for boxes in [vec![a, b, a, neighbor], vec![neighbor, b, a, a]] {
            let hits = boxes.into_iter().map(|b| (b, false)).collect();
            assert_eq!(consolidate(hits, [40, 40]), vec![[0, 0, 22, 21], neighbor]);
        }
    }

    fn portrait(size: u32) -> RgbaImage {
        image::load_from_memory(include_bytes!(
            "../../../experiments/face-masking/fixtures/astronaut.png"
        ))
        .unwrap()
        .resize_exact(size, size, imageops::Triangle)
        .to_rgba8()
    }

    #[test]
    fn oriented_pair_signed_png() {
        let small = portrait(256);
        let mut pair = RgbaImage::new(512, 256);
        imageops::replace(&mut pair, &small, 0, 0);
        imageops::replace(&mut pair, &imageops::rotate90(&small), 256, 0);
        let mut input = vec![];
        let mut encoder = JpegEncoder::new_with_quality(&mut input, 95);
        encoder
            .set_exif_metadata(
                b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0".to_vec(),
            )
            .unwrap();
        encoder
            .encode_image(&image::DynamicImage::ImageRgba8(imageops::rotate270(&pair)).to_rgb8())
            .unwrap();
        let (png, result) =
            scrub_with_image_filter(&input, ScrubOptions::default(), None, None, Some(mask))
                .unwrap();
        assert!(result.verified_clean);
        let receipt = serde_json::to_string(&result.receipt).unwrap();
        assert!(verify_receipt_json(&receipt, None).valid);
        assert!(receipt.contains("Visual review required"));
        assert!(!verify_receipt_json(&receipt.replace("YuNet", "Other"), None).valid);
        let out = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(out.dimensions(), (512, 256));
        // Hand-marked half-open face rectangle at half scale and its clockwise copy.
        for y in 30..90 {
            for x in 85..140 {
                assert_eq!(out[(x, y)], Rgba([0, 0, 0, 255]));
                assert_eq!(out[(511 - y, x)], Rgba([0, 0, 0, 255]));
            }
        }
        let black = out.pixels().filter(|p| p.0 == [0, 0, 0, 255]).count();
        eprintln!(
            "pair black pixels {black}, outside labels {} of {}",
            black - 6600,
            512 * 256 - 6600
        );
        assert!(black < 512 * 256 / 2);
    }

    #[test]
    fn clipped_and_mirrored() {
        let crop = imageops::crop_imm(&portrait(256), 99, 0, 157, 256).to_image();
        let mut pair = RgbaImage::new(314, 256);
        imageops::replace(&mut pair, &crop, 0, 0);
        imageops::replace(&mut pair, &imageops::flip_horizontal(&crop), 157, 0);
        let note = mask(&mut pair).unwrap();
        assert!(!note.contains("(0 YuNet"));
        for y in 30..90 {
            for x in 0..41 {
                assert_eq!(pair[(x, y)], Rgba([0, 0, 0, 255]));
                assert_eq!(pair[(313 - x, y)], Rgba([0, 0, 0, 255]));
            }
        }
    }
    #[test]
    fn refuses_blank_and_evaluates_hard_cases() {
        let mut blank = RgbaImage::from_pixel(128, 128, Rgba([255, 0, 0, 0]));
        assert!(mask(&mut blank).is_err());
        assert!(blank.pixels().all(|p| p.0 == [255; 4]));
        let mut occluded = portrait(256);
        for y in 43..58 {
            for x in 85..140 {
                occluded[(x, y)] = Rgba([120, 120, 120, 255]);
            }
        }
        let mut tiny = portrait(64);
        mask(&mut tiny).unwrap();
        for y in 7..23 {
            for x in 21..35 {
                assert_eq!(tiny[(x, y)], Rgba([0, 0, 0, 255]));
            }
        }
        let mut mixed = RgbaImage::new(512, 256);
        imageops::replace(&mut mixed, &portrait(256), 0, 0);
        imageops::replace(&mut mixed, &occluded, 256, 0);
        mask(&mut occluded).unwrap();
        for y in 30..90 {
            for x in 85..140 {
                assert_eq!(occluded[(x, y)], Rgba([0, 0, 0, 255]));
            }
        }
        // Check both detectors can contribute to the same export.
        mask(&mut mixed).unwrap();
        let covered =
            (30..90).all(|y| (85..140).all(|x| mixed[(256 + x, y)] == Rgba([0, 0, 0, 255])));
        assert!(covered);
    }
}
