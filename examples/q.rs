fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = omr::Template::open(&a[1]).expect("template");
    for f in &a[2..] {
        let scan = omr::Gray::open(f).expect("image");
        match omr::recognize::register_scan(&t, 0, &scan, None, Default::default()) {
            Ok(r) => println!("{f}: barcode={:?}", r.barcode.as_ref().map(|b| b.text.clone())),
            Err(e) => println!("{f}: ERR {e}"),
        }
    }
}
