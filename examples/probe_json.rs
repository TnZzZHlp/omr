fn main() {
    let bytes = std::fs::read("/tmp/mb.json").unwrap();
    match omr::Template::parse_json(&bytes) {
        Ok(t) => println!("OK pages={} blocks={}", t.pages.len(),
                          t.pages.iter().map(|p| p.blocks.len()).sum::<usize>()),
        Err(e) => println!("ERR {e}"),
    }
}
