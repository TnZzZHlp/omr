use omr::Gray;
use omr::recognize::{register_scan, Options};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = omr::Template::open(&a[1]).expect("template");
    let scan = Gray::open(&a[2]).expect("image");
    match register_scan(&t, 0, &scan, None, Options::default()) {
        Ok(r) => {
            println!("barcode   = {:?}", r.barcode);
            println!("candidate = {:?}", r.candidate_number);
            println!("page_num  = {:?}", r.page_number);
            println!("absent    = {:?}", r.absent);
        }
        Err(e) => println!("ERR {e}"),
    }
}
