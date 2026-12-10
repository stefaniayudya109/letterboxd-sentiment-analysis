import hashlib
import json
import random
import re
import time
from pathlib import Path
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

SALT = "Letterboxd_ML"
PROFILE_DIR = Path("chrome_profile")
DATA_DIR = Path("data")
CKPT_DIR = DATA_DIR / "checkpoints_film"
OUT_PATH = DATA_DIR / "reviews_raw.jsonl"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def hash_user(username: str | None) -> str:
    clean = (username or "anonymous").strip().lower()
    return hashlib.sha256(f"{SALT}:{clean}".encode("utf-8")).hexdigest()[:16]


def _extract_stars_from_text(raw: str) -> float | None:
    if not raw:
        return None

    full_stars = raw.count("★")
    half_star = 0.5 if ("½" in raw or "half" in raw.lower()) else 0.0
    if full_stars > 0 or half_star > 0:
        return full_stars + half_star

    m_num = re.search(r"(\d+(?:\.\d+)?)", raw)
    if m_num:
        val = float(m_num.group(1))
        return val / 2.0 if val > 5.0 else val

    return None


def parse_rating_stars(item_el) -> tuple[str, float | None]:
    """
    Kembalikan (raw_rating, rating_bintang skala 0.5-5.0).
    Mendukung <svg class="glyph -rating" aria-label="★★½"> maupun struktur lama.
    """
    if not item_el:
        return "", None

    candidates = item_el.select(
        "svg.glyph.-rating, svg[class*='rating'], span.rating, [class*='rated-'], [data-rating]"
    )

    for el in candidates:
        aria = (el.get("aria-label") or "").strip()
        title_el = el.select_one("title")
        title_txt = title_el.get_text(" ", strip=True) if title_el else ""
        text_txt = " ".join(el.get_text(" ", strip=True).split())
        data_rating = (el.get("data-rating") or "").strip()
        classes = " ".join(el.get("class") or [])

        raw = aria or title_txt or text_txt or data_rating

        stars = _extract_stars_from_text(raw)
        if stars is not None:
            return raw, stars

        m_rated = re.search(r"\brated-(\d+)\b", classes)
        if m_rated:
            return raw or f"rated-{m_rated.group(1)}", float(m_rated.group(1)) / 2.0

    return "", None


def rating_to_3class(stars: float | None) -> int | None:
    """
    0 = Negatif (<= 2.0)
    1 = Netral  (2.5 - 3.0)
    2 = Positif (>= 3.5)
    """
    if stars is None:
        return None
    if stars <= 2.0:
        return 0
    if stars <= 3.0:
        return 1
    if stars >= 3.5:
        return 2
    return None


def wait_until_passed_cf(page, max_wait_sec: int = 90) -> bool:
    """Tunggu sampai halaman lepas dari 'Just a moment...' Cloudflare."""
    start = time.time()
    prompted = False
    while time.time() - start < max_wait_sec:
        title = (page.title() or "").lower()
        if "just a moment" not in title and "attention required" not in title and title.strip() != "":
            return True
        if not prompted:
            print(">>> Cloudflare aktif! Silakan klik verifikasi di jendela Chrome yang terbuka...")
            prompted = True
        page.wait_for_timeout(2000)
    return False


def parse_letterboxd_reviews(html: str, film_id: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []

    for item in soup.select("li.film-detail, article.production-viewing"):
        body_el = item.select_one("div.body-text, div.js-review-body")
        if not body_el:
            continue

        for more_btn in body_el.select("a.reveal, span.more"):
            more_btn.decompose()

        review_text = " ".join(body_el.get_text(" ", strip=True).split())
        if len(review_text) < 20:
            continue

        user_el = item.select_one("strong.name, a.avatar")
        username = None
        if user_el:
            username = user_el.get_text(strip=True) or user_el.get("href", "").strip("/")

        # Disimpan hanya untuk pembuatan label ground-truth (BUKAN fitur input model)
        raw_rating, rating_bintang = parse_rating_stars(item)
        label_3kelas = rating_to_3class(rating_bintang)

        rid = hashlib.sha256(
            f"{film_id}:{hash_user(username)}:{review_text[:80]}".encode("utf-8")
        ).hexdigest()[:16]

        rows.append(
            {
                "review_id": rid,
                "film_id": film_id,
                "user_hash": hash_user(username),
                "review_text": review_text,
                "raw_rating": raw_rating,
                "rating_bintang": rating_bintang,
                "label_3kelas": label_3kelas,
            }
        )
    return rows


def rebuild_combined_jsonl() -> int:
    seen_ids = set()
    total = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for ckpt in sorted(CKPT_DIR.glob("*.jsonl")):
            with ckpt.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rid = rec["review_id"]
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        total += 1
    return total


def scrape_letterboxd(film_slugs: list[str], max_pages: int = 20) -> None:
    pending = [s for s in film_slugs if not (CKPT_DIR / f"{s}.jsonl").exists()]
    print(f"Total film: {len(film_slugs)} | Sudah ada checkpoint: {len(film_slugs) - len(pending)} | Akan di-scrape: {len(pending)}")

    with sync_playwright() as p:
        try:
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(PROFILE_DIR),
                channel="chrome",
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                viewport={"width": 1280, "height": 800},
                locale="id-ID",
            )
        except Exception:
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(PROFILE_DIR),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                viewport={"width": 1280, "height": 800},
                locale="id-ID",
            )

        page = context.pages[0] if context.pages else context.new_page()
        page.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

        for slug in pending:
            ckpt_file = CKPT_DIR / f"{slug}.jsonl"
            film_seen = set()
            film_rows = []

            for page_num in range(1, max_pages + 1):
                url = f"https://letterboxd.com/film/{slug}/reviews/by/activity/page/{page_num}/"
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=45000)
                    if not wait_until_passed_cf(page, max_wait_sec=90):
                        print(f"[{slug} p.{page_num}] gagal melewati Cloudflare dalam 90 detik, skip halaman.")
                        continue

                    page.wait_for_timeout(1500)
                    records = parse_letterboxd_reviews(page.content(), slug)
                    added = 0
                    for rec in records:
                        if rec["review_id"] not in film_seen:
                            film_seen.add(rec["review_id"])
                            film_rows.append(rec)
                            added += 1

                    total_global = len(film_rows)
                    print(f"[{slug} p.{page_num}] +{added} ulasan (film ini: {total_global})")
                    if len(records) == 0:
                        break
                except Exception as exc:
                    print(f"[{slug} p.{page_num}] error: {exc}")

                time.sleep(random.uniform(2.5, 4.5))

            with ckpt_file.open("w", encoding="utf-8") as f:
                for rec in film_rows:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"Checkpoint tersimpan: {ckpt_file.name} ({len(film_rows)} ulasan)")

        context.close()

    total_merged = rebuild_combined_jsonl()
    print(f"Selesai! Total ulasan unik tersimpan di {OUT_PATH}: {total_merged}")


if __name__ == "__main__":
    films = [
        "marlina-the-murderer-in-four-acts",
        "a-copy-of-my-mind",
        "aruna-dan-lidahnya",
        "autobiography",
        "like-and-share",
        "siksa-kubur",
        "vina-sebelum-7-hari",
        "kaka-boss",
        "sekawan-limo",
        "lemantun",
        "the-raid",
        "the-raid-2",
        "budi-pekerti",
        "sosok-ketiga",
        "sewu-dino",
        "mickey-17",
        "a-complete-unknown",
        "conclave-2024",
        "challengers",
        "longlegs",
        "furiosa-a-mad-max-saga",
        "twisters-2024",
        "beetlejuice-beetlejuice",
        "companion-2025",
        "novocaine-2025",
        "black-bag",
        "drop-2025",
        "final-destination-bloodlines",
        "jurassic-world-rebirth",
        "the-batman-part-ii",
        "avengers-doomsday",
        "spider-man-brand-new-day",
        "toy-story-5",
        "shrek-5",
        "norma-antarmenantu",
        "ketindihan",
        "sumala",
        "sang-adili",
        "pangku",
        "agak-laen-menyala-pantiku",
        "jumbo-2025",
        "pabrik-gula",
        "petaka-gunung-gede",
        "sore-istri-dari-masa-depan",
        "komang",
        "jalan-pulang",
        "qodrat-2",
        "pengepungan-di-bukit-duri",
        "perayaan-mati-rasa",
        "1-kakak-7-ponakan",
        "janur-ireng",
        "danur-the-last-chapter",
        "ghost-in-the-cell",
        "jangan-buang-ibu",
        "alas-roban",
        "laut-bercerita",
        "monster-pabrik-rambut",
        "elemental",
        "turning-red",
        "encanto",
        "luca-2021",
        "raya-and-the-last-dragon",
        "the-housemaids",
        "murder-on-the-orient-express",
        "crooked-house",
        "death-on-the-nile",
        "knives-out",
        "gone-girl",
        "the-autopsy-of-jane-doe",
        "wake-up-death-man",
        "shutter-island",
        "anchor-2022",
        "how-to-make-millions-before-grandma-dies",
        "home-sweet-loan",
        "a-man-called-otto",
        "la-la-land",
        "inside-out-2",
        "inside-out-2015",
        "obsession-2025",
        "backrooms",
        "better-off-dead-2025",
        "project-hail-mary",
        "tinker-bell-2008",
        "tinker-bell-and-the-lost-treasure",
        "tinker-bell-and-the-great-fairy-rescue",
        "secret-of-the-wings-2012",
        "the-pirate-fairy-2014",
        "tinker-bell-and-the-legend-of-the-neverbeast-2015",
        "pixie-hollow-games-2011",
        "pixie-hollow-bake-off-2013",
        "the-little-mermaid-2023",
        "ali-ratu-ratu-queens",
        "penyalin-cahaya",
        "perempuan-tanah-jahanam-2019",
        "gadis-kretek-2023",
        "laskar-pelangi-2008",
        "bumi-manusia-2019",
        "na-willa-2026",
        "tenggelamnya-kapal-van-der-wijk-2013",
        "sabtu-bersama-bapak-2016",
        "kkn-di-desa-penari-2022",
        "my-stupid-boss-2016",
        "perahu-kertas-2017",
        "dilan-1990-2018",
        "ada-apa-dengan-cinta-2002",
        "ada-apa-dengan-cinta-2-2016",
        "hafalan-shalat-delisa-2011",
        "imperfect-2019",
        "nanti-kita-cerita-tentang-hari-ini",
        "dua-garis-biru",
        "jatuh-cinta-seperti-di-film-film",
        "bebas-2019",
        "a-copy-of-my-mind",
        "27-steps-of-may",
        "kucumbu-tubuh-indahku",
        "para-perasuk",
        "sang-penari",
        "before-now-then",
        "seperti-dendam-rindu-harus-dibayar-tuntas",
        "eiffel-im-in-love",
        "eiffel-im-in-love-2",
        "sweet-twenty-2017",
        "mencuri-raden-saleh",
        "dignitate-2020",
        "miracle-in-cell-no-7-2022",
        "marmut-merah-jambu",
        "jakarta-vs-everybody",
        "keluarga-cemara",
        "keluarga-cemara-2",
        "suzanna-blood-demon",
        "petualangan-sherina",
        "petualangan-sherina-2",
        "ngeri-ngeri-sedap",
        "cek-toko-sebelah",
        "agak-laen",
        "pengepungan-di-bukit-duri",
        "kartini",
        "janji-joni",
        "surat-untuk-masa-mudaku",
        "bolehkah-sekali-saja-kumenangis",
        "keluarga-super-irit",
        "senin-harga-naik",
        "ayah-ini-arahnya-ke-mana-ya",
        "jalan-yang-jauh-jangan-lupa-pulang",
        "habibie-ainun-2012",
        "dopamin",
        "sehidup-semati",
        "pengabdi-setan",
        "pengabdi-setan-2-communion",
        "impetigore",
        "the-queen-of-black-magic-2019",
        "may-the-devil-take-you",
        "may-the-devil-take-you-too",
        "keramat",
        "keramat-2-caruban-larang",
        "makmum",
        "makmum-2",
        "danur-i-can-see-ghosts",
        "danur-2-maddah",
        "danur-3-sunyaruri",
        "ivanna",
        "asib",
        "kuntilanak-2018",
        "mangkujiwo",
        "mangkujiwo-2",
        "qodrat",
        "waktu-maghrib",
        "khanzab",
        "pamali",
        "pamali-dusun-pocong",
        "di-ambang-kematian",
        "kisah-tanah-jawa-pocong-gundul",
        "kultus-iblis",
        "trindad",
        "pintu-terlarang",
        "modus-anomali",
        "macabre",
        "kala",
        "the-night-comes-for-us",
        "headshot",
        "the-big-4",
        "13-bombs",
        "gundala",
        "sri-asih",
        "virgo-and-the-sparklings",
        "poseidon",
        "galih-dan-ratna",
        "posesif",
        "love-for-sale",
        "love-for-sale-2",
        "teman-tapi-menikah",
        "teman-tapi-menikah-2",
        "dilan-1991",
        "milea-suara-dari-dilan",
        "ancika-dia-yang-bersamaku-1995",
        "mariposa",
        "dear-nathan",
        "habibie-ainun-3",
        "rudy-habibie",
        "surga-yang-tak-dirindukan",
        "ayat-ayat-cinta",
        "ayat-ayat-cinta-2",
        "5-cm",
        "sang-pemimpi",
        "negeri-5-menara",
        "99-cahaya-di-langit-eropa",
        "soekarno",
        "guru-guru-gokil",
        "yowis-ben",
        "yowis-ben-2",
        "yowis-ben-3",
        "yowis-ben-finale",
        "wkwkland",
        "susah-sinyal",
        "milly-mamet",
        "koala-kumal",
        "kambingjantan",
        "raditya-dika-hangout",
        "single",
        "single-part-2",
        "orang-kaya-baru",
        "ghost-writer",
        "ghost-writer-2",
        "sabar-ini-ujian",
        "ben-jody",
        "filosofi-kopi",
        "filosofi-kopi-2-ben-jody",
        "mencari-hilal",
        "ziarah",
        "siti",
        "turah",
        "tarung-sarung",
        "ali-topan",
        "dua-hati-biru",
        "architecture-of-love",
        "heartbreak-motel",
        "kabut-berduri",
        "women-from-rote-island",
        "tuhan-izinkan-aku-berdosa",
        "laura-a-true-story-of-a-fighter",
        "kupang",
        "kuasa-gelap",
        "bila-esok-ibu-tiada",
        "2nd-miracle-in-cell-no-7",
    ]
    scrape_letterboxd(films, max_pages=25)