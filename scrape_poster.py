import json
import random
import re
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import sync_playwright

REVIEWS_PATH = Path("data/reviews_raw.jsonl")
POSTERS_DIR = Path("data/posters")
PROFILE_DIR = Path("chrome_profile")
MANIFEST_PATH = Path("data/poster_manifest.json")

POSTERS_DIR.mkdir(parents=True, exist_ok=True)


def wait_until_passed_cf(page, max_wait_sec: int = 90) -> bool:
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


def slug_fallback_title(slug: str) -> tuple[str, str | None]:
    clean = slug.strip().replace("=", "-")
    year = None
    m = re.search(r"-(19\d\d|20\d\d)$", clean)
    if m:
        year = m.group(1)
        clean = clean[: m.start()]
    return re.sub(r"-+", " ", clean).strip(), year


def get_film_title_from_letterboxd(page, slug: str) -> tuple[str, str | None]:
    url = f"https://letterboxd.com/film/{slug}/"
    page.goto(url, wait_until="domcontentloaded", timeout=45000)
    if not wait_until_passed_cf(page, max_wait_sec=90):
        return slug_fallback_title(slug)

    page.wait_for_timeout(1000)
    soup = BeautifulSoup(page.content(), "html.parser")

    title_el = soup.select_one("h1.headline-1, section.production-masthead h1")
    title = title_el.get_text(" ", strip=True) if title_el else ""

    year_el = soup.select_one("div.releaseyear a, span.releasedate a, small.number a")
    year = year_el.get_text(strip=True) if year_el else None

    if not title:
        og_title = soup.select_one('meta[property="og:title"]')
        if og_title and og_title.get("content"):
            raw_t = og_title["content"].strip()
            m_y = re.search(r"\((\d{4})\)", raw_t)
            if m_y:
                year = year or m_y.group(1)
            title = re.sub(r"\s*\(\d{4}\).*$", "", raw_t).strip()

    if not title:
        return slug_fallback_title(slug)

    return re.sub(r"\s+", " ", title).strip(), year


def save_verified_poster_bytes(raw: bytes, dest_path: Path) -> tuple[bool, str]:
    img = Image.open(BytesIO(raw))
    img.verify()

    img = Image.open(BytesIO(raw)).convert("RGB")
    w, h = img.size
    if w < 180 or h < 250 or h <= w:
        return False, f"bukan rasio/ukuran poster potret ({w}x{h})"

    img.save(dest_path, format="JPEG", quality=92)
    return True, f"ok ({w}x{h})"


def search_candidate_image_urls(page, query_str: str) -> list[str]:
    search_url = f"https://www.bing.com/images/search?q={quote(query_str)}&qft=+filterui:aspect-tall"
    page.goto(search_url, wait_until="domcontentloaded", timeout=45000)
    page.wait_for_timeout(1800)

    soup = BeautifulSoup(page.content(), "html.parser")
    candidates: list[str] = []

    for a_tag in soup.select("a.iusc"):
        m_attr = a_tag.get("m")
        if not m_attr:
            continue
        try:
            meta = json.loads(m_attr)
            murl = meta.get("murl")
            if isinstance(murl, str) and murl.startswith("http"):
                candidates.append(murl)
        except Exception:
            continue

    seen = set()
    uniq = []
    for u in candidates:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq[:12]


def get_film_ids(reviews_jsonl: Path) -> list[str]:
    if not reviews_jsonl.exists():
        return []
    seen = []
    seen_set = set()
    with reviews_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            fid = (json.loads(line).get("film_id") or "").strip()
            if fid and fid not in seen_set:
                seen_set.add(fid)
                seen.append(fid)
    return seen


def run_poster_scraper_no_api(
    film_ids: list[str] | None = None,
    limit: int | None = 5,
) -> None:
    ids = film_ids if film_ids is not None else get_film_ids(REVIEWS_PATH)
    if not ids:
        print("Belum ada film_id di reviews_raw.jsonl.")
        return

    if limit is not None:
        ids = ids[:limit]
        print(f"Mode uji coba: memproses {len(ids)} film pertama...")

    manifest: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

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

        for idx, fid in enumerate(ids, start=1):
            dest = POSTERS_DIR / f"{fid}.jpg"
            prev = manifest.get(fid, {})
            if dest.exists() and dest.stat().st_size > 0 and prev.get("status") == "ok":
                continue

            try:
                film_title, year = get_film_title_from_letterboxd(page, fid)
                query_str = f"{film_title} {year or ''} movie poster".strip()
                urls = search_candidate_image_urls(page, query_str)

                saved = False
                last_reason = "no_valid_candidate"

                for img_url in urls:
                    try:
                        req = Request(
                            img_url,
                            headers={
                                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                                "Referer": "https://www.bing.com/",
                            },
                        )
                        with urlopen(req, timeout=15) as resp:
                            raw = resp.read()
                        ok, info = save_verified_poster_bytes(raw, dest)
                        if ok:
                            print(f"[{idx}/{len(ids)}] {fid} ('{film_title}'): tersimpan ({info})")
                            manifest[fid] = {
                                "status": "ok",
                                "file": str(dest),
                                "film_title": film_title,
                                "year": year,
                                "poster_url": img_url,
                            }
                            saved = True
                            break
                        last_reason = info
                    except Exception as e_img:
                        last_reason = str(e_img)
                        continue

                if not saved:
                    if dest.exists():
                        dest.unlink()
                    print(f"[{idx}/{len(ids)}] {fid} ('{film_title}'): gagal -> {last_reason}")
                    manifest[fid] = {
                        "status": "failed",
                        "reason": last_reason,
                        "film_title": film_title,
                        "year": year,
                    }

            except Exception as exc:
                print(f"[{idx}/{len(ids)}] {fid}: error -> {exc}")
                manifest[fid] = {"status": "failed", "reason": str(exc)}

            MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            time.sleep(random.uniform(1.5, 2.8))

        context.close()

    ok_cnt = sum(1 for v in manifest.values() if v.get("status") == "ok")
    print(f"Selesai! Poster valid: {ok_cnt}/{len(ids)} di {POSTERS_DIR}")


if __name__ == "__main__":
    run_poster_scraper_no_api(limit=None)