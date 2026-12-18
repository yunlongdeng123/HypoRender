"""Check local media, geometric fallback, controls and width in Chrome."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def check(page, raw, fallback):
    page.click(f'[data-case="{raw}"]')
    page.wait_for_function("document.querySelectorAll('figure[data-state]').length===6",timeout=12000)
    page.wait_for_function("document.querySelectorAll('.viewer svg rect').length===6")
    cards = page.locator('figure').evaluate_all("els=>els.map(el=>el.dataset.state)")
    expected = 6 if raw==184 else 5
    if cards.count("missing" if fallback else "ready") != expected or cards.count("projection") != 6-expected:
        raise ValueError(f"Unexpected states {cards}")
    if page.evaluate("document.documentElement.scrollWidth>window.innerWidth"):
        raise ValueError("Horizontal overflow")
    if page.locator("#paths a").count() != (0 if fallback else 2):
        raise ValueError("Unexpected media links")
    return cards


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--chrome", default="C:/Program Files/Google/Chrome/Application/chrome.exe")
    args.add_argument("--data-only", action="store_true")
    options=args.parse_args()
    errors=[]
    url=(HERE/"index.html").as_uri()
    sources=["index.html","projections.js","coverage.json","build_review.py","check_page.py"]
    report={"sha256":{s:sha256((HERE/s).read_bytes()).hexdigest() for s in sources},"tests":[]}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=options.chrome,headless=True)
        report["chrome"]=browser.version
        page=browser.new_page()
        page.on("pageerror",lambda e: errors.append(str(e)))
        for mode in (["data"] if options.data_only else ["media","data"]):
            for width in [1440,820,375]:
                page.set_viewport_size({"width":width,"height":940})
                page.goto(url+("?data=1" if mode=="data" else ""))
                test={"mode":mode,"width":width,"raw":{}}
                page.click("summary")
                for raw in [184,51,58]:
                    test["raw"][raw]=check(page,raw,mode=="data")
                page.click("#outline")
                if page.locator("figure[data-state=ready] svg:visible").count():
                    raise ValueError("Overlay still enabled")
                page.click("#zoom")
                check(page,58,mode=="data")
                report["tests"].append(test)
        browser.close()
    if errors:
        raise ValueError(errors)
    report["page_errors"]=errors
    if not options.data_only:
        (HERE/"browser.json").write_text(json.dumps(report,indent=1)+"\n",encoding="utf8")
    print("Passed",len(report["tests"]),"mode/width checks")


if __name__=="__main__":
    main()
