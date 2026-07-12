"""
gen_inline.py
Reads house_prices.csv and writes csv_inline.js with the data embedded
as a JavaScript template-literal variable, safe for use in file:// pages.
"""
import pathlib

csv_path = pathlib.Path(__file__).parent / "house_prices.csv"
out_path  = pathlib.Path(__file__).parent / "csv_inline.js"

content = csv_path.read_text(encoding="utf-8").strip()

# Only escape backticks (backslashes don't appear in this CSV)
content = content.replace("`", r"\`")

js = "const CSV_DATA = `" + content + "`;\n"
out_path.write_text(js, encoding="utf-8")
print(f"Written {len(js):,} chars -> {out_path.name}")
