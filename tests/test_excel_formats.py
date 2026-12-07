"""Every Excel format reads the same: .xlsx, old .xls, binary .xlsb and OpenDocument .ods, and misnamed exports.

The fixtures in tests/fixtures/excel were saved by Microsoft Excel from the .xlsx of the same name (the .ods by
pandas' OpenDocument writer), so each set holds the same cells in four formats.
"""
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ingest import build_table, inspect_file, script_block
from app.main import app
from app.recipe_ops import RecipeError, file_kind, read_grid
from app.schemas import DataRecipe
from app.science import sheets, workbook

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "excel"
OTHER_FORMATS = ["xls", "xlsb", "ods"]
GROUPS = ["Vehicle Control", "Drug 25mg/kg", "Drug 50mg/kg"]
client = TestClient(app)


def fixture(name, ext):
    return FIXTURES / f"{name}.{ext}"


# ---------------------------------------------------------------------------- putting files together

@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_every_format_gives_the_same_cells_as_xlsx(ext):
    for sheet in ["Customers", "Orders"]:
        expected = read_grid(fixture("campaign_book", "xlsx"), sheet)
        pd.testing.assert_frame_equal(read_grid(fixture("campaign_book", ext), sheet), expected)
    grid = read_grid(fixture("campaign_book", ext), "Customers")
    assert grid.iloc[4].tolist() == ["00123", "New", "2024-03-04 00:00:00", "12.5", "1"]


@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_every_sheet_header_and_footer_is_found(ext):
    found = [(f.sheet, f.header_row, f.footer_rows, f.rows, f.columns) for f in inspect_file(fixture("campaign_book", ext))]
    assert found == [(f.sheet, f.header_row, f.footer_rows, f.rows, f.columns)
                     for f in inspect_file(fixture("campaign_book", "xlsx"))]
    assert found[0][:4] == ("Customers", 3, 2, 4)


def customers_recipe(file):
    return DataRecipe(steps=[{"op": "read_table", "file": file, "sheet": "Customers", "header_row": 3,
                              "footer_rows": 2, "into": "customers", "status": "confirmed"}], output="customers")


@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_the_script_rebuilds_the_same_table_from_the_original_file(ext, tmp_path):
    (tmp_path / f"campaign_book.{ext}").write_bytes(fixture("campaign_book", ext).read_bytes())
    plan = customers_recipe(f"campaign_book.{ext}")
    built = build_table(plan, tmp_path)
    assert built.sha256 == build_table(customers_recipe("campaign_book.xlsx"), FIXTURES).sha256
    script = script_block(plan)
    assert "python-calamine 0." in script
    (tmp_path / "rebuild.py").write_text(script)
    subprocess.run([sys.executable, "rebuild.py"], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert hashlib.sha256((tmp_path / "analysis_table.csv").read_bytes()).hexdigest() == built.sha256


@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_upload_accepts_every_format(ext):
    raw = fixture("campaign_book", ext).read_bytes()
    out = client.post("/api/sources", files=[("files", (f"pull.{ext}", raw, "application/octet-stream"))])
    assert out.status_code == 200, out.text
    assert "Customers" in json.dumps(out.json())


def test_an_xls_that_is_really_tab_separated_text_is_read_as_text(tmp_path):
    path = tmp_path / "export.xls"
    path.write_text("Report\nid\tspend\n001\t5\n002\t7\n")
    assert file_kind(path) == "text"
    found = inspect_file(path)
    assert (found[0].delimiter, found[0].header_row, found[0].columns, found[0].rows) == ("\t", 1, ["id", "spend"], 2)


@pytest.mark.parametrize("name", ["keys.csv", "keys.xls"])
def test_text_starting_with_a_column_named_pk_is_not_taken_for_a_zip(tmp_path, name):
    path = tmp_path / name
    path.write_text("PK,spend\n1,5\n2,7\n")
    assert file_kind(path) == "text"
    found = inspect_file(path)
    assert (found[0].columns, found[0].rows) == (["PK", "spend"], 2)


@pytest.mark.parametrize("name", ["ages.csv", "ages.xls"])
def test_text_starting_with_a_column_named_like_a_tag_is_not_taken_for_a_web_page(tmp_path, name):
    path = tmp_path / name
    path.write_text("<18,18-65,>65\n10,20,30\n11,21,31\n")
    assert file_kind(path) == "text"
    assert inspect_file(path)[0].columns == ["<18", "18-65", ">65"]


def test_a_csv_is_only_refused_by_name_checks_when_it_has_an_excel_name(tmp_path):
    path = tmp_path / "notes.csv"
    path.write_text("<html> is a column name here,x\n1,2\n3,4\n")
    assert file_kind(path) == "text"
    path.rename(tmp_path / "notes.xls")
    with pytest.raises(RecipeError, match="web page"):
        file_kind(tmp_path / "notes.xls")


@pytest.mark.parametrize("start", [b"<!DOCTYPE html><html>", b"  <html><body>", b"<?xml version='1.0'?><Workbook>",
                                   b"<table><tr><td>id</td></tr></table>", b"\xef\xbb\xbf<HTML>"])
def test_real_web_pages_and_xml_are_still_explained(tmp_path, start):
    path = tmp_path / "export.xls"
    path.write_bytes(start + b"\n")
    with pytest.raises(RecipeError, match="web page"):
        file_kind(path)


def test_science_still_explains_a_text_file_with_an_excel_name_that_starts_with_pk():
    out = client.post("/api/science/upload", files={"file": ("keys.xlsx", b"PK,spend\n1,5\n2,7\n", "text/plain")})
    assert out.status_code == 400 and "isn't really an Excel workbook" in out.json()["detail"]


def test_excels_unicode_text_export_is_read(tmp_path):
    path = tmp_path / "export.txt"
    path.write_bytes("id\tname\n001\tZoë\n002\tJosé\n".encode("utf-16"))
    found = inspect_file(path)
    assert found[0].columns == ["id", "name"] and found[0].rows == 2
    assert read_grid(path, delimiter="\t").iloc[1].tolist() == ["001", "Zoë"]


@pytest.mark.parametrize("raw, words", [
    (b"<html><body><table><tr><td>id</td></tr></table></body></html>", "web page"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 600, "password"),
    (b"PK\x03\x04 not really a zip", "damaged"),
    (b"\x00\x01\x02\x03 binary junk", "isn't a spreadsheet"),
])
def test_files_that_cant_be_read_say_what_to_do(tmp_path, raw, words):
    path = tmp_path / "pull.xls"
    path.write_bytes(raw)
    with pytest.raises(RecipeError, match=words) as problem:
        inspect_file(path)
    assert "Save As" in str(problem.value)


def test_a_zip_of_other_files_says_to_unzip_it(tmp_path):
    import zipfile
    path = tmp_path / "pull.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.csv", "x\n1\n")
    with pytest.raises(RecipeError, match="Unzip it"):
        inspect_file(path)


# ---------------------------------------------------------------------------- science mode

@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_science_reads_every_format_exactly_like_xlsx(ext):
    expected = workbook.propose(fixture("science_book", "xlsx").read_bytes())
    raw = fixture("science_book", ext).read_bytes()
    found = workbook.propose(raw)
    assert found["plan"] == expected["plan"] and found["summary"] == expected["summary"]
    assert sheets.table_sha256(sheets.build_table(raw, found["plan"])) == \
        sheets.table_sha256(sheets.build_table(fixture("science_book", "xlsx").read_bytes(), expected["plan"]))


def test_science_keeps_cells_in_place_when_a_sheet_starts_below_a1(monkeypatch):
    import openpyxl
    book = openpyxl.Workbook()
    book.active["C4"], book.active["D5"] = 5, "x"
    out = io.BytesIO()
    book.save(out)
    monkeypatch.setattr(sheets, "_modern", lambda raw: False)     # read it the way an .xls, .xlsb or .ods is read
    copied = sheets.load(out.getvalue()).worksheets[0]
    assert (copied["C4"].value, copied["D5"].value, copied["A1"].value) == (5, "x", None)


def test_science_converted_cells_match_openpyxl_cell_for_cell():
    original = sheets.load(fixture("science_book", "xlsx").read_bytes())
    for ext in OTHER_FORMATS:
        copied = sheets.load(fixture("science_book", ext).read_bytes())
        assert original.sheetnames == copied.sheetnames
        for a, b in zip(original.worksheets, copied.worksheets):
            assert [[c.value for c in row] for row in a.iter_rows()] == [[c.value for c in row] for row in b.iter_rows()]


@pytest.mark.parametrize("ext", OTHER_FORMATS)
def test_science_upload_keeps_the_original_file_and_the_script_reads_it(ext, tmp_path):
    raw = fixture("science_book", ext).read_bytes()
    out = client.post("/api/science/upload", files={"file": (f"House comparison.{ext}", raw, "application/octet-stream")})
    assert out.status_code == 200, out.text
    d = out.json()
    assert d["name"] == f"House comparison.{ext}" and d["workbook"]["confirmed"] is False
    data = client.get(f"/api/science/datasets/{d['dataset_id']}/data")
    assert data.content == raw and "officedocument" not in data.headers["content-type"]
    client.post(f"/api/science/datasets/{d['dataset_id']}/confirm")
    spec = dict(analysis="compare_groups", layout="long", groups=GROUPS, group_col="Group", value_col="Value",
                subject_col="Animal", subset_col="Day", subset_value="12", paired=False, method="means",
                equal_spread=False, followup="vs_control", control="Vehicle Control", assignment="random")
    rep = client.post("/api/science/run", json={"dataset_id": d["dataset_id"], "spec": spec})
    assert rep.status_code == 200, rep.text
    rep = rep.json()
    assert "python-calamine" in rep["script"]
    (tmp_path / f"House comparison.{ext}").write_bytes(raw)
    (tmp_path / "reproduce.py").write_text(rep["script"])
    done = subprocess.run([sys.executable, "-I", "reproduce.py"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["main_p"] == pytest.approx(rep["result"]["main_p"], rel=1e-12)


def test_science_explains_an_excel_name_on_a_text_file():
    out = client.post("/api/science/upload", files={"file": ("export.xls", b"id\tvalue\n1\t2\n", "text/plain")})
    assert out.status_code == 400 and "isn't really an Excel workbook" in out.json()["detail"]
