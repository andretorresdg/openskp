"""GLB exporters write linear baseColorFactor values while keeping scene gltf_materials sRGB (#650)."""

from __future__ import annotations

import json
import struct

import pytest

from openskp import create
from openskp.export import glb, instanced_glb


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _glb_materials_by_alpha_or_factor(path):
    data = path.read_bytes()
    (length,) = struct.unpack_from("<I", data, 12)
    return json.loads(data[20 : 20 + length])["materials"]


@pytest.mark.parametrize("exporter_mod", [glb, instanced_glb])
def test_glb_writes_linear_base_color_factor_and_keeps_scene_srgb(tmp_path, exporter_mod):
    doc = create()
    mats = [
        ("LayerRed", (255, 84, 84, 255)),
        ("White", (255, 255, 255, 255)),
        ("Black", (0, 0, 0, 255)),
        ("MidGrey", (188, 188, 188, 255)),
        ("DarkToe", (10, 10, 10, 128)),
    ]
    handles = [doc.add_material(name, rgba) for name, rgba in mats]
    for i, m in enumerate(handles):
        x = float(i * 10)
        doc.add_face([(x, 0.0, 0.0), (x + 5.0, 0.0, 0.0), (x + 5.0, 5.0, 0.0), (x, 5.0, 0.0)], material=m)

    skp_path = tmp_path / "colors.skp"
    doc.save(str(skp_path))

    from openskp import SkpFile

    skp = SkpFile.open(str(skp_path))
    skp.parse()

    # Scene gltf_materials remain sRGB before and after GLB export.
    baked_scene = skp.build_scene()
    inst_scene = skp.build_instanced_scene()
    for built in (baked_scene, inst_scene):
        by_name = {m.get("name"): m["pbrMetallicRoughness"]["baseColorFactor"] for m in built.gltf_materials}
        assert by_name["LayerRed"] == pytest.approx([1.0, 84 / 255, 84 / 255, 1.0])
        assert by_name["MidGrey"] == pytest.approx([188 / 255, 188 / 255, 188 / 255, 1.0])

    out_glb = tmp_path / "out.glb"
    exporter_mod.export(skp, str(out_glb))
    exported = _glb_materials_by_alpha_or_factor(out_glb)

    factors = [m["pbrMetallicRoughness"]["baseColorFactor"] for m in exported]

    def find_close(target_rgba):
        for f in factors:
            if all(abs(a - b) < 1e-4 for a, b in zip(f, target_rgba)):
                return f
        return None

    red = find_close([1.0, _srgb_to_linear(84 / 255), _srgb_to_linear(84 / 255), 1.0])
    assert red is not None
    assert red[0] == 1.0
    assert red[1] == pytest.approx(0.0887, abs=1e-4)
    assert red[2] == pytest.approx(0.0887, abs=1e-4)
    assert red[3] == 1.0

    white = find_close([1.0, 1.0, 1.0, 1.0])
    assert white is not None
    assert white == [1.0, 1.0, 1.0, 1.0]

    black = find_close([0.0, 0.0, 0.0, 1.0])
    assert black is not None
    assert black == [0.0, 0.0, 0.0, 1.0]

    mid = find_close([_srgb_to_linear(188 / 255)] * 3 + [1.0])
    assert mid is not None
    assert mid[0] == pytest.approx(0.503, abs=1e-3)
    assert mid[0] == pytest.approx(_srgb_to_linear(188 / 255), abs=1e-9)

    # Below 0.04045 uses c / 12.92 (~0.003035), not c ** 2.2 (~0.000804), and alpha stays unchanged.
    toe = find_close([(10 / 255) / 12.92] * 3 + [128 / 255])
    assert toe is not None
    assert toe[0] == pytest.approx((10 / 255) / 12.92, abs=1e-9)
    assert toe[3] == pytest.approx(128 / 255, abs=1e-6)


@pytest.mark.parametrize("exporter_mod", [glb, instanced_glb])
def test_embedded_plain_textures_use_white_factor_and_colorized_stay_tinted(tmp_path, exporter_mod):
    import pathlib
    from openskp import SkpFile

    fixture = pathlib.Path(__file__).parent / "fixtures" / "capilla_quiroz_v17.skp"
    skp = SkpFile.open(str(fixture))
    skp.parse()
    scene = skp.build_scene()
    scene_textured_factors = sorted(
        tuple(m["pbrMetallicRoughness"]["baseColorFactor"])
        for m in scene.gltf_materials
        if "baseColorTexture" in m["pbrMetallicRoughness"]
    )
    # Scene gltf_materials still carries each image's average colour (#657).
    assert any(f[0] < 0.6 and f[2] < 0.2 for f in scene_textured_factors)

    out_glb = tmp_path / "textured.glb"
    exporter_mod.export(skp, str(out_glb), textures=True)
    exported = _glb_materials_by_alpha_or_factor(out_glb)
    exported_textured_factors = sorted(
        tuple(m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]))
        for m in exported
        if "baseColorTexture" in m.get("pbrMetallicRoughness", {})
    )
    expected_white_with_alpha = sorted((1.0, 1.0, 1.0, f[3]) for f in scene_textured_factors)
    assert len(exported_textured_factors) == len(expected_white_with_alpha)
    for actual, expected in zip(exported_textured_factors, expected_white_with_alpha):
        assert actual == pytest.approx(expected)

    # Colorized materials (extras.sketchup.colorized=True) keep their tint factor (#657).
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc8\x91b\x04"
        b"\x00\x03V\x01_\xe8\x17\x84R\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    tex_file = tmp_path / "tile.png"
    tex_file.write_bytes(png_1x1)
    doc = create()
    m_plain = doc.add_texture_material("Plain", str(tex_file))
    m_col = doc.add_texture_material("Tint", str(tex_file))
    doc.add_face([(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 5.0, 0.0), (0.0, 5.0, 0.0)], material=m_plain)
    doc.add_face([(10.0, 0.0, 0.0), (15.0, 0.0, 0.0), (15.0, 5.0, 0.0), (10.0, 5.0, 0.0)], material=m_col)
    synth_path = tmp_path / "synth.skp"
    doc.save(str(synth_path))
    synth_skp = SkpFile.open(str(synth_path))
    synth_skp.parse()
    synth_skp._parsed["materials"]["Plain"]["color"] = {"r": 120, "g": 40, "b": 120, "a": 255}
    synth_skp._parsed["materials"]["Tint"]["color"] = {"r": 30, "g": 160, "b": 60, "a": 128}
    synth_skp._parsed["materials"]["Tint"]["colorized"] = True
    synth_skp._parsed["materials"]["Tint"]["colorize_type"] = 1
    synth_glb = tmp_path / "synth_col.glb"
    exporter_mod.export(synth_skp, str(synth_glb), textures=True)
    col_exported = _glb_materials_by_alpha_or_factor(synth_glb)
    col_factors = [
        m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        for m in col_exported
        if "baseColorTexture" in m.get("pbrMetallicRoughness", {})
    ]
    assert any(all(abs(a - b) < 1e-4 for a, b in zip(f, [1.0, 1.0, 1.0, 1.0])) for f in col_factors)
    assert any(all(abs(a - b) < 1e-2 for a, b in zip(f, [30 / 255, 160 / 255, 60 / 255, 128 / 255])) for f in col_factors)
