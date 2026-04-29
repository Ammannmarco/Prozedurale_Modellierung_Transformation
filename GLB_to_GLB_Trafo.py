"""
glb_transform.py
================
Wendet eine 4x4-Transformationsmatrix auf GLB-Dateien an.
Die Matrix stammt aus Metashape und transformiert LV95-Koordinaten
in ein anderes Koordinatensystem (z.B. ECEF oder lokales System).

Verwendung:
    python glb_transform.py                          # alle GLB im gleichen Ordner
    python glb_transform.py gebaeude_georef.glb      # einzelne Datei
    python glb_transform.py *.glb -o output/         # mit Ausgabeordner

Hinweis zum Achsensystem:
    Skript.py schreibt Vertices als (E, H, -N) in LV95:
        GLB-X = E (Ost)
        GLB-Y = H (Hoehe)
        GLB-Z = -N (Sued = negatives Nord)
    Die Matrix transformiert diese Punkte direkt.
"""

import sys
import struct
import argparse
import json
import base64
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# VERSIONSCHECK
# ---------------------------------------------------------------------------
def _check_versions():
    import numpy
    major, minor = map(int, numpy.__version__.split('.')[:2])
    if major < 1 or (major == 1 and minor < 21):
        raise RuntimeError(f"numpy >= 1.21 erforderlich, gefunden: {numpy.__version__}")

_check_versions()

# ---------------------------------------------------------------------------
# TRANSFORMATIONSMATRIX LADEN
# Liest die Matrix direkt aus Transformationmatrix.txt (neben dem Skript).
# Format: Python-Liste [[r0c0, r0c1, ...], [r1c0, ...], ...]
# ---------------------------------------------------------------------------
def load_matrix(script_dir: Path) -> np.ndarray:
    matrix_path = script_dir / "Transformationmatrix.txt"
    if not matrix_path.exists():
        raise FileNotFoundError(
            f"Transformationsmatrix nicht gefunden: {matrix_path}\n"
            f"Bitte 'Transformationmatrix.txt' neben das Skript legen."
        )
    T = np.array(json.loads(matrix_path.read_text()), dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Matrix muss 4x4 sein, gefunden: {T.shape}")
    return T


# ---------------------------------------------------------------------------
# GLB LESEN / SCHREIBEN
# ---------------------------------------------------------------------------

def read_glb(path: Path):
    """
    Liest eine GLB-Datei und gibt (gltf_dict, bin_chunk) zurück.
    GLB-Format: 12 Byte Header | JSON-Chunk | BIN-Chunk
    """
    data = path.read_bytes()

    # GLB-Header prüfen
    magic   = data[:4]
    version = struct.unpack_from('<I', data, 4)[0]
    if magic != b'glTF' or version != 2:
        raise ValueError(f"{path.name}: Kein gültiges GLB 2.0")

    offset = 12  # Nach dem 12-Byte-Header

    # JSON-Chunk lesen
    json_len  = struct.unpack_from('<I', data, offset)[0]
    json_type = struct.unpack_from('<I', data, offset + 4)[0]
    if json_type != 0x4E4F534A:
        raise ValueError(f"{path.name}: Erster GLB-Chunk muss JSON sein (erhalten: {hex(json_type)})")
    json_bytes = data[offset + 8 : offset + 8 + json_len]
    gltf = json.loads(json_bytes.decode('utf-8'))
    offset += 8 + json_len

    # BIN-Chunk lesen (optional, aber bei unseren GLBs immer vorhanden)
    bin_data = bytearray()
    if offset < len(data):
        bin_len  = struct.unpack_from('<I', data, offset)[0]
        bin_type = struct.unpack_from('<I', data, offset + 4)[0]
        if bin_type != 0x004E4942:
            raise ValueError(f"{path.name}: Zweiter GLB-Chunk muss BIN sein (erhalten: {hex(bin_type)})")
        bin_data = bytearray(data[offset + 8 : offset + 8 + bin_len])

    return gltf, bin_data


def write_glb(path: Path, gltf: dict, bin_data: bytearray):
    """Schreibt gltf-Dict + Binärdaten als GLB-Datei."""
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    # JSON-Chunk muss auf 4 Byte aligned sein (mit Leerzeichen auffüllen)
    pad_json = (4 - len(json_bytes) % 4) % 4
    json_bytes += b' ' * pad_json

    # BIN-Chunk auf 4 Byte auffüllen
    pad_bin = (4 - len(bin_data) % 4) % 4
    bin_padded = bytes(bin_data) + b'\x00' * pad_bin

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)

    with open(path, 'wb') as f:
        # Haupt-Header
        f.write(b'glTF')
        f.write(struct.pack('<II', 2, total_len))
        # JSON-Chunk
        f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        # BIN-Chunk
        f.write(struct.pack('<II', len(bin_padded), 0x004E4942))
        f.write(bin_padded)


# ---------------------------------------------------------------------------
# VERTEX-TRANSFORMATION
# ---------------------------------------------------------------------------

def get_accessor_info(gltf, acc_idx):
    """Gibt (byteOffset_total, count, componentType, type_str) zurück."""
    acc = gltf['accessors'][acc_idx]
    bv  = gltf['bufferViews'][acc['bufferView']]

    byte_offset = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    count       = acc['count']
    return byte_offset, count


def transform_positions(bin_data: bytearray, gltf: dict, T: np.ndarray) -> dict:
    """
    Transformiert alle POSITION-Accessoren in der GLB-Binärdatei.
    Gibt ein aktualisiertes gltf-Dict (neue min/max) zurück.
    """
    updated_gltf = gltf  # wir mutieren gltf direkt (Kopie falls nötig)

    for mesh in gltf.get('meshes', []):
        for prim in mesh.get('primitives', []):
            if 'POSITION' not in prim.get('attributes', {}):
                continue

            acc_idx    = prim['attributes']['POSITION']
            byte_off, count = get_accessor_info(gltf, acc_idx)

            # Float32-Array der Vertices lesen (count * 3 Floats)
            n_floats = count * 3
            floats   = np.frombuffer(bin_data, dtype='<f4',
                                     count=n_floats, offset=byte_off).copy()
            xyz = floats.reshape(-1, 3).astype(np.float64)

            # Homogene Koordinaten: (N, 4)
            ones     = np.ones((count, 1), dtype=np.float64)
            xyz_hom  = np.hstack([xyz, ones])          # (N, 4)

            # Transformation: p_out = T @ p_in^T  ->  (4, N)  -> transponieren -> (N, 4)
            xyz_trans = (T @ xyz_hom.T).T[:, :3]       # (N, 3)

            # Zurück als Float32 in den Puffer schreiben
            transformed_f32 = xyz_trans.astype('<f4').flatten()
            struct.pack_into(f'<{n_floats}f', bin_data, byte_off, *transformed_f32)

            # min/max im Accessor aktualisieren (wichtig für Viewer/Engines)
            gltf['accessors'][acc_idx]['min'] = xyz_trans.min(axis=0).tolist()
            gltf['accessors'][acc_idx]['max'] = xyz_trans.max(axis=0).tolist()

            print(f"    Mesh '{mesh.get('name','?')}': {count} Vertices transformiert")

    return gltf


# ---------------------------------------------------------------------------
# EINZELNE GLB-DATEI VERARBEITEN
# ---------------------------------------------------------------------------

def process_glb(input_path: Path, output_path: Path, T: np.ndarray):
    print(f"  Lese:    {input_path.name}")
    gltf, bin_data = read_glb(input_path)

    gltf = transform_positions(bin_data, gltf, T)

    # Buffer-Länge im JSON aktualisieren (falls durch Padding geändert)
    if gltf.get('buffers'):
        gltf['buffers'][0]['byteLength'] = len(bin_data)

    write_glb(output_path, gltf, bin_data)
    kb = output_path.stat().st_size // 1024
    print(f"  Gespeichert: {output_path.name}  ({kb} KB)")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Transformiert GLB-Vertices mit einer 4x4-Matrix"
    )
    parser.add_argument(
        'files', nargs='*',
        help="GLB-Dateien (Standard: alle *.glb im Skript-Verzeichnis)"
    )
    parser.add_argument(
        '-o', '--output-dir', default=None,
        help="Ausgabeordner (Standard: gleicher Ordner wie Input, Suffix _transformed)"
    )
    parser.add_argument(
        '-m', '--matrix', default=None,
        help="Pfad zu einer Transformationsmatrix-Textdatei (optional)"
    )
    args = parser.parse_args()

    # Pfade relativ zum Skript
    SCRIPT_DIR = Path(__file__).resolve().parent

    # Matrix laden: bevorzugt -m Argument, sonst Transformationmatrix.txt neben Skript
    if args.matrix:
        matrix_path = Path(args.matrix)
        T = np.array(json.loads(matrix_path.read_text()), dtype=np.float64)
        print(f"Matrix geladen aus: {matrix_path}")
    else:
        T = load_matrix(SCRIPT_DIR)
        print(f"Matrix geladen aus: {SCRIPT_DIR / 'Transformationmatrix.txt'}")

    if T.shape != (4, 4):
        print(f"FEHLER: Matrix muss 4x4 sein, gefunden: {T.shape}")
        sys.exit(1)

    print("Transformationsmatrix:")
    for row in T:
        print("  ", row)
    print()
    GLB_DIR    = SCRIPT_DIR / "output_glb"

    # Eingabedateien bestimmen
    if args.files:
        glb_files = [Path(f) for f in args.files]
    else:
        if not GLB_DIR.exists():
            print(f"FEHLER: Ordner nicht gefunden: {GLB_DIR}")
            sys.exit(1)
        all_glb = sorted(GLB_DIR.glob('*.glb'))
        # Bereits transformierte Dateien ausschliessen (enden auf _transformed.glb)
        glb_files = [f for f in all_glb if not f.stem.endswith('_transformed')]
        if not glb_files:
            print(f"FEHLER: Keine (Original-)GLB-Dateien in {GLB_DIR}")
            sys.exit(1)

    # Ausgabeordner: output_glb/ (gleicher Ordner wie Input), -o überschreibt
    out_dir = Path(args.output_dir) if args.output_dir else GLB_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input-Ordner:  {GLB_DIR}")
    print(f"Output-Ordner: {out_dir}\n")

    print(f"Verarbeite {len(glb_files)} GLB-Datei(en)...\n")
    print("=" * 60)

    for glb_path in glb_files:
        if not glb_path.exists():
            print(f"  WARNUNG: {glb_path} nicht gefunden, übersprungen.")
            continue

        out_path = out_dir / (glb_path.stem + '_transformed' + glb_path.suffix)

        try:
            process_glb(glb_path, out_path, T)
        except Exception as e:
            print(f"  FEHLER bei {glb_path.name}: {e}")
            import traceback; traceback.print_exc()
        print()

    print("=" * 60)
    print("Fertig!")


if __name__ == "__main__":
    main()