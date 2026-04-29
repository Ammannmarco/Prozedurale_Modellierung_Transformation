# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import sys, os, glob, struct, re, subprocess
from pathlib import Path
from collections import defaultdict

# Automatische Installation fehlender Pakete beim ersten Start
for _pkg in ["ezdxf", "rasterio", "numpy", "scipy", "pygltflib", "shapely", "mapbox_earcut"]:
    try:
        __import__(_pkg.replace("-","_"))
    except ImportError:
        # Paket fehlt -> automatisch installieren
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import numpy as np
import ezdxf                                        # DXF lesen/schreiben
import rasterio                                     # GeoTIFF lesen
from rasterio.merge import merge as rio_merge       # Mehrere TIF-Kacheln zusammenführen
from scipy.interpolate import RegularGridInterpolator  # Interpolation auf dem Höhenraster
from shapely.geometry import Polygon, MultiPolygon  # 2D-Geometrie-Objekte
from shapely.ops import unary_union                 # Polygone vereinigen
from shapely.validation import make_valid           # Ungültige Polygone reparieren
import mapbox_earcut as earcut                      # Ear-Clipping-Triangulierung

# GLB/glTF Datenstrukturen
from pygltflib import (
    GLTF2, Scene, Node, Mesh, Primitive, Accessor, BufferView, Buffer,
    Asset, Material, PbrMetallicRoughness,
    FLOAT, UNSIGNED_INT, ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, TRIANGLES,
)

# ---------------------------------------------------------------------------
# KONFIGURATION
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent        # Verzeichnis, in dem das Skript liegt

DXF_PATH_OVERRIDE = None                            # Optional: Expliziten DXF-Pfad setzen
                                                    #   None = automatisch suchen

TIF_PATTERN = str(SCRIPT_DIR / "swissalti3d_*.tif") # Suchmuster für DEM-Kacheln
OUTPUT_DIR  = SCRIPT_DIR / "output_glb"            # Ausgabeordner für GLB-Dateien
OUTPUT_DIR.mkdir(exist_ok=True)                     # Ordner erstellen falls nicht vorhanden

# Farben der Objekte als RGB-Tupel (Werte 0.0–1.0)
COLORS = {
    "gebaeude": (0.75, 0.75, 0.80),   # Hellgrau-Blau für Gebäude
    "strassen": (0.25, 0.25, 0.25),   # Dunkelgrau für Strassen
    "plaetze":  (0.60, 0.55, 0.45),   # Beige für Plätze
}

# Priorität für die Boolean-Differenz: höhere Zahl = wird aus anderen ausgestanzt
# Gebäude (3) stanzen Plätze (2) und Strassen (1) aus
PRIORITY = {"gebaeude": 3, "plaetze": 2, "strassen": 1}


# ---------------------------------------------------------------------------
# 1. DXF SUCHEN
#    Findet die DXF-Datei im Skriptverzeichnis
# ---------------------------------------------------------------------------
def find_dxf(script_dir, override=None):
    if override is not None:
        p = Path(override)
        if not p.exists():
            raise FileNotFoundError(f"DXF-Override nicht gefunden: {p}")
        return p
    files = sorted(script_dir.glob("*.dxf")) + sorted(script_dir.glob("*.DXF"))
    if not files:
        raise FileNotFoundError(f"Keine DXF in {script_dir}")
    return files[0]


# ---------------------------------------------------------------------------
# 2. HOEHENMODELL LADEN
#    Liest das digitale Höhenmodell (DEM) aus GeoTIFF-Kacheln
#    und baut einen interpolierbaren 2D-Interpolator daraus.
# ---------------------------------------------------------------------------
def load_dem(pattern):
    """
    Lädt alle GeoTIFF-Kacheln, die dem Muster entsprechen, zusammen.
    Gibt einen RegularGridInterpolator zurück, mit dem man für beliebige
    LV95-Koordinaten (E, N) die Höhe H abfragen kann.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Keine TIF: {pattern}")
    print(f"Lade {len(files)} DEM-Kachel(n)...")

    datasets = [rasterio.open(f) for f in files]

    if len(datasets) == 1:
        # Einzelkachel: direkt lesen
        data = datasets[0].read(1).astype(np.float64)  # Band 1 = Höhenwerte
        tf   = datasets[0].transform                    # Affine Transformation (Pixel -> Koordinaten)
        nd   = datasets[0].nodata                       # NoData-Wert (z.B. -9999)
    else:
        # Mehrere Kacheln: zusammenführen (Mosaik)
        data, tf = rio_merge(datasets)
        data = data[0].astype(np.float64)
        nd   = datasets[0].nodata

    for ds in datasets: ds.close()  # Dateien schliessen

    # NoData-Werte durch NaN ersetzen (damit Interpolation korrekt arbeitet)
    if nd is not None: data[data == nd] = np.nan

    rows, cols = data.shape

    # Pixelmittelpunkte in Weltkoordinaten berechnen
    # tf.c = X-Koordinate des linken Randes, tf.a = Pixelbreite
    # tf.f = Y-Koordinate des oberen Randes, tf.e = Pixelhöhe (negativ!)
    xs = np.array([tf.c + (j+0.5)*tf.a for j in range(cols)])  # E-Koordinaten
    ys = np.array([tf.f + (i+0.5)*tf.e for i in range(rows)])  # N-Koordinaten

    # RegularGridInterpolator braucht aufsteigende Y-Werte
    # GeoTIFFs sind oft von oben nach unten (absteigend) -> umkehren
    if ys[0] > ys[-1]:
        ys = ys[::-1]; data = data[::-1,:]

    # Bilinearer Interpolator: gibt für (N, E) die interpolierte Höhe zurück
    interp = RegularGridInterpolator((ys, xs), data,
        method="linear", bounds_error=False, fill_value=np.nan)
        # bounds_error=False: ausserhalb des Rasters NaN statt Fehler
        # fill_value=np.nan: NaN für Punkte ausserhalb des Rasters

    print(f"  DEM: {cols}x{rows}px  X[{xs[0]:.0f}..{xs[-1]:.0f}]  Y[{ys[0]:.0f}..{ys[-1]:.0f}]")
    return interp


def get_z(interp, x, y):
    """
    Fragt die Höhe an einem Punkt (E=x, N=y) aus dem DEM-Interpolator ab.
    Gibt 0.0 zurück wenn der Punkt ausserhalb des DEM liegt (NaN).
    """
    v = float(interp([[y, x]])[0])  # Achtung: RegularGridInterpolator erwartet (N, E)!
    return v if not np.isnan(v) else 0.0


# ---------------------------------------------------------------------------
# 3. DXF LESEN
#    Liest Polygone aus den DXF-Layern und ordnet sie Kategorien zu.
# ---------------------------------------------------------------------------

def normalize(name):
    """
    Normalisiert Layer-Namen für den Vergleich:
    - Alles kleinschreiben
    - Umlaute ersetzen (ä->ae, ö->oe, ü->ue)
    Damit funktionieren Vergleiche unabhängig von Gross/Kleinschreibung und Umlauten.
    """
    s = name.lower()
    for a, b in [("\xe4","ae"), ("\xf6","oe"), ("\xfc","ue"),
                 ("\xc4","ae"), ("\xd6","oe"), ("\xdc","ue")]:
        s = s.replace(a, b)
    return s


def parse_layer(name):
    """
    Analysiert einen DXF-Layer-Namen und erkennt die Kategorie + Höhe.

    Erkannte Muster (Beispiele):
      "Gebaeude_4m"  -> ("gebaeude", 4.0)
      "Strassen_15cm"-> ("strassen", 0.15)
      "Plaetze_20cm" -> ("plaetze",  0.20)

    Rückgabe: (kategorie, höhe_in_meter) oder None (ignorierter Layer)
    """
    ln   = normalize(name)
    num  = r'(\d+(?:[.,]\d+)?)'        # Zahl (auch mit Komma: "4,5")
    unit = r'\s*(cm|m)\b'              # Einheit: cm oder m

    # Gebäude erkennen: Layer-Name enthält "geb"
    if re.search(r'geb', ln):
        m = re.search(num + r'\s*m\b', ln)          # Höhe in Metern suchen
        if m: return ("gebaeude", float(m.group(1).replace(",",".")))

    # Strassen erkennen: Layer-Name enthält "strass"
    if re.search(r'strass', ln):
        m = re.search(num + unit, ln)
        if m:
            h = float(m.group(1).replace(",","."))
            # Umrechnung cm -> m falls nötig
            return ("strassen", h/100 if m.group(2)=="cm" else h)

    # Plätze erkennen: Layer-Name enthält "platz" (mit bis zu 3 Zeichen Abweichung)
    if re.search(r'pl.{0,3}tz', ln):
        m = re.search(num + unit, ln)
        if m:
            h = float(m.group(1).replace(",","."))
            return ("plaetze", h/100 if m.group(2)=="cm" else h)

    return None  # Layer wird ignoriert


def pts_from_entity(entity):
    """
    Extrahiert die 2D-Punkte (x, y) aus einem DXF-Entity.
    Unterstützte Typen:
      - LWPOLYLINE: Leichtgewichtige Polylinie (am häufigsten)
      - POLYLINE:   Klassische 3D-Polylinie
      - SPLINE:     Kontrollpunkte der Spline-Kurve
    Gibt eine Liste von (x, y)-Tupeln zurück, oder [] bei nicht unterstütztem Typ.
    """
    t = entity.dxftype()
    if t == "LWPOLYLINE":
        return [(p[0], p[1]) for p in entity.get_points()]
    if t == "POLYLINE":
        try: return [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
        except: return []
    if t == "SPLINE":
        try: return [(p[0], p[1]) for p in entity.control_points]
        except: return []
    return []


def read_dxf(path):
    """
    Liest die DXF-Datei und gibt alle erkannten Polygone geordnet nach
    Kategorie zurück.

    Rückgabe: dict  { "gebaeude": [(pts, höhe, layername), ...],
                      "strassen": [...],
                      "plaetze":  [...] }
    """
    print(f"Lese DXF: {path.name}")
    try:
        doc = ezdxf.readfile(str(path))
    except Exception as e:
        print(f"FEHLER: {e}")
        sys.exit(1)

    # Schritt 1: Alle Layer analysieren und Kategorie+Höhe bestimmen
    layer_map = {}
    for ent in doc.modelspace():
        ln = ent.dxf.layer
        if ln not in layer_map:
            layer_map[ln] = parse_layer(ln)

    # Ergebnis der Layer-Analyse ausgeben
    print(f"  Layer ({len(layer_map)}):")
    for ln, p in sorted(layer_map.items()):
        status = f"-> {p[0]} {p[1]}m" if p else "(ignoriert)"
        print(f"    {ln!r:45s} {status}")

    # Schritt 2: Entities einlesen, Punkte extrahieren
    objects = defaultdict(list)  # { kategorie: [(pts, höhe, layername), ...] }
    for ent in doc.modelspace():
        ln  = ent.dxf.layer
        p   = layer_map.get(ln)
        if not p: continue             # Ignorierter Layer -> überspringen

        kat, hoehe = p
        pts = pts_from_entity(ent)

        if len(pts) >= 3:              # Mindestens 3 Punkte = gültiges Polygon
            objects[kat].append((pts, hoehe, ln))

    for k, v in objects.items():
        print(f"  {k}: {len(v)} Polylinien")

    return objects


# ---------------------------------------------------------------------------
# 4. SHAPELY HELFER
#    Hilfsfunktion: Punktliste -> Shapely-Polygon (mit Validierung)
# ---------------------------------------------------------------------------

def to_polygon(pts):
    """
    Erstellt aus einer Liste von (x,y)-Punkten ein gültiges Shapely-Polygon.
    - Schliesst den Ring automatisch (letzter Punkt = erster Punkt)
    - Repariert ungültige Geometrien (self-intersections etc.)
    - Gibt None zurück bei leeren oder zu kleinen Polygonen (< 0.01 m²)
    """
    ring = list(pts)
    if ring[0] != ring[-1]: ring.append(ring[0])  # Ring schliessen
    try:
        p = make_valid(Polygon(ring))
        return p if (not p.is_empty and p.area > 1e-4) else None
    except:
        return None


# ---------------------------------------------------------------------------
# 5. EARCUT TRIANGULIERUNG
#    Zerlegt ein 2D-Polygon in Dreiecke (auch konkav, mit Löchern)
# ---------------------------------------------------------------------------

def triangulate_polygon(shapely_poly):
    """
    Trianguliert ein Shapely-Polygon (auch konkav, mit Löchern) per earcut.

    Earcut ist ein effizienter Algorithmus für Polygon-Triangulierung,
    der auch konkave Polygone und Polygone mit Löchern unterstützt.

    Rückgabe:
      vertices_2d: Liste von (x, y)-Punkten
      triangles:   Liste von (i, j, k)-Index-Tripeln (Indizes in vertices_2d)
    """
    if shapely_poly is None or shapely_poly.is_empty:
        return [], []

    # Aussenkante des Polygons (ohne doppelten Schlusspunkt)
    ext_coords  = list(shapely_poly.exterior.coords)[:-1]
    # Innere Löcher (falls vorhanden)
    hole_coords = [list(h.coords)[:-1] for h in shapely_poly.interiors]

    # Alle Punkte zusammenführen: erst Aussenkante, dann alle Löcher
    all_pts = ext_coords[:]
    for hole in hole_coords:
        all_pts.extend(hole)

    if len(all_pts) < 3:
        return [], []

    # In NumPy-Array umwandeln für earcut
    pts_arr = np.array(all_pts, dtype=np.float64).reshape(-1, 2)

    # ring_ends: Indices der letzten Punkte jedes Rings (earcut-Format)
    # Der erste Ring ist die Aussenkante, alle weiteren sind Löcher
    ring_ends = [len(ext_coords)]
    for hole in hole_coords:
        ring_ends.append(ring_ends[-1] + len(hole))

    # Earcut-Triangulierung: gibt flaches Array mit Vertex-Indizes zurück [i,j,k, i,j,k, ...]
    indices = earcut.triangulate_float64(pts_arr, np.array(ring_ends, dtype=np.uint32))

    if len(indices) == 0:
        return [], []

    # Flaches Index-Array -> Liste von Dreieck-Tupeln
    tris = [(int(indices[i]), int(indices[i+1]), int(indices[i+2]))
            for i in range(0, len(indices), 3)]

    return all_pts, tris


# ---------------------------------------------------------------------------
# 6. BOOLEAN DIFFERENZ
#    Höher-priorisierte Kategorien aus niedriger-priorisierten ausstanzen.
#    Beispiel: Gebäude-Umrisse werden aus Strassen-Flächen "gestanzt",
#    damit keine Überlappungen entstehen.
# ---------------------------------------------------------------------------

def subtract_higher_priority(objects):
    """
    Entfernt Überlappungen zwischen Kategorien nach Prioritätsregeln:
      gebaeude (3) > plaetze (2) > strassen (1)

    D.h.: Strassenfläche wird an allen Stellen ausgestanzt, wo ein Gebäude
    oder ein Platz liegt. Platzkonturen werden an Gebäudestellen ausgestanzt.

    Rückgabe: dict { kategorie: [(shapely_polygon, höhe, layername), ...] }
    """
    # Schritt 1: Pro Kategorie alle Polygone zu einer Einheit vereinigen
    all_unions = {}
    for kat, items in objects.items():
        polys = [p for pts,_,_ in items for p in [to_polygon(pts)] if p]
        all_unions[kat] = unary_union(polys) if polys else None

    result = defaultdict(list)

    for kat, items in objects.items():
        prio = PRIORITY.get(kat, 0)

        # Alle Kategorien mit höherer Priorität als Stanzwerkzeug verwenden
        cutters = [u for ok, u in all_unions.items()
                   if PRIORITY.get(ok, 0) > prio and u is not None]
        cutter = unary_union(cutters) if cutters else None

        for pts, hoehe, ln in items:
            poly = to_polygon(pts)
            if poly is None: continue

            if cutter is not None:
                try:
                    # Boolean-Differenz: Bereich des "cutters" aus dem Polygon entfernen
                    poly = make_valid(poly.difference(cutter))
                except:
                    pass

            if poly is None or poly.is_empty: continue

            # Ergebnis kann ein MultiPolygon sein (wenn das Polygon in Teile zerschnitten wurde)
            geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
            for g in geoms:
                if isinstance(g, Polygon) and not g.is_empty and g.area > 1e-4:
                    result[kat].append((g, hoehe, ln))

    return result


# ---------------------------------------------------------------------------
# 7a. GESCHOSS-HÖHEN BERECHNEN
#    Berechnet aus der Gesamthöhe eines Gebäudes die Einzelhöhen pro Geschoss.
# ---------------------------------------------------------------------------

def geschoss_hoehen(total_h):
    """
    Berechnet die Höhe jedes einzelnen Geschosses anhand der Gesamthöhe.

    Regelwerk (Schweizer Standard):
        1G  (4 m)    -> [4.0]                             # EG allein
        2G  (7 m)    -> [4.0, 3.0]                        # EG + 1 OG
        3G  (9 m)    -> [4.0, 2.5, 2.5]                  # EG + 2 OG
        4G  (13 m)   -> [4.0, 3.0, 3.0, 3.0]             # EG + 3 OG
        5G  (16 m)   -> [4.0, 3.0, 3.0, 3.0, 3.0]        # EG + 4 OG
        6G  (19 m)   -> [4.0, 3.0, 3.0, 3.0, 3.0, 3.0]   # EG + 5 OG

    Wenn die Gesamthöhe nicht exakt in der Tabelle steht:
      - Nächsten Tabellenwert nehmen wenn Abweichung ≤ 1m
      - Sonst: EG = 4m, Rest gleichmässig in 3m-Scheiben aufteilen

    Rückgabe: Liste von Geschosshöhen in Metern (erstes Element = EG)
    """
    h = round(total_h, 2)

    # Exakte Zuordnungstabelle
    TABELLE = {
        4.0:  [4.0],
        7.0:  [4.0, 3.0],
        9.0:  [4.0, 2.5, 2.5],
        13.0: [4.0, 3.0, 3.0, 3.0],
        16.0: [4.0, 3.0, 3.0, 3.0, 3.0],
        19.0: [4.0, 3.0, 3.0, 3.0, 3.0, 3.0],
    }

    # Exakte Übereinstimmung
    if h in TABELLE:
        return TABELLE[h]

    # Nächsten Tabellenwert suchen (Interpolation)
    best_key = min(TABELLE.keys(), key=lambda k: abs(k - h))
    if abs(best_key - h) <= 1.0:
        # Nahe genug: Tabellenwert verwenden
        return TABELLE[best_key]

    # Fallback: EG = 4m, OGs gleichmässig aufteilen
    if h <= 4.0:
        return [h]   # Nur EG, kürzer als 4m (z.B. Carport)

    rest      = h - 4.0           # Verbleibende Höhe nach EG
    og_h      = 3.0               # Ziel-OG-Höhe
    n_og      = max(1, round(rest / og_h))   # Anzahl OGs (mindestens 1)
    og_einzeln = rest / n_og      # Tatsächliche OG-Höhe (gleichmässig verteilt)

    return [4.0] + [round(og_einzeln, 3)] * n_og


# ---------------------------------------------------------------------------
# 7b. MESH BAUEN (ein einzelnes Geschoss)
#    Erzeugt ein extrudiertes 3D-Mesh für ein Geschoss mit absoluten LV95-Koordinaten.
# ---------------------------------------------------------------------------

def build_flat_mesh(shapely_poly, extrusion_h, interp, base_offset=0.0):
    """
    Baut ein extrudiertes 3D-Mesh für EIN Geschoss mit ABSOLUTEN LV95-Koordinaten.

    Koordinatentransformation LV95 -> GLB (Y-up):
        GLB X =  LV95 E  (Ostwert, unverändern)
        GLB Y =  LV95 H  (Höhe aus DEM + base_offset + extrusion_h)
        GLB Z = -LV95 N  (Nordwert negiert, da GLB rechtsHändig Y-up)
        Hinweis: In GLB/OpenGL ist Y die "Hoch"-Achse. Das DXF-Koordinatensystem
                 hat N als "Hoch" in der Draufsicht, nicht als Höhe.

    Parameter:
        shapely_poly:  2D-Polygon (Grundriss des Geschosses)
        extrusion_h:   Höhe des Geschosses in Metern
        interp:        DEM-Interpolator (für Bodenabfrage)
        base_offset:   Summe der Höhen aller darunter liegenden Geschosse (0 für EG)

    Rückgabe: (verts, triangles, None)
        verts:     Liste von (GLB-X, GLB-Y, GLB-Z)-Tupeln
        triangles: Liste von (i, j, k)-Index-Tripeln
    """
    # Schritt 1: Polygon triangulieren (2D)
    pts_2d, tris_2d = triangulate_polygon(shapely_poly)
    if not pts_2d or not tris_2d:
        return None, None, None

    n = len(pts_2d)   # Anzahl Vertices pro Ebene (Boden und Decke haben je n Vertices)

    # Schritt 2: Bodenhhöhe einmalig am Centroid des Polygons aus dem DEM abfragen
    # -> Alle Vertices des Geschosses haben exakt dieselbe Bodenhöhe
    # -> kein Schräglaufen auf dem Gelände
    cx = shapely_poly.centroid.x
    cy = shapely_poly.centroid.y
    base_z = get_z(interp, cx, cy) + base_offset   # DEM-Höhe + bereits aufgestapelte Geschosse

    # Schritt 3: 3D-Vertices erzeugen
    # Boden: Y = base_z (Fussbodenoberkante dieses Geschosses)
    bottom_3d = [(x, base_z,               -y) for x, y in pts_2d]
    # Decke:  Y = base_z + Geschosshöhe
    top_3d    = [(x, base_z + extrusion_h, -y) for x, y in pts_2d]

    # Alle Vertices: zuerst Bodenpunkte (0..n-1), dann Deckenpunkte (n..2n-1)
    verts = bottom_3d + top_3d
    triangles = []

    # Schritt 4: Dreiecke erzeugen

    # Boden-Fläche (Normale zeigt nach UNTEN -> Wicklungsreihenfolge umkehren: a,c,b statt a,b,c)
    for a, b, c in tris_2d:
        triangles.append((a, c, b))

    # Decken-Fläche (Normale zeigt nach OBEN -> normale Wicklung a,b,c)
    # Deckenpunkte sind um n verschoben (n = Anzahl Bodenpunkte)
    for a, b, c in tris_2d:
        triangles.append((a+n, b+n, c+n))

    # Aussenwände (Seitenflächen entlang des Aussenrings)
    # Je zwei Dreiecke pro Kante bilden ein Rechteck zwischen Boden und Decke
    ext_n = len(list(shapely_poly.exterior.coords)) - 1  # Anzahl Aussenkanten-Punkte
    for i in range(ext_n):
        j = (i+1) % ext_n   # Nächster Punkt (mit Wrap-around)
        # Unteres Dreieck der Wand
        triangles.append((i,   j,   i+n))
        # Oberes Dreieck der Wand
        triangles.append((j,   j+n, i+n))

    # Innenwände (Seitenflächen entlang der Loch-Ränder, falls Polygon Löcher hat)
    # Gleiche Logik wie Aussenwände, aber Wicklungsreihenfolge umgekehrt (Löcher sind innen)
    offset = ext_n
    for hole in shapely_poly.interiors:
        hole_n = len(list(hole.coords)) - 1
        for i in range(hole_n):
            j = (i+1) % hole_n
            b0, b1 = offset+i,   offset+j      # Bodenpunkte des Lochrings
            t0, t1 = offset+i+n, offset+j+n    # Deckenpunkte des Lochrings
            triangles.append((b0, t0, b1))
            triangles.append((b1, t0, t1))
        offset += hole_n

    return verts, triangles, None


# ---------------------------------------------------------------------------
# 8. GLB SCHREIBEN
#    Erzeugt eine binäre GLB-Datei (glTF Binary) aus den 3D-Meshes.
# ---------------------------------------------------------------------------

def _align4(n):
    """Rundet n auf das nächste Vielfache von 4 auf (für GLB-Byte-Alignment)."""
    return n + (-n % 4)


def build_glb(mesh_list, color_rgb, output_path, origin_lv95, epsg=2056):
    """
    Schreibt eine GLB-Datei (binäres glTF 2.0) mit allen übergebenen Meshes.

    Alle Node-Translations sind [0,0,0] – die LV95-Koordinaten stecken
    bereits direkt in den Vertex-Positionen (keine separate Verschiebung nötig).

    Parameter:
        mesh_list:    Liste von (verts, tris, _, obj_name) pro Mesh
        color_rgb:    Farbe als (r, g, b) Tupel (0.0–1.0)
        output_path:  Pfad zur Ausgabedatei (.glb)
        origin_lv95:  (E, N, H) Referenzpunkt für Metadaten
        epsg:         Koordinatensystem (Standard: 2056 = LV95)
    """
    # Leere Meshes herausfiltern
    valid = [(v, t, o, n) for v, t, o, n in mesh_list if v and t]
    if not valid:
        print(f"  Keine Geometrie -> {output_path.name} uebersprungen")
        return

    r, g, b = color_rgb

    # Binärer Datenpuffer (alle Vertex- und Index-Daten zusammen)
    binary   = bytearray()
    bviews   = []   # BufferViews: Teilbereiche des Binärpuffers
    accs     = []   # Accessors: beschreiben die Datentypen in den BufferViews
    nodes    = []   # GLB-Nodes (eine pro Mesh)
    meshes_gl = []  # GLB-Mesh-Objekte

    for verts, tris, _unused, obj_name in valid:
        # --- Vertex-Daten vorbereiten ---
        # Vertices als flaches Float-Array: [x0,y0,z0, x1,y1,z1, ...]
        vf = [c for v in verts for c in (float(v[0]), float(v[1]), float(v[2]))]
        vb = struct.pack(f"<{len(vf)}f", *vf)   # Als Little-Endian Floats verpacken

        # --- Index-Daten vorbereiten ---
        # Dreiecke als flaches Integer-Array: [i0,j0,k0, i1,j1,k1, ...]
        idx_flat = [i for t in tris for i in t]
        ib = struct.pack(f"<{len(idx_flat)}I", *idx_flat)  # Als Unsigned Integers verpacken

        # Min/Max für jeden Kanal (benötigt von GLB-Standard für Bounding Box)
        glb_xs = [v[0] for v in verts]
        glb_ys = [v[1] for v in verts]
        glb_zs = [v[2] for v in verts]

        # Vertex-Daten an den Puffer anhängen und BufferView registrieren
        vs = len(binary)          # Startposition im Puffer
        binary += vb
        bv_v = len(bviews)
        bviews.append(BufferView(buffer=0, byteOffset=vs,
                                 byteLength=len(vb), target=ARRAY_BUFFER))

        # 4-Byte-Alignment einhalten bevor die Index-Daten folgen
        is_ = _align4(len(binary))
        binary += b"\x00" * (is_ - len(binary))   # Padding-Bytes
        binary += ib
        bv_i = len(bviews)
        bviews.append(BufferView(buffer=0, byteOffset=is_,
                                 byteLength=len(ib), target=ELEMENT_ARRAY_BUFFER))

        # Accessor für Vertex-Positionen (3D-Float-Vektoren)
        av = len(accs)
        accs.append(Accessor(bufferView=bv_v, byteOffset=0,
                             componentType=FLOAT, count=len(verts), type="VEC3",
                             min=[min(glb_xs), min(glb_ys), min(glb_zs)],
                             max=[max(glb_xs), max(glb_ys), max(glb_zs)]))

        # Accessor für Dreiecks-Indizes (Unsigned Integer Skalare)
        ai = len(accs)
        accs.append(Accessor(bufferView=bv_i, byteOffset=0,
                             componentType=UNSIGNED_INT,
                             count=len(idx_flat), type="SCALAR"))

        # GLB-Primitive: verbindet Positions-Accessor, Index-Accessor und Material
        prim = Primitive(attributes={"POSITION": av},
                         indices=ai, material=0, mode=TRIANGLES)

        mesh_idx = len(meshes_gl)
        meshes_gl.append(Mesh(name=obj_name, primitives=[prim]))

        # GLB-Node: Einheitstransformation (Koordinaten stecken bereits in Vertices)
        nodes.append(Node(name=obj_name, mesh=mesh_idx,
                          translation=[0.0, 0.0, 0.0]))

    if not nodes: return

    # Root-Node mit Georeferenzierungs-Metadaten (in GLB "extras" gespeichert)
    root = Node(
        name="LV95_origin",
        children=list(range(len(nodes))),
        extras={
            "crs":      f"EPSG:{epsg}",          # Koordinatensystem
            "origin_E": float(origin_lv95[0]),   # Ost-Koordinate des Referenzpunkts
            "origin_N": float(origin_lv95[1]),   # Nord-Koordinate des Referenzpunkts
            "origin_H": float(origin_lv95[2]),   # Höhe des Referenzpunkts
            "note":     "Vertices enthalten absolute LV95-Koordinaten (EPSG:2056). "
                        "GLB-Achsen: X=E, Y=H, Z=-N.",
        }
    )

    # GLB-Datenstruktur zusammenbauen
    gltf           = GLTF2()
    gltf.asset     = Asset(version="2.0", generator="SwissALTI3D-GLB-LV95")
    gltf.scene     = 0
    gltf.scenes    = [Scene(nodes=[len(nodes)])]    # Root-Node als Scene-Einstieg
    gltf.nodes     = nodes + [root]                 # Mesh-Nodes + Root-Node
    gltf.meshes    = meshes_gl
    gltf.materials = [Material(                     # Ein einziges Material für alle Objekte
        name="mat",
        pbrMetallicRoughness=PbrMetallicRoughness(
            baseColorFactor=[r, g, b, 1.0],         # RGBA (vollständig opak)
            metallicFactor=0.0,                     # Kein Metall-Look
            roughnessFactor=0.8),                   # Leicht rau
        doubleSided=True)]                          # Beide Seiten sichtbar
    gltf.accessors   = accs
    gltf.bufferViews = bviews
    gltf.buffers     = [Buffer(byteLength=len(binary))]
    gltf.set_binary_blob(bytes(binary))             # Binärdaten einbetten
    gltf.save_binary(str(output_path))              # Als .glb speichern

    kb = output_path.stat().st_size // 1024
    print(f"  Gespeichert: {output_path.name}  ({len(nodes)} Objekte, {kb} KB)")
    print(f"  Georef: EPSG:{epsg}  E={origin_lv95[0]:.1f}  N={origin_lv95[1]:.1f}  H={origin_lv95[2]:.1f}")


# ---------------------------------------------------------------------------
# 9. MAIN – Hauptprogramm
#    Orchestriert alle Schritte: Laden -> Lesen -> Verarbeiten -> Ausgabe
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("SwissALTI3D + DXF => GLB Konverter  [LV95-Koordinaten]")
    print("=" * 60)

    # ---- Schritt 1: Daten laden ----
    dem      = load_dem(TIF_PATTERN)            # Höhenmodell laden
    dxf_path = find_dxf(SCRIPT_DIR, DXF_PATH_OVERRIDE)  # DXF-Datei finden
    raw_objs = read_dxf(dxf_path)              # DXF einlesen
    print()

    # ---- Schritt 2: Gebiets-Referenzpunkt berechnen ----
    # Mittelpunkt aller Punkte für die Georeferenzierungs-Metadaten
    all_pts = [(x, y) for items in raw_objs.values()
                      for pts, _, _ in items for x, y in pts]
    if all_pts:
        cx_g = sum(p[0] for p in all_pts) / len(all_pts)
        cy_g = sum(p[1] for p in all_pts) / len(all_pts)
    else:
        cx_g, cy_g = 0.0, 0.0

    cz_g        = get_z(dem, cx_g, cy_g)       # Höhe am Mittelpunkt aus DEM
    origin_lv95 = (cx_g, cy_g, cz_g)           # LV95-Referenzpunkt (E, N, H)
    print(f"Gebietsmittelpunkt LV95: E={cx_g:.1f}  N={cy_g:.1f}  H={cz_g:.1f}\n")

    # ---- Schritt 3: Boolean-Differenz ----
    # Höher-priorisierte Objekte aus niedriger-priorisierten ausstanzen
    print("Boolean-Differenz (Ueberlappungen entfernen)...")
    clean = subtract_higher_priority(raw_objs)
    for k, v in clean.items():
        print(f"  {k}: {len(raw_objs.get(k,[]))} -> {len(v)} Teilpolygone")
    print()

    # ---- Schritt 4: Pro Kategorie GLB erzeugen ----
    for kat in ["gebaeude", "strassen", "plaetze"]:
        print(f"-- {kat.upper()} --")
        items = clean.get(kat, [])
        if not items:
            print("  Keine Geometrie.\n")
            continue

        mesh_list = []
        skipped   = 0

        for shapely_poly, hoehe, layer_name in items:
            if kat == "gebaeude":
                # Gebäude: In Einzelgeschosse aufteilen und stapeln
                floors  = geschoss_hoehen(hoehe)   # Liste der Geschosshöhen
                offset  = 0.0   # Höhenoffset (wächst mit jedem Geschoss)
                ok      = True

                for f_idx, f_h in enumerate(floors):
                    # Geschoss-Name: EG für das erste, OG1/OG2/... für die anderen
                    g_name = (f"{layer_name}_EG" if f_idx == 0
                              else f"{layer_name}_OG{f_idx}")

                    # 3D-Mesh für dieses Geschoss bauen
                    verts, tris, _ = build_flat_mesh(
                        shapely_poly, f_h, dem, base_offset=offset)

                    if verts is None:
                        ok = False; break   # Triangulierung fehlgeschlagen

                    mesh_list.append((verts, tris, None, g_name))
                    offset += f_h  # Nächstes Geschoss startet höher

                if not ok:
                    skipped += 1
            else:
                # Strassen / Plätze: ein einzelner Volumen-Block
                verts, tris, _ = build_flat_mesh(shapely_poly, hoehe, dem)
                if verts is None:
                    skipped += 1
                    continue
                mesh_list.append((verts, tris, None, layer_name))

        if skipped:
            print(f"  {skipped} uebersprungen (Triangulierung fehlgeschlagen)")

        # GLB-Datei schreiben (eine pro Kategorie)
        build_glb(mesh_list, COLORS[kat], OUTPUT_DIR / f"{kat}.glb", origin_lv95)
        print()

    # ---- Abschluss ----
    print(f"Fertig! Output: {OUTPUT_DIR}")
    print("Vorschau: https://gltf-viewer.donmccurdy.com/")
    print()
    print("Hinweis Blender-Import:")
    print("  Objekte liegen in echten LV95-Koordinaten.")
    print("  Blender-Achsen nach Import: X=E (Ost), Y=H (Hoehe), Z=-N (Sued).")


# Skript direkt ausführen (nicht als importiertes Modul)
if __name__ == "__main__":
    main()