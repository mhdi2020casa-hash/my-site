"""Rachma Studio: tswira -> rachma (ghorza cross-stitch) -> DST, m3a chat."""
import io, json, os, tempfile, urllib.error, urllib.request, zipfile
import cv2
import numpy as np
import pyembroidery as emb
from pro import pro_dst_pattern
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

MODEL = "gemini-3.5-flash-lite"
DEFAULTS = {"width": 60, "colors": 4, "cell_mm": 2.0, "remove_bg": True,
            "mirror": False, "recolor": {}, "hide": [], "style": "x", "underlay": False, "gap": 4}
LIMITS = {"width": (10, 200), "colors": (2, 12), "cell_mm": (1.0, 4.0)}


def make_grid(img, s):
    """Rje3 grid (list of rows: index dyal loun wla None) w palette."""
    img = ImageOps.exif_transpose(img).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    img = Image.alpha_composite(white, img).convert("RGB")
    w = s["width"]
    h = max(1, round(img.height * w / img.width))
    if h > 800:
        h, w = 800, max(1, round(img.width * 800 / img.height))
    q = img.resize((w, h), Image.LANCZOS).quantize(colors=s["colors"], method=Image.Quantize.MAXCOVERAGE, kmeans=3, dither=Image.Dither.NONE)
    if s["mirror"]:
        q = ImageOps.mirror(q)
    px, raw = list(q.getdata()), q.getpalette()
    used = sorted(set(px), key=px.count, reverse=True)
    palette = ["#%02x%02x%02x" % tuple(raw[i * 3:i * 3 + 3]) for i in used]
    bg = None
    if s["remove_bg"]:  # l-khalfiya = loun li ghaleb f les bords
        edge = px[:w] + px[-w:] + px[::w] + px[w - 1::w]
        bg = used.index(max(set(edge), key=edge.count))
    hidden = {int(n) - 1 for n in s["hide"]}
    for n, color in s["recolor"].items():
        i = int(n) - 1
        if 0 <= i < len(palette):
            palette[i] = color
    idx = [used.index(p) for p in px]
    grid = [[None if i in hidden else i for i in idx[y * w:(y + 1) * w]] for y in range(h)]
    if bg is not None:  # mse7 ghir l-khalfiya li mlaSqa b l-bords
        same = np.array([used.index(p) == bg for p in px], np.uint8).reshape(h, w)
        labels = cv2.connectedComponents(same, connectivity=4)[1]
        edges = np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]
        for y, x in zip(*np.nonzero(np.isin(labels, edges[edges > 0]))):
            grid[y][x] = None
    return grid, palette


def chart(grid, palette, size=10):
    h, w = len(grid), len(grid[0])
    im = Image.new("RGB", (w * size + 1, h * size + 1), "white")
    d = ImageDraw.Draw(im)
    for y, row in enumerate(grid):
        for x, c in enumerate(row):
            if c is not None:
                x0, y0 = x * size, y * size
                d.line([x0 + 1, y0 + 1, x0 + size - 1, y0 + size - 1], fill=palette[c], width=3)
                d.line([x0 + size - 1, y0 + 1, x0 + 1, y0 + size - 1], fill=palette[c], width=3)
    for x in range(w + 1):
        d.line([x * size, 0, x * size, h * size], fill="#777" if x % 10 == 0 else "#ddd")
    for y in range(h + 1):
        d.line([0, y * size, w * size, y * size], fill="#777" if y % 10 == 0 else "#ddd")
    return im


def make_dst(grid, palette, cell_mm):
    """Kol morabba3 = ghorza X. Wahdat DST: 0.1 mm."""
    pat, c = emb.EmbPattern(), round(cell_mm * 10)
    first = True
    for k, color in enumerate(palette):
        if not any(k in row for row in grid):
            continue
        if not first:
            pat.add_command(emb.COLOR_CHANGE)
        first = False
        pat.add_thread({"color": int(color[1:], 16)})
        for y, row in enumerate(grid):
            xs = [x for x, v in enumerate(row) if v == k]
            for x in (xs if y % 2 == 0 else xs[::-1]):
                l, t, r, b = x * c, y * c, (x + 1) * c, (y + 1) * c
                for a, z in (((l, t), (r, b)), ((r, t), (l, b))):
                    pat.add_stitch_absolute(emb.JUMP, *a)
                    pat.add_stitch_absolute(emb.STITCH, *a)
                    pat.add_stitch_absolute(emb.STITCH, *z)
    pat.add_command(emb.END)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rachma.dst")
        emb.write_dst(pat, path)
        with open(path, "rb") as f:
            return f.read()


def fill_dst(grid, palette, style):
    """Satin / tatami: kol ster 0.4 mm, kol pixel 0.4 mm (4 wahdat DST)."""
    pat, c = emb.EmbPattern(), 4
    step = 70 if style == "satin" else 35  # toul l-ghorza l-a9sa: 7 mm / 3.5 mm
    first = True
    for k, color in enumerate(palette):
        if not any(k in row for row in grid):
            continue
        if not first:
            pat.add_command(emb.COLOR_CHANGE)
        first = False
        pat.add_thread({"color": int(color[1:], 16)})
        for y, row in enumerate(grid):
            runs, x = [], 0
            while x < len(row):
                if row[x] == k:
                    a = x
                    while x < len(row) and row[x] == k:
                        x += 1
                    runs.append((a * c, x * c))
                else:
                    x += 1
            back = y % 2 == 1
            for a, b in (runs[::-1] if back else runs):
                shift = (y % 3) * step // 3 if style == "tatami" else 0
                pts = [a] + list(range(a + (shift or step), b, step)) + [b]
                if back:
                    pts = pts[::-1]
                pat.add_stitch_absolute(emb.JUMP, pts[0], y * c)
                for p in pts:
                    pat.add_stitch_absolute(emb.STITCH, p, y * c)
    pat.add_command(emb.END)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rachma.dst")
        emb.write_dst(pat, path)
        with open(path, "rb") as f:
            return f.read()


def solid(grid, palette):
    im = Image.new("RGB", (len(grid[0]), len(grid)), "white")
    d = ImageDraw.Draw(im)
    for y, row in enumerate(grid):
        for x, c in enumerate(row):
            if c is not None:
                d.point((x, y), fill=palette[c])
    return im.resize((im.width * 3, im.height * 3), Image.NEAREST)


def read_dst(data):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.dst")
        with open(path, "wb") as f:
            f.write(data)
        return emb.read(path)


def simulate(pat, colors, percent, background):
    """Rsem l-khyout b7al ma ghadi ytpikaw."""
    x1, y1, x2, y2 = pat.bounds()
    k = 1400 / max(x2 - x1, y2 - y1, 1)
    im = Image.new("RGB", (int((x2 - x1) * k) + 40, int((y2 - y1) * k) + 40), background)
    d = ImageDraw.Draw(im)
    width = max(2, round(3.5 * k))  # khit ~0.35 mm
    n, i, last = int(len(pat.stitches) * percent / 100), 0, None
    for x, y, cmd in pat.stitches[:n]:
        cmd &= emb.COMMAND_MASK
        p = ((x - x1) * k + 20, (y - y1) * k + 20)
        if cmd == emb.COLOR_CHANGE:
            i += 1
        elif cmd == emb.STITCH and last:
            d.line([last, p], fill=colors[min(i, len(colors) - 1)], width=width)
        last = p
    return im


def pro_dst(grid, palette, underlay=False, gap=4):
    pat, _ = pro_dst_pattern(grid, palette, underlay, gap)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rachma.dst")
        emb.write_dst(pat, path)
        with open(path, "rb") as f:
            return f.read()


def clean(new, s):
    """Qbel ghir les reglages li s7a7."""
    out = dict(s)
    for k, v in new.items():
        try:
            if k in LIMITS:
                lo, hi = LIMITS[k]
                out[k] = type(DEFAULTS[k])(min(hi, max(lo, float(v))))
            elif k in ("remove_bg", "mirror") and isinstance(v, bool):
                out[k] = v
            elif k == "style" and v in ("x", "satin", "tatami", "pro"):
                out[k] = v
            elif k == "hide":
                out[k] = [int(n) for n in v]
            elif k == "recolor":
                out[k] = {str(int(n)): c for n, c in v.items()
                          if len(c) == 7 and c[0] == "#" and int(c[1:], 16) >= 0}
        except (TypeError, ValueError, AttributeError):
            pass
    return out


def ask_ai(key, history, s, palette):
    system = (
        "Nta mosa3id khabir f tarz (broderie), b l-khosous tarz maghribi. Jaweb b darija "
        "3la ay so2al: rachma, ghorzat, tob, khit, ibra, machine, DST. Ila ma mt2akedch, goulha. "
        'Reje3 GHIR JSON: {"reply": "...", "settings": {}}. Ila l-user talab tbeddel rachma, '
        "7ot f settings ghir li tbeddel: width (10-200), colors (2-12), cell_mm (1-4), "
        'style ("x", "satin", "tatami" wla "pro"), remove_bg, mirror (bool), hide (liste d numéros), recolor ({"1": "#rrggbb"}). '
        f"Reglages daba: {json.dumps(s)}. Palette (numéro 1..n): {palette}")
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                      "parts": [{"text": m["content"]}]} for m in history[-11:]],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    parts = out["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    data = json.loads(text[text.find("{"):text.rfind("}") + 1])
    return data.get("reply", ""), data.get("settings", {})


def chat_panel(key, palette):
    ss = st.session_state
    st.caption("Sowel 3la tarz, ola goul lia chno nbeddel f rachma.")
    box = st.container(height=420)
    for m in ss.chat:
        box.chat_message(m["role"]).write(m["content"])
    msg = st.chat_input("Ktb so2al dyalk hna")
    if not msg:
        return
    if not key:
        st.warning("Zid Gemini API key (fabor) f l-janb.")
        return
    history = ss.chat + [{"role": "user", "content": msg}]
    try:
        reply, new = ask_ai(key, history, ss.s, palette)
    except urllib.error.HTTPError as e:
        st.error(f"Chat ma khdemch ({e.code}): t2ked mn l-key, ola tsenna ila salat l-quota.")
        return
    except Exception as e:
        st.error(f"Chat ma khdemch: {e}")
        return
    ss.s = clean(new, ss.s)
    ss.chat = history + [{"role": "assistant", "content": reply or "Safi."}]
    st.rerun()


def main():
    st.set_page_config(page_title="Rachma Studio", page_icon="🧵", layout="wide")
    st.title("Rachma Studio")
    ss = st.session_state
    ss.setdefault("s", dict(DEFAULTS))
    ss.setdefault("chat", [])
    with st.sidebar:
        file = st.file_uploader("Tla3 tswira dyal rachma", ["png", "jpg", "jpeg", "webp"])
        s = ss.s
        names = {"x": "Ghorza X", "satin": "Satin", "tatami": "Tatami", "pro": "Pro (tatami + bordure)"}
        s["style"] = st.radio("No3 l-ghorza", list(names), list(names).index(s["style"]), format_func=names.get)
        if s["style"] == "pro":
            s["underlay"] = st.checkbox("Frach (underlay)", s["underlay"])
            s["gap"] = st.select_slider("Bin l-khyout (mm)", [4, 5, 6], s["gap"], format_func=lambda g: f"{g/10:.1f}")
        s["width"] = st.slider("3ard (ghorzat)", 10, 200, s["width"])
        s["colors"] = st.slider("3adad l-alwan", 2, 12, s["colors"])
        s["cell_mm"] = st.slider("Qyas l-ghorza (mm)", 1.0, 4.0, s["cell_mm"], 0.5)
        s["remove_bg"] = st.checkbox("7yed l-khalfiya", s["remove_bg"])
        s["mirror"] = st.checkbox("9leb (miroir)", s["mirror"])
        typed = st.text_input("Gemini API key (l chat)", type="password")
        try:
            saved = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            saved = ""
        key = typed or saved or os.getenv("GEMINI_API_KEY", "")
    fill = ss.s["style"] != "x"
    opts = dict(ss.s)
    if fill:  # nfs l-qyas, b pixels dyal 0.4 mm
        opts["width"] = min(800, round(ss.s["width"] * ss.s["cell_mm"] / (0.2 if ss.s["style"] == "pro" else 0.4)))
    grid, palette = make_grid(Image.open(file), opts) if file else (None, [])
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Chat tarz")
        chat_slot = st.container()
    with left:
        if not file:
            st.info("Bda b tswira wad7a, mqabla nichan, w fiha ghir rachma.")
        else:
            h, w, mm = len(grid), len(grid[0]), (0.2 if ss.s["style"] == "pro" else 0.4) if fill else ss.s["cell_mm"]
            total = sum(v is not None for row in grid for v in row)
            st.write(f"{w*mm/10:.1f} × {h*mm/10:.1f} cm" + ("" if fill else f", {w} × {h} ghorza"))
            preview = solid(grid, palette) if fill else chart(grid, palette)
            data = None
            if total:
                if ss.s["style"] == "pro":
                    data = pro_dst(grid, palette, ss.s["underlay"], ss.s["gap"])
                else:
                    data = fill_dst(grid, palette, ss.s["style"]) if fill else make_dst(grid, palette, mm)
            tab_fiche, tab_sim = st.tabs(["Fiche", "Simulation piquage"])
            tab_fiche.image(preview)
            with tab_sim:
                if data:
                    bg = st.color_picker("Loun t-tob", "#d9d4c7")
                    percent = st.slider("Stitch player (%)", 0, 100, 100)
                    used = [c for i, c in enumerate(palette) if any(i in row for row in grid)]
                    pat = read_dst(data)
                    st.image(simulate(pat, used, percent, bg))
                    st.caption(f"{pat.count_stitch_commands(emb.STITCH)} ghorza")
            legend = []
            for i, c in enumerate(palette):
                n = sum(row.count(i) for row in grid)
                if n:
                    legend.append(f"{i+1}. {c}: {n} {'pixel' if fill else 'ghorza'}")
                    st.markdown(f"<span style='color:{c}'>■</span> {legend[-1]}", unsafe_allow_html=True)
            if total:
                png, z = io.BytesIO(), io.BytesIO()
                preview.save(png, "PNG")
                with zipfile.ZipFile(z, "w") as f:
                    f.writestr("rachma.dst", data)
                    f.writestr("fiche.png", png.getvalue())
                    f.writestr("alwan.txt", "\n".join(legend))
                st.download_button("Hbbet DST + fiche", z.getvalue(), "rachma.zip")
    with chat_slot:
        chat_panel(key, palette)


if __name__ == "__main__":
    main()
