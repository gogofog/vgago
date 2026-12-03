# -*- coding: utf-8 -*-
"""
Wexxyy Voice — голосовой чейнджер в реальном времени (вымышленные персонажи и эффекты).
Запуск:   python WexxyyVoice.py
Нужно:    pip install customtkinter sounddevice numpy scipy
Чтобы голос слышали Discord / игра / OBS — поставьте бесплатный VB-Cable (vb-audio.com/Cable),
выберите ВЫХОД = «CABLE Input», а в Discord/игре микрофон = «CABLE Output».
"""
import sys, os, json, threading
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

APP = "Wexxyy Voice"
SR = 48000
BLOCK = 1024
DATA_DIR = os.path.join(os.environ.get("APPDATA", "."), "WexxyyVoice")
CFG_FILE = os.path.join(DATA_DIR, "settings.json")

DARK = dict(bg="#0c0d10", side="#101114", card="#14161a", card2="#1a1d22", line="#262930",
            text="#e9ebf0", muted="#7d8493", ok="#34e0a1", bad="#f2616a", warn="#f5b84a")
ACCENT = "#34e0a1"


# ═════════════════════════════ DSP: эффекты (с состоянием между блоками) ═════════════════════════════
class Effect:
    def process(self, x):
        return x


class Pitch(Effect):
    """Смена тона: два линии задержки с перекрёстным затуханием. ratio>1 — выше, <1 — ниже."""
    def __init__(self, ratio, window=0.045):
        self.ratio = ratio
        self.W = int(SR * window)
        self.L = self.W * 2 + BLOCK * 2
        self.buf = np.zeros(self.L, np.float32)
        self.pos = 0
        self.phase = 0.0

    def set_ratio(self, r):
        self.ratio = r

    def process(self, x):
        n = len(x)
        if abs(self.ratio - 1.0) < 1e-3:
            return x
        L, W = self.L, self.W
        idx = (self.pos + np.arange(n)) % L
        self.buf[idx] = x
        step = (1.0 - self.ratio) / W
        ph1 = (self.phase + step * (np.arange(n) + 1)) % 1.0
        ph2 = (ph1 + 0.5) % 1.0
        out = np.zeros(n, np.float32)
        base = (self.pos + np.arange(n)).astype(np.float64)
        for ph in (ph1, ph2):
            d = ph * W
            r = base - d
            i0 = np.floor(r).astype(np.int64)
            fr = (r - i0).astype(np.float32)
            a = self.buf[i0 % L]
            b = self.buf[(i0 + 1) % L]
            g = (0.5 - 0.5 * np.cos(2 * np.pi * ph)).astype(np.float32)
            out += g * (a + (b - a) * fr)
        self.phase = float(ph1[-1])
        self.pos = (self.pos + n) % L
        return out


class Filter(Effect):
    def __init__(self, kind, freq, order=2):
        nyq = SR / 2
        f = [min(0.99, v / nyq) for v in freq] if isinstance(freq, (list, tuple)) else min(0.99, freq / nyq)
        self.b, self.a = butter(order, f, btype=kind)
        self.zi = lfilter_zi(self.b, self.a) * 0.0

    def process(self, x):
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y.astype(np.float32)


class Ring(Effect):
    """Кольцевая модуляция — «металл», робот."""
    def __init__(self, freq, mix=1.0):
        self.f, self.mix, self.t = freq, mix, 0

    def process(self, x):
        t = (self.t + np.arange(len(x))) / SR
        self.t += len(x)
        m = np.sin(2 * np.pi * self.f * t).astype(np.float32)
        return x * (1 - self.mix) + x * m * self.mix


class Tremolo(Effect):
    def __init__(self, freq, depth):
        self.f, self.d, self.t = freq, depth, 0

    def process(self, x):
        t = (self.t + np.arange(len(x))) / SR
        self.t += len(x)
        m = 1 - self.d + self.d * (0.5 + 0.5 * np.sin(2 * np.pi * self.f * t))
        return (x * m).astype(np.float32)


class Vibrato(Effect):
    """Колебание тона (дрожь/«потусторонний» голос)."""
    def __init__(self, freq, depth_ms):
        self.f = freq
        self.A = depth_ms / 1000 * SR
        self.L = int(self.A * 2 + BLOCK * 2 + 8)
        self.buf = np.zeros(self.L, np.float32)
        self.pos = 0
        self.t = 0

    def process(self, x):
        n, L = len(x), self.L
        ar = np.arange(n)
        self.buf[(self.pos + ar) % L] = x
        t = (self.t + ar) / SR
        d = self.A + self.A * np.sin(2 * np.pi * self.f * t)
        r = (self.pos + ar) - d
        i0 = np.floor(r).astype(np.int64)
        fr = (r - i0).astype(np.float32)
        a, b = self.buf[i0 % L], self.buf[(i0 + 1) % L]
        self.pos = (self.pos + n) % L
        self.t += n
        return a + (b - a) * fr


class Drive(Effect):
    def __init__(self, gain):
        self.g = gain

    def process(self, x):
        return (np.tanh(x * self.g) / np.tanh(self.g)).astype(np.float32)


class Crush(Effect):
    """Понижение частоты и разрядности — «рация», «телефон»."""
    def __init__(self, hold, bits):
        self.h, self.q, self.c = hold, 2 ** (bits - 1), 0

    def process(self, x):
        n = len(x)
        idx = ((self.c + np.arange(n)) // self.h) * self.h - self.c
        idx = np.clip(idx, -self.h, n - 1)
        y = np.where(idx >= 0, x[np.clip(idx, 0, n - 1)], x)
        self.c = (self.c + n) % (self.h * 1000)
        return (np.round(y * self.q) / self.q).astype(np.float32)


class Echo(Effect):
    def __init__(self, delay_s, feedback, mix):
        self.D = max(BLOCK, int(delay_s * SR))
        self.fb, self.mix = feedback, mix
        self.buf = np.zeros(self.D, np.float32)
        self.pos = 0

    def process(self, x):
        n, D = len(x), self.D
        idx = (self.pos + np.arange(n)) % D
        dl = self.buf[idx].copy()
        self.buf[idx] = x + dl * self.fb
        self.pos = (self.pos + n) % D
        return x + dl * self.mix


class Reverb(Effect):
    """Простая реверберация из параллельных гребёнчатых фильтров."""
    def __init__(self, size=1.0, mix=0.3):
        base = [0.0297, 0.0371, 0.0411, 0.0437]
        self.combs = [Echo(d * size * 1.6, 0.72, 1.0) for d in base]
        self.mix = mix

    def process(self, x):
        wet = sum(c.process(x) - x for c in self.combs) * 0.25
        return x + wet * self.mix * 2.2


class Noise(Effect):
    """Шум эфира; crackle>0 — треск."""
    def __init__(self, level, crackle=0.0):
        self.l, self.c = level, crackle
        self.rng = np.random.default_rng(1)

    def process(self, x):
        n = len(x)
        nz = self.rng.standard_normal(n).astype(np.float32) * self.l
        if self.c > 0:
            nz *= (self.rng.random(n) < self.c).astype(np.float32) * 6
        return x + nz


class Bubbles(Effect):
    """Пузырьки (водолаз): всплески шума под низкочастотную огибающую."""
    def __init__(self, level):
        self.l, self.t = level, 0
        self.rng = np.random.default_rng(7)
        self.lp = Filter("lowpass", 700)

    def process(self, x):
        n = len(x)
        t = (self.t + np.arange(n)) / SR
        self.t += n
        env = np.clip(np.sin(2 * np.pi * 0.37 * t) * np.sin(2 * np.pi * 1.9 * t) - 0.35, 0, 1)
        nz = self.lp.process(self.rng.standard_normal(n).astype(np.float32))
        return x + nz * env.astype(np.float32) * self.l


class Gain(Effect):
    def __init__(self, g):
        self.g = g

    def process(self, x):
        return x * self.g


class Layers(Effect):
    """Параллельные ветки (хор, демон из нескольких голосов)."""
    def __init__(self, branches):
        self.branches = [([f for f in chain], g) for chain, g in branches]

    def process(self, x):
        out = np.zeros_like(x)
        for chain, g in self.branches:
            y = x
            for fx in chain:
                y = fx.process(y)
            out += y * g
        return out


# ═════════════════════════════ голоса (создаются заново при выборе) ═════════════════════════════
# (название, подпись, эмодзи, фабрика цепочки)
def _voices():
    P, F, R = Pitch, Filter, Ring
    return [
        ("Без эффекта", "Чистый микрофон", "🎙", lambda: []),
        ("Демон", "Низкий рык с эхом", "😈", lambda: [
            Layers([([P(0.62)], 0.8), ([P(0.80)], 0.45), ([P(0.5), Drive(4)], 0.4)]),
            F("lowpass", 4200), Drive(2.2), Reverb(1.3, 0.35), Echo(0.12, 0.35, 0.3)]),
        ("Водолаз", "Глухо, под водой, пузырьки", "🤿", lambda: [
            P(0.9), F("lowpass", 1100, 3), F("highpass", 140), Vibrato(0.6, 2.5),
            Tremolo(0.25, 0.25), Bubbles(0.07), Gain(1.6)]),
        ("Рация", "Радиосвязь, шум эфира", "📻", lambda: [
            F("highpass", 450, 3), F("lowpass", 2800, 3), Drive(3.5), Crush(3, 8),
            Noise(0.012, 0.0), Gain(1.2)]),
        ("Робот", "Металлический голос", "🤖", lambda: [R(55, 0.85), F("highpass", 120), Gain(1.3)]),
        ("Киборг", "Холодный, хрипящий", "🦾", lambda: [
            P(0.88), R(30, 1.0), Drive(2.5), F("lowpass", 4500), Gain(1.2)]),
        ("Мужской", "Ниже тоном", "👨", lambda: [P(0.78), F("lowpass", 7000)]),
        ("Женский", "Выше тоном", "👩", lambda: [P(1.28), F("highpass", 150)]),
        ("Ребёнок", "Очень высокий", "🧒", lambda: [P(1.55), F("highpass", 250)]),
        ("Бурундук", "Мультяшный писк", "🐿", lambda: [P(1.95), F("highpass", 300), Gain(1.2)]),
        ("Великан", "Огромный, гулкий", "🗿", lambda: [P(0.5), F("lowpass", 3500), Reverb(1.5, 0.3), Gain(1.4)]),
        ("Орк", "Грубый, рычащий", "👹", lambda: [
            Layers([([P(0.72)], 0.9), ([P(0.55), Drive(3)], 0.35)]), Drive(2.2), F("lowpass", 3500), Gain(1.1)]),
        ("Монстр", "Низкий + рычание", "👾", lambda: [
            P(0.45), Drive(4), Tremolo(24, 0.45), F("lowpass", 3000), Reverb(1.1, 0.2), Gain(1.4)]),
        ("Призрак", "Эхо и дрожь", "👻", lambda: [
            P(0.97), Vibrato(5.5, 2.0), F("highpass", 250), Reverb(1.6, 0.55), Echo(0.28, 0.5, 0.45)]),
        ("Инопланетянин", "Чужой, булькающий", "👽", lambda: [
            P(1.2), Vibrato(9, 1.6), R(210, 0.35), F("highpass", 180), Echo(0.05, 0.3, 0.25)]),
        ("Телефон", "Узкая полоса, старая связь", "☎️", lambda: [
            F("highpass", 320, 3), F("lowpass", 3300, 3), Crush(2, 9), Gain(1.3)]),
        ("Мегафон", "Громкоговоритель", "📢", lambda: [
            F("highpass", 500, 3), F("lowpass", 4000, 3), Drive(6), Echo(0.09, 0.3, 0.3), Gain(0.8)]),
        ("Пещера", "Гулкое эхо", "🕳", lambda: [Reverb(2.0, 0.5), Echo(0.35, 0.5, 0.4)]),
        ("Космос", "Далёкая станция", "🛰", lambda: [
            F("highpass", 300, 3), F("lowpass", 3200, 3), Vibrato(0.4, 3.0), Noise(0.01, 0.0),
            Reverb(1.4, 0.4), Echo(0.4, 0.4, 0.35)]),
        ("Старик", "Дрожащий, хриплый", "👴", lambda: [
            P(0.88), Vibrato(5.0, 1.4), F("lowpass", 4200), Noise(0.003, 0.0)]),
        ("Гном", "Писклявый и грубый", "🧙", lambda: [P(1.35), F("highpass", 200), Drive(1.8)]),
        ("Хор", "Несколько голосов", "🎶", lambda: [
            Layers([([], 0.6), ([P(1.06)], 0.5), ([P(0.94)], 0.5), ([P(1.12)], 0.25)]), Reverb(1.0, 0.25)]),
        ("Вентилятор", "Голос через лопасти", "🌀", lambda: [Tremolo(32, 0.8), Gain(1.2)]),
        ("Старое радио", "Треск и шум", "📼", lambda: [
            F("highpass", 500, 3), F("lowpass", 2400, 3), Drive(3), Crush(4, 7),
            Noise(0.02, 0.0), Noise(0.08, 0.0008), Gain(1.2)]),
        ("Эльф", "Лёгкий, звонкий", "🧝", lambda: [
            Layers([([P(1.18)], 0.8), ([P(1.5)], 0.18)]), F("highpass", 220), Reverb(1.2, 0.3)]),
    ]


VOICES = _voices()


class Engine:
    """Звуковой поток: микрофон -> цепочка эффектов -> выход."""
    def __init__(self):
        self.chain = []
        self.fine = None            # дополнительный сдвиг тона (полутоны)
        self.fine_fx = Pitch(1.0)
        self.gain = 1.0
        self.bypass = False
        self.level = 0.0
        self.stream = None
        self.lock = threading.Lock()

    def set_voice(self, idx):
        chain = VOICES[idx][3]()
        with self.lock:
            self.chain = chain

    def set_fine(self, semitones):
        self.fine_fx.set_ratio(2 ** (semitones / 12))

    def _cb(self, indata, outdata, frames, time_info, status):
        x = indata[:, 0].astype(np.float32) * self.gain
        self.level = max(float(np.max(np.abs(x))) if len(x) else 0.0, self.level * 0.85)
        if not self.bypass:
            with self.lock:
                chain = self.chain
            try:
                for fx in chain:
                    x = fx.process(x)
                x = self.fine_fx.process(x)
            except Exception:
                pass
        x = np.tanh(x * 0.9) / 0.9 if np.max(np.abs(x)) > 1.0 else x   # мягкий лимитер
        outdata[:, 0] = np.clip(x, -1, 1)
        if outdata.shape[1] > 1:
            outdata[:, 1:] = outdata[:, :1]

    def start(self, dev_in, dev_out):
        import sounddevice as sd
        ch_out = 2 if sd.query_devices(dev_out)["max_output_channels"] >= 2 else 1
        extra = None
        try:
            api = sd.query_hostapis(sd.query_devices(dev_out)["hostapi"])["name"]
            if "WASAPI" in api:
                extra = (sd.WasapiSettings(auto_convert=True), sd.WasapiSettings(auto_convert=True))
        except Exception:
            pass
        self.stream = sd.Stream(samplerate=SR, blocksize=BLOCK, device=(dev_in, dev_out),
                                channels=(1, ch_out), dtype="float32", latency="low",
                                callback=self._cb, extra_settings=extra)
        self.stream.start()

    def stop(self):
        if self.stream:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            self.stream = None


def list_devices():
    """Списки устройств только одного API (WASAPI, иначе MME), чтобы вход и выход работали вместе."""
    import sounddevice as sd
    apis = sd.query_hostapis()
    pref = next((i for i, a in enumerate(apis) if "WASAPI" in a["name"]), None)
    if pref is None:
        pref = sd.default.hostapi if isinstance(sd.default.hostapi, int) else 0
    ins, outs = [], []
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] != pref:
            continue
        if d["max_input_channels"] > 0:
            ins.append((i, d["name"]))
        if d["max_output_channels"] > 0:
            outs.append((i, d["name"]))
    return ins, outs


def load_cfg():
    try:
        with open(CFG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_cfg(c):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CFG_FILE, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False)
    except Exception:
        pass


# ═════════════════════════════ интерфейс ═════════════════════════════
def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


FAV_CHIP = "★ Избранное"
CATEGORIES = {
    "Люди": ["Без эффекта", "Мужской", "Женский", "Ребёнок", "Старик"],
    "Фэнтези": ["Демон", "Великан", "Орк", "Монстр", "Гном", "Эльф", "Бурундук", "Инопланетянин"],
    "Техно": ["Робот", "Киборг", "Рация", "Телефон", "Мегафон", "Старое радио"],
    "Атмосфера": ["Водолаз", "Призрак", "Пещера", "Космос", "Вентилятор", "Хор"],
}
CAT_OF = {n: c for c, names in CATEGORIES.items() for n in names}
CHIPS = ["Все", FAV_CHIP] + list(CATEGORIES)

HELP_TEXT = (
    "КАК СЛЫШАТЬ ГОЛОС В DISCORD / ИГРАХ / OBS\n\n"
    "1.  Установите бесплатный VB-Cable (vb-audio.com/Cable) и перезагрузите ПК.\n"
    "2.  Здесь: «Микрофон» — ваш настоящий микрофон, «Выход» — CABLE Input.\n"
    "3.  В Discord / игре / OBS: микрофон = CABLE Output.\n"
    "4.  Чтобы слышать себя, выберите выходом свои наушники.\n"
    "     Только в наушниках — иначе будет эхо.\n\n"
    "ГОРЯЧИЕ КЛАВИШИ\n\n"
    "Пробел — запустить / остановить\n"
    "← ↑ ↓ →  — выбрать голос\n"
    "B — эффект вкл / выкл\n"
    "Ctrl+F — поиск,  Esc — очистить поиск\n"
    "Двойной клик по ползунку тона — сброс"
)


def run_ui():
    import tkinter as tk
    from functools import lru_cache
    import customtkinter as ctk
    ctk.set_appearance_mode("dark")
    th = DARK
    acc = ACCENT
    acc_h = mix(acc, "#000000", 0.18)
    dark_txt = "#0b0d10"
    R = 12

    @lru_cache(maxsize=None)
    def F(s, b=False):
        return ctk.CTkFont(family="Segoe UI", size=s, weight="bold" if b else "normal")

    @lru_cache(maxsize=None)
    def EMO(s):
        return ctk.CTkFont(family="Segoe UI Emoji", size=s)

    err = ""
    try:
        ins, outs = list_devices()
    except Exception as e:
        ins, outs, err = [], [], str(e)
    dev = {"ins": ins, "outs": outs}

    eng = Engine()
    cfg = load_cfg()
    favs = set(cfg.get("favs", []))

    # ── окно ──
    app = ctk.CTk()
    app.title(APP)
    app.configure(fg_color=th["bg"])
    W, H = 1080, 760
    sx, sy = app.winfo_screenwidth(), app.winfo_screenheight()
    H = min(H, sy - 90)
    app.geometry("%dx%d+%d+%d" % (W, H, max(0, (sx - W) // 2), max(0, (sy - H) // 3)))
    app.minsize(920, 660)
    app.grid_columnconfigure(1, weight=1)
    app.grid_rowconfigure(0, weight=1)

    state = {"on": False, "sel": 0, "hover": None, "cat": "Все", "cols": 0, "w": 0,
             "vis": [], "m": 0.0, "mc": None, "quiet": 0, "err": False}
    cards = []
    jobs = {}

    def debounce(key, ms, fn):
        if jobs.get(key):
            try:
                app.after_cancel(jobs[key])
            except Exception:
                pass
        jobs[key] = app.after(ms, fn)

    # ═══════════ левая панель ═══════════
    side = ctk.CTkFrame(app, fg_color=th["side"], corner_radius=0, width=324)
    side.grid(row=0, column=0, sticky="nsew")
    side.grid_propagate(False)
    side.pack_propagate(False)

    logo = ctk.CTkFrame(side, fg_color="transparent")
    logo.pack(side="top", fill="x", padx=20, pady=(20, 14))
    lt = ctk.CTkFrame(logo, fg_color="transparent")
    lt.pack(side="left")
    ctk.CTkLabel(lt, text="WEXXYY", font=F(24, True), text_color=acc).pack(anchor="w")
    ctk.CTkLabel(lt, text="VOICE CHANGER", font=F(10, True), text_color=th["muted"]).pack(anchor="w")

    help_win = {"w": None}

    def show_help():
        w = help_win["w"]
        if w is not None and w.winfo_exists():
            w.lift(); w.focus()
            return
        w = ctk.CTkToplevel(app)
        help_win["w"] = w
        w.title("Помощь")
        w.configure(fg_color=th["bg"])
        w.geometry("520x470")
        w.resizable(False, False)
        w.transient(app)
        ctk.CTkLabel(w, text=HELP_TEXT, font=F(12), text_color=th["text"], justify="left",
                     anchor="nw", wraplength=470).pack(fill="both", expand=True, padx=24, pady=(22, 10))
        ctk.CTkButton(w, text="Понятно", command=w.destroy, fg_color=acc, hover_color=acc_h, text_color=dark_txt,
                      corner_radius=R, height=38, font=F(12, True)).pack(padx=24, pady=(0, 20), fill="x")
        w.after(120, w.lift)

    ctk.CTkButton(logo, text="?", width=32, height=32, corner_radius=16, font=F(14, True),
                  fg_color=th["card2"], hover_color=th["line"], text_color=th["muted"],
                  command=show_help).pack(side="right")

    # нижняя часть закреплена внизу — кнопка запуска всегда на виду
    foot = ctk.CTkFrame(side, fg_color="transparent")
    foot.pack(side="bottom", fill="x", padx=16, pady=(0, 16))
    body = ctk.CTkFrame(side, fg_color="transparent")
    body.pack(side="top", fill="both", expand=True)

    def section(title):
        box = ctk.CTkFrame(body, fg_color=th["card"], corner_radius=R, border_width=1, border_color=th["line"])
        box.pack(fill="x", padx=16, pady=(0, 10))
        head = ctk.CTkFrame(box, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(10, 4))
        ctk.CTkLabel(head, text=title, font=F(10, True), text_color=th["muted"]).pack(side="left")
        return box, head

    # ── устройства ──
    maps = {"in": {}, "out": {}}

    def shorten(n, k=36):
        return n if len(n) <= k else n[:k - 1] + "…"

    def build_names(devs, key):
        m = {}
        for _, n in devs:
            d = shorten(n)
            while d in m:
                d += " "
            m[d] = n
        maps[key] = m
        return list(m) or ["— нет устройств —"]

    def default_disp(key, saved, hint=None):
        for d, n in maps[key].items():
            if n == saved:
                return d
        if hint:
            for d, n in maps[key].items():
                if hint.lower() in n.lower():
                    return d
        return next(iter(maps[key]), "— нет устройств —")

    def real(key, var):
        return maps[key].get(var.get(), "")

    dev_box, dev_head = section("УСТРОЙСТВА")

    def small_label(parent, text):
        ctk.CTkLabel(parent, text=text, font=F(11), text_color=th["text"], anchor="w").pack(fill="x", padx=14, pady=(2, 3))

    def make_menu(values, var, cmd):
        m = ctk.CTkOptionMenu(dev_box, values=values, variable=var, command=cmd, fg_color=th["card2"],
                              button_color=th["line"], button_hover_color=th["muted"],
                              dropdown_fg_color=th["card"], dropdown_hover_color=th["card2"],
                              dropdown_text_color=th["text"], text_color=th["text"], corner_radius=8,
                              height=34, font=F(11), dropdown_font=F(11), dynamic_resizing=False, anchor="w")
        m.pack(fill="x", padx=14, pady=(0, 8))
        return m

    small_label(dev_box, "🎙  Микрофон (вход)")
    in_names = build_names(dev["ins"], "in")
    in_var = ctk.StringVar(value=default_disp("in", cfg.get("in")))
    out_names = build_names(dev["outs"], "out")
    out_var = ctk.StringVar(value=default_disp("out", cfg.get("out"), "CABLE Input"))

    # ── функции, которые нужны меню (определены ниже) ──
    def on_device(_=None):
        update_out_hint()
        save_soon()
        if state["on"]:
            eng.stop()
            if begin():
                ui_running()
            else:
                state["on"] = False
                ui_stopped(keep_status=True)

    in_menu = make_menu(in_names, in_var, on_device)
    small_label(dev_box, "🔊  Выход (для Discord — CABLE Input)")
    out_menu = make_menu(out_names, out_var, on_device)
    out_hint = ctk.CTkLabel(dev_box, text="", font=F(10), anchor="w", justify="left", wraplength=262)
    out_hint.pack(fill="x", padx=14, pady=(0, 10))

    def update_out_hint():
        n = real("out", out_var).lower()
        if "cable" in n:
            out_hint.configure(text="✓ Discord/OBS услышат голос: там микрофон = CABLE Output", text_color=th["ok"])
        else:
            out_hint.configure(text="Для Discord выберите CABLE Input (см. «?»)", text_color=th["muted"])

    def refresh_devices():
        if state["on"]:
            set_status("Остановите, чтобы обновить список", "warn")
            return
        cur_in, cur_out = real("in", in_var), real("out", out_var)
        try:
            import sounddevice as sd
            sd._terminate(); sd._initialize()
        except Exception:
            pass
        try:
            dev["ins"], dev["outs"] = list_devices()
        except Exception as e:
            set_status("Ошибка аудио: %s" % str(e)[:60], "bad")
            return
        in_menu.configure(values=build_names(dev["ins"], "in"))
        out_menu.configure(values=build_names(dev["outs"], "out"))
        in_var.set(default_disp("in", cur_in))
        out_var.set(default_disp("out", cur_out, "CABLE Input"))
        update_out_hint()
        set_status("Список устройств обновлён", "muted")

    ctk.CTkButton(dev_head, text="⟳  Обновить", width=84, height=22, corner_radius=11, font=F(10, True),
                  fg_color=th["card2"], hover_color=th["line"], text_color=th["muted"],
                  command=refresh_devices).pack(side="right")

    # ── звук ──
    snd_box, _ = section("ЗВУК")

    g_row = ctk.CTkFrame(snd_box, fg_color="transparent")
    g_row.pack(fill="x", padx=14)
    ctk.CTkLabel(g_row, text="Громкость микрофона", font=F(11), text_color=th["text"]).pack(side="left")
    gain_val = ctk.CTkLabel(g_row, text="100%", font=F(11, True), text_color=acc)
    gain_val.pack(side="right")
    gain_sl = ctk.CTkSlider(snd_box, from_=0.2, to=3.0, number_of_steps=56, progress_color=acc, button_color=acc,
                            button_hover_color=acc_h, fg_color=th["line"])
    gain_sl.set(cfg.get("gain", 1.0))
    gain_sl.pack(fill="x", padx=14, pady=(4, 10))

    f_row = ctk.CTkFrame(snd_box, fg_color="transparent")
    f_row.pack(fill="x", padx=14)
    ctk.CTkLabel(f_row, text="Тон (дополнительно)", font=F(11), text_color=th["text"]).pack(side="left")
    fine_val = ctk.CTkLabel(f_row, text="0", font=F(11, True), text_color=acc)
    fine_val.pack(side="right")
    fine_sl = ctk.CTkSlider(snd_box, from_=-12, to=12, number_of_steps=48, progress_color=acc, button_color=acc,
                            button_hover_color=acc_h, fg_color=th["line"])
    fine_sl.set(cfg.get("fine", 0))
    fine_sl.pack(fill="x", padx=14, pady=(4, 12))

    def on_gain(v):
        eng.gain = float(v)
        gain_val.configure(text="%d%%" % round(float(v) * 100))
        save_soon()

    def on_fine(v):
        v = round(float(v) * 2) / 2
        eng.set_fine(v)
        fine_val.configure(text="0" if v == 0 else "%+g пт" % v)
        save_soon()

    def reset_fine(_=None):
        fine_sl.set(0)
        on_fine(0)

    gain_sl.configure(command=on_gain)
    fine_sl.configure(command=on_fine)
    fine_sl.bind("<Double-Button-1>", reset_fine)
    on_gain(gain_sl.get()); on_fine(fine_sl.get())

    # ── уровень ──
    lvl_box, _ = section("УРОВЕНЬ СИГНАЛА")
    meter = ctk.CTkProgressBar(lvl_box, progress_color=acc, fg_color=th["line"], height=10, corner_radius=5)
    meter.set(0)
    meter.pack(fill="x", padx=14, pady=(2, 14))

    # ── низ: статус, запуск, эффект ──
    st_row = ctk.CTkFrame(foot, fg_color="transparent")
    st_row.pack(fill="x", pady=(0, 8))
    dot = ctk.CTkLabel(st_row, text="●", font=F(12), text_color=th["muted"], width=16)
    dot.pack(side="left", anchor="n", pady=(1, 0))
    status = ctk.CTkLabel(st_row, text="Остановлено", font=F(12, True), text_color=th["muted"], anchor="w",
                          justify="left", wraplength=262)
    status.pack(side="left", fill="x", expand=True, padx=(4, 0))

    def set_status(text, kind="muted"):
        col = {"muted": th["muted"], "ok": th["ok"], "bad": th["bad"], "warn": th["warn"]}[kind]
        state["err"] = kind == "bad"
        dot.configure(text_color=col)
        status.configure(text=text, text_color=col)

    def begin():
        di = next((i for i, n in dev["ins"] if n == real("in", in_var)), None)
        do = next((i for i, n in dev["outs"] if n == real("out", out_var)), None)
        if di is None or do is None:
            set_status("Выберите микрофон и выход", "bad")
            return False
        try:
            eng.start(di, do)
        except Exception as e:
            eng.stop()
            set_status("Ошибка: %s" % str(e)[:80], "bad")
            return False
        return True

    def voice_name():
        return VOICES[state["sel"]][0]

    def ui_running():
        btn_main.configure(text="■   ОСТАНОВИТЬ", fg_color=th["bad"], hover_color=mix(th["bad"], "#000000", 0.18),
                           text_color="#ffffff")
        state["quiet"] = 0
        set_status("Работает · %s" % voice_name(), "ok")

    def ui_stopped(keep_status=False):
        btn_main.configure(text="▶   ЗАПУСТИТЬ", fg_color=acc, hover_color=acc_h, text_color=dark_txt)
        if not keep_status:
            set_status("Остановлено", "muted")

    def start_stop():
        if state["on"]:
            eng.stop()
            state["on"] = False
            ui_stopped()
            return
        if begin():
            state["on"] = True
            ui_running()
            save_cfg(snapshot())

    btn_main = ctk.CTkButton(foot, text="▶   ЗАПУСТИТЬ", command=start_stop, fg_color=acc, hover_color=acc_h,
                             text_color=dark_txt, corner_radius=R, height=50, font=F(14, True))
    btn_main.pack(fill="x")

    fx_on = ctk.BooleanVar(value=True)

    def on_bypass():
        eng.bypass = not fx_on.get()
        fx_switch.configure(text="Эффект включён" if fx_on.get() else "Эффект выключен — чистый голос")

    fx_switch = ctk.CTkSwitch(foot, text="Эффект включён", variable=fx_on, command=on_bypass, font=F(12),
                              text_color=th["text"], progress_color=acc, fg_color=th["line"],
                              button_color="#ffffff", button_hover_color="#dddddd")
    fx_switch.pack(anchor="w", pady=(12, 0), padx=4)

    # ═══════════ правая часть ═══════════
    main = ctk.CTkFrame(app, fg_color="transparent")
    main.grid(row=0, column=1, sticky="nsew", padx=(8, 20), pady=(18, 12))
    main.grid_columnconfigure(0, weight=1)
    main.grid_rowconfigure(2, weight=1)

    head = ctk.CTkFrame(main, fg_color="transparent")
    head.grid(row=0, column=0, sticky="ew")
    head.grid_columnconfigure(0, weight=1)
    ht = ctk.CTkFrame(head, fg_color="transparent")
    ht.grid(row=0, column=0, sticky="w")
    ctk.CTkLabel(ht, text="Голоса", font=F(24, True), text_color=th["text"]).pack(anchor="w")
    cur_lbl = ctk.CTkLabel(ht, text="", font=F(12), text_color=acc, anchor="w")
    cur_lbl.pack(anchor="w", pady=(0, 0))

    search = ctk.CTkEntry(head, width=240, height=36, corner_radius=18, border_width=1, border_color=th["line"],
                          fg_color=th["card"], text_color=th["text"], placeholder_text="🔍  Поиск голоса…",
                          placeholder_text_color=th["muted"], font=F(12))
    search.grid(row=0, column=1, sticky="e")

    chip_row = ctk.CTkFrame(main, fg_color="transparent")
    chip_row.grid(row=1, column=0, sticky="w", pady=(12, 8))
    chips = {}

    def style_chips():
        for k, b in chips.items():
            on = state["cat"] == k
            b.configure(fg_color=acc if on else th["card"], hover_color=acc_h if on else th["card2"],
                        text_color=dark_txt if on else th["muted"], border_color=acc if on else th["line"])

    def set_cat(k):
        state["cat"] = k
        style_chips()
        relayout(True)
        scroll_top()

    for k in CHIPS:
        b = ctk.CTkButton(chip_row, text=k, height=30, corner_radius=15, border_width=1, font=F(11, True),
                          width=len(k) * 8 + 26, fg_color=th["card"], command=lambda k=k: set_cat(k))
        b.pack(side="left", padx=(0, 6))
        chips[k] = b
    style_chips()

    scroll = ctk.CTkScrollableFrame(main, fg_color="transparent", scrollbar_button_color=th["line"],
                                    scrollbar_button_hover_color=th["muted"])
    scroll.grid(row=2, column=0, sticky="nsew")
    empty = ctk.CTkLabel(scroll, text="", font=F(13), text_color=th["muted"])

    ctk.CTkLabel(main, text="Пробел — старт/стоп   ·   ← ↑ ↓ →  — голос   ·   B — эффект   ·   Ctrl+F — поиск   ·   ☆ — в избранное",
                 font=F(10), text_color=th["muted"]).grid(row=3, column=0, sticky="w", pady=(8, 0))

    def scroll_top():
        try:
            scroll._parent_canvas.yview_moveto(0)
        except Exception:
            pass

    # ── карточки ──
    def paint(i):
        c = cards[i]
        on, hv = state["sel"] == i, state["hover"] == i
        bg = mix(th["card"], acc, 0.14) if on else (th["card2"] if hv else th["card"])
        bd = acc if on else (mix(th["line"], th["muted"], 0.5) if hv else th["line"])
        ic = mix(th["card2"], acc, 0.3) if on else (th["line"] if hv else th["card2"])
        c["frame"].configure(fg_color=bg, border_color=bd)
        c["icon"].configure(fg_color=ic)
        c["name"].configure(text_color=acc if on else th["text"])
        c["star"].configure(text="★" if VOICES[i][0] in favs else "☆",
                            text_color=th["warn"] if VOICES[i][0] in favs else th["muted"])

    def set_cur_label():
        n, d, e, _ = VOICES[state["sel"]]
        cur_lbl.configure(text="%s  %s  —  %s" % (e, n, d))

    def select(i):
        old = state["sel"]
        state["sel"] = i
        eng.set_voice(i)
        paint(old); paint(i)
        set_cur_label()
        if state["on"] and not state["err"]:
            set_status("Работает · %s" % voice_name(), "ok")
        save_soon()

    def hover(i, on):
        prev = state["hover"]
        state["hover"] = i if on else (None if prev == i else prev)
        if prev is not None and prev != state["hover"]:
            paint(prev)
        paint(i)

    def leave(i):
        try:
            x, y = app.winfo_pointerxy()
            f = cards[i]["frame"]
            inside = (f.winfo_rootx() <= x < f.winfo_rootx() + f.winfo_width() and
                      f.winfo_rooty() <= y < f.winfo_rooty() + f.winfo_height())
        except Exception:
            inside = False
        if not inside:
            hover(i, False)

    def toggle_fav(i):
        n = VOICES[i][0]
        favs.discard(n) if n in favs else favs.add(n)
        paint(i)
        save_soon()
        if state["cat"] == FAV_CHIP:
            relayout(True)

    for i, (name, desc, emo, _f) in enumerate(VOICES):
        fr = ctk.CTkFrame(scroll, fg_color=th["card"], corner_radius=R, border_width=1, border_color=th["line"], height=88)
        fr.grid_propagate(False)
        icon = ctk.CTkLabel(fr, text=emo, font=EMO(24), width=44, height=44, fg_color=th["card2"], corner_radius=12)
        icon.place(x=14, rely=0.5, anchor="w")
        t1 = ctk.CTkLabel(fr, text=name, font=F(13, True), text_color=th["text"], anchor="w")
        t1.place(x=70, y=17)
        t2 = ctk.CTkLabel(fr, text=desc, font=F(10), text_color=th["muted"], anchor="w", justify="left", wraplength=130)
        t2.place(x=70, y=42)
        star = ctk.CTkLabel(fr, text="☆", font=F(17), text_color=th["muted"], width=26)
        star.place(relx=1.0, x=-8, y=6, anchor="ne")
        for w in (fr, icon, t1, t2):
            w.bind("<Button-1>", lambda e, k=i: select(k))
            w.bind("<Enter>", lambda e, k=i: hover(k, True))
            w.bind("<Leave>", lambda e, k=i: leave(k))
            try:
                w.configure(cursor="hand2")
            except Exception:
                pass
        star.bind("<Button-1>", lambda e, k=i: toggle_fav(k))
        try:
            star.configure(cursor="hand2")
        except Exception:
            pass
        cards.append({"frame": fr, "icon": icon, "name": t1, "desc": t2, "star": star})

    def visible_indices():
        q = search.get().strip().lower()
        cat = state["cat"]
        res = []
        for i, (name, desc, _e, _f) in enumerate(VOICES):
            if cat == FAV_CHIP and name not in favs:
                continue
            if cat in CATEGORIES and CAT_OF.get(name) != cat:
                continue
            if q and q not in name.lower() and q not in desc.lower():
                continue
            res.append(i)
        return res

    def relayout(force=False):
        w = max(320, scroll.winfo_width() - 8)
        cols = max(1, min(4, w // 230))
        if not force and cols == state["cols"] and abs(w - state["w"]) < 40:
            return
        state["cols"], state["w"] = cols, w
        wrap = max(90, w // cols - 10 - 70 - 16)
        for c in range(5):
            scroll.grid_columnconfigure(c, weight=1 if c < cols else 0, uniform="v")
        vis = visible_indices()
        state["vis"] = vis
        for c in cards:
            c["frame"].grid_forget()
        for n, i in enumerate(vis):
            cards[i]["desc"].configure(wraplength=wrap)
            cards[i]["frame"].grid(row=n // cols, column=n % cols, padx=5, pady=5, sticky="nsew")
        if vis:
            empty.grid_forget()
        else:
            only_fav = state["cat"] == FAV_CHIP and not favs and not search.get().strip()
            empty.configure(text="В избранном пока пусто — нажмите ☆ на карточке голоса" if only_fav
                            else "Ничего не найдено")
            empty.grid(row=0, column=0, columnspan=cols, pady=50)

    scroll.bind("<Configure>", lambda e: debounce("cfg", 80, relayout), add="+")

    def on_search(_=None):
        debounce("search", 120, lambda: (relayout(True), scroll_top()))

    search.bind("<KeyRelease>", on_search)

    def ensure_visible(i):
        try:
            c = cards[i]["frame"]
            canvas = scroll._parent_canvas
            total = max(1, scroll.winfo_height())
            top, bot = c.winfo_y(), c.winfo_y() + c.winfo_height()
            y0, vh = canvas.canvasy(0), canvas.winfo_height()
            if top < y0:
                canvas.yview_moveto(max(0.0, (top - 8) / total))
            elif bot > y0 + vh:
                canvas.yview_moveto(min(1.0, (bot - vh + 8) / total))
        except Exception:
            pass

    # ── клавиатура ──
    def typing():
        try:
            return isinstance(app.focus_get(), tk.Entry)
        except Exception:
            return False

    def k_space(_):
        if typing():
            return
        start_stop()
        return "break"

    def k_bypass(_):
        if typing():
            return
        fx_on.set(not fx_on.get())
        on_bypass()

    def k_move(delta_fn):
        def handler(_):
            if typing():
                return
            vis = state["vis"]
            if not vis:
                return
            cur = vis.index(state["sel"]) if state["sel"] in vis else -1
            nxt = max(0, min(len(vis) - 1, delta_fn(cur)))
            select(vis[nxt])
            ensure_visible(vis[nxt])
            return "break"
        return handler

    def k_search(_):
        search.focus()
        return "break"

    def k_escape(_):
        if search.get():
            search.delete(0, "end")
            relayout(True)
        app.focus()

    def bind_key(seq, fn):
        try:
            app.bind(seq, fn)
        except Exception:
            pass

    bind_key("<space>", k_space)
    for s in ("<Key-b>", "<Key-B>", "<Key-Cyrillic_i>", "<Key-Cyrillic_I>"):
        bind_key(s, k_bypass)
    bind_key("<Left>", k_move(lambda c: c - 1))
    bind_key("<Right>", k_move(lambda c: c + 1))
    bind_key("<Up>", k_move(lambda c: c - state["cols"]))
    bind_key("<Down>", k_move(lambda c: c + state["cols"] if c >= 0 else 0))
    for s in ("<Control-f>", "<Control-F>", "<Control-Key-Cyrillic_a>"):
        bind_key(s, k_search)
    bind_key("<Escape>", k_escape)

    # ── сохранение ──
    def snapshot():
        return {"in": real("in", in_var), "out": real("out", out_var), "gain": gain_sl.get(),
                "fine": fine_sl.get(), "voice": state["sel"], "voice_name": voice_name(), "favs": sorted(favs)}

    def save_soon():
        debounce("save", 500, lambda: save_cfg(snapshot()))

    # ── старт ──
    start_sel = 0
    if cfg.get("voice_name") in [v[0] for v in VOICES]:
        start_sel = [v[0] for v in VOICES].index(cfg["voice_name"])
    else:
        start_sel = min(int(cfg.get("voice", 0) or 0), len(VOICES) - 1)
    state["sel"] = start_sel
    for i in range(len(cards)):
        paint(i)
    eng.set_voice(start_sel)
    set_cur_label()
    update_out_hint()
    app.after(60, lambda: relayout(True))
    if err:
        set_status("Ошибка аудио: %s" % err[:70], "bad")
    elif not dev["ins"] or not dev["outs"]:
        set_status("Аудиоустройства не найдены", "warn")

    def tick():
        raw = min(1.0, eng.level * 1.5) if state["on"] else 0.0
        state["m"] = max(raw, state["m"] * 0.82)
        m = state["m"]
        meter.set(m)
        col = acc if m < 0.65 else (th["warn"] if m < 0.88 else th["bad"])
        if col != state["mc"]:
            state["mc"] = col
            meter.configure(progress_color=col)
        if state["on"] and not state["err"]:
            state["quiet"] = state["quiet"] + 1 if eng.level < 0.002 else 0
            if state["quiet"] == 150:
                set_status("Работает · нет сигнала с микрофона", "warn")
            elif state["quiet"] == 0 and status.cget("text").endswith("нет сигнала с микрофона"):
                set_status("Работает · %s" % voice_name(), "ok")
        app.after(40, tick)

    def close():
        eng.stop()
        save_cfg(snapshot())
        app.destroy()

    app.protocol("WM_DELETE_WINDOW", close)
    tick()
    app.mainloop()


if __name__ == "__main__":
    run_ui()
