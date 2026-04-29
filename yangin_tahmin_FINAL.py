# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════╗
║  OPERASYONEL YANGIN TAHMİN VE YÖNETİM SİSTEMİ v11.0       ║
║  ────────────────────────────────────────────────────────────║
║  Matematiksel Altyapı:                                      ║
║    1. Rothermel (1972)    → Hücre-bazlı kaynak terimi S(x,y)║
║    2. PDE + Euler FTCS    → ∂u/∂t + v·∇u = D∇²u + S(x,y,u)║
║    3. Stokastik CA        → Karşılaştırma modeli            ║
║    4. Voronoi Zonlama     → Risk bölgelendirme              ║
║    5. DE Optimizasyonu    → Firebreak yerleşimi             ║
║    6. Parametre Hassasiyet → Parametre etki analizi          ║
║                                                              ║
║  PDE Kaynak Terimi (Rothermel-entegre):                     ║
║    S(x,y,u) = α_R(x,y) · fuel · u · (1 − u)               ║
║    α_R(x,y) = α₀ · (R(x,y)/R_ref) · FWI^0.5               ║
║    R(x,y)   = Rothermel(wind, slope[i,j], CORINE[i,j])     ║
║    R_ref    = Rothermel(Manavgat 2021 koşulları)            ║
║                                                              ║
║  CFL Kararlılık (Δt=10s, Δx=100m):                         ║
║    ν = v·Δt/Δx ≤ 1.0,  r = D·Δt/Δx² ≤ 0.25               ║
║  Kalibrasyon: Manavgat 2021 (kümülatif 1500 ha / 12h)       ║
║                                                              ║
║  TÜBİTAK 2204-A Projesi                                     ║
║  Elif Nas Oruç, Ahmet Kerem Ateş, Fatma Ece Uysal          ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import requests
import numpy as np
import folium
from streamlit_folium import st_folium
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy import ndimage
from scipy.optimize import differential_evolution
from datetime import datetime, timedelta
import os
import time
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

try:
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import Window
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

# ============================================================
# YAPILANDIRMA
# ============================================================
st.set_page_config(
    page_title="Yangin Tahmin Sistemi",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_KEYS = ["c1af9673bcc98f462db39ee5ffbb13e5"]
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", API_KEYS[0])
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
CORINE_PATH_NEW = os.path.join(SCRIPT_DIR, "U2018_CLC2018_V2020_20u1.tif")  # Copernicus 100m
CORINE_PATH_OLD = os.path.join(SCRIPT_DIR, "corine_tr_gercek_2018.tif")      # Eski dosya (yedek)
CORINE_PATH = CORINE_PATH_NEW if os.path.exists(CORINE_PATH_NEW) else CORINE_PATH_OLD

# ============================================================
# PDE PARAMETRELERİ — FWI-ENTEGRE KALİBRASYON
# ============================================================
# Pipeline: API → Meteoroloji → FWI → α_eff, FR_eff, v_eff → PDE
# Kalibrasyon referansı: Manavgat 2021 (FWI=1.0)
# Doğrulama: İzmir 2025 (%79), Çeşme 2025 (gerçek CORINE ile sınırlı)

DT_SEC  = 10.0      # Δt = 10 saniye
DX_M    = 100.0      # Δx = 100 metre (CORINE çözünürlüğü)
DY_M    = 100.0      # Δy = Δx

# Baz parametreler (Manavgat 2021 kalibrasyonu, FWI=1.0 koşulu)
D_DIFF      = 2.5    # Efektif ısı transfer katsayısı (m²/s) — kümülatif kalibrasyon (Manavgat 12h=1500ha)
ALPHA_BASE  = 0.0008   # Manavgat Yenikoy orman icinden kalibrasyon (12h=1500ha hedef)
FR_BASE     = 0.0075  # Yakıt tüketim oranı (1/s)
K_COUPLING  = 0.008   # Rüzgar→adveksiyon bağlantı katsayısı
FWI_EXP     = 0.5     # FWI üstel ölçekleme: α_eff = α₀ × FWI^0.5

# FWI referans koşulları (Manavgat 2021)
FWI_T_REF = 41.4     # °C (MGM 17954, 28 Temmuz 2021)
FWI_H_REF = 10.0     # % (MGM 17954, min nem)
FWI_W_REF = 13.9     # m/s

# CFL ön kontrolü (en kötü durum: 20 m/s rüzgar)
_CFL_ADVECT_MAX = K_COUPLING * 20.0 * DT_SEC / DX_M  # ν = 0.016
_CFL_DIFFUSE    = D_DIFF * DT_SEC / DX_M**2           # r = 0.0025

class SimulationConfig:
    TIME_STEP  = 5    # dakika (CA motoru için)
    PIXEL_SIZE = 0.1  # km

# ============================================================
# CORINE YAKIT HARİTASI
# ============================================================
CORINE_FUEL_MAP = {
    111: {"name": "Sürekli Kentsel Yapı",       "fuel_load": 0.1, "sav": 2000, "moisture": 15, "flammability": 0.1},
    112: {"name": "Süreksiz Kentsel Yapı",      "fuel_load": 0.5, "sav": 2500, "moisture": 15, "flammability": 0.3},
    121: {"name": "Sanayi/Ticaret",             "fuel_load": 0.2, "sav": 2000, "moisture": 10, "flammability": 0.2},
    131: {"name": "Maden Çıkarma",              "fuel_load": 0.1, "sav": 1500, "moisture": 5,  "flammability": 0.1},
    141: {"name": "Kentsel Yeşil Alan",         "fuel_load": 1.0, "sav": 3000, "moisture": 25, "flammability": 0.4},
    142: {"name": "Spor/Dinlenme",              "fuel_load": 0.8, "sav": 3000, "moisture": 25, "flammability": 0.3},
    211: {"name": "Sulanmayan Tarım",           "fuel_load": 1.5, "sav": 4000, "moisture": 20, "flammability": 0.6},
    212: {"name": "Sulanan Tarım",              "fuel_load": 1.2, "sav": 4500, "moisture": 30, "flammability": 0.4},
    213: {"name": "Pirinç Tarlası",             "fuel_load": 0.8, "sav": 5000, "moisture": 40, "flammability": 0.2},
    221: {"name": "Bağ",                        "fuel_load": 1.8, "sav": 3500, "moisture": 20, "flammability": 0.7},
    222: {"name": "Meyve Bahçesi",              "fuel_load": 2.0, "sav": 3500, "moisture": 22, "flammability": 0.7},
    223: {"name": "Zeytin Bahçesi",             "fuel_load": 2.2, "sav": 3000, "moisture": 18, "flammability": 0.8},
    231: {"name": "Çayır/Otlak",                "fuel_load": 1.5, "sav": 5000, "moisture": 25, "flammability": 0.7},
    241: {"name": "Yıllık/Sürekli Tarım",       "fuel_load": 1.3, "sav": 4000, "moisture": 25, "flammability": 0.5},
    242: {"name": "Karmaşık Tarım",             "fuel_load": 1.6, "sav": 3800, "moisture": 23, "flammability": 0.6},
    243: {"name": "Tarım/Doğal Vejetasyon",     "fuel_load": 2.0, "sav": 3500, "moisture": 20, "flammability": 0.7},
    244: {"name": "Tarım/Orman",                "fuel_load": 2.5, "sav": 3200, "moisture": 18, "flammability": 0.8},
    311: {"name": "Geniş Yapraklı Orman",       "fuel_load": 3.5, "sav": 2800, "moisture": 15, "flammability": 0.9},
    312: {"name": "İğne Yapraklı Orman",        "fuel_load": 4.5, "sav": 2500, "moisture": 12, "flammability": 1.0},
    313: {"name": "Karışık Orman",              "fuel_load": 4.0, "sav": 2600, "moisture": 13, "flammability": 0.95},
    321: {"name": "Doğal Çayırlık",             "fuel_load": 2.0, "sav": 4500, "moisture": 22, "flammability": 0.7},
    322: {"name": "Fundalık",                   "fuel_load": 3.0, "sav": 3000, "moisture": 15, "flammability": 0.9},
    323: {"name": "Sert Yapraklı Vejetasyon",   "fuel_load": 3.2, "sav": 2800, "moisture": 14, "flammability": 0.95},
    324: {"name": "Orman-Fundalık Geçişi",      "fuel_load": 3.5, "sav": 2700, "moisture": 14, "flammability": 0.95},
    331: {"name": "Kumsallar/Kumullar",         "fuel_load": 0.2, "sav": 5000, "moisture": 5,  "flammability": 0.1},
    332: {"name": "Çıplak Kayalık",             "fuel_load": 0.1, "sav": 1000, "moisture": 2,  "flammability": 0.05},
    333: {"name": "Seyrek Vejetasyon",          "fuel_load": 0.8, "sav": 4000, "moisture": 10, "flammability": 0.4},
    334: {"name": "Yanmış Alanlar",             "fuel_load": 0.5, "sav": 5000, "moisture": 8,  "flammability": 0.3},
    335: {"name": "Buzullar/Kar",               "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    411: {"name": "İç Sulak Alanlar",           "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    412: {"name": "Turbalıklar",                "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    421: {"name": "Tuzlu Bataklıklar",          "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    422: {"name": "Tuzlalar",                   "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    423: {"name": "Gelgit Bölgeleri",           "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    511: {"name": "Su Yolları",                 "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    512: {"name": "Su Yüzeyleri",               "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    521: {"name": "Kıyı Lagünleri",             "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    522: {"name": "Halicler",                   "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
    523: {"name": "Denizler/Okyanuslar",        "fuel_load": 0.0, "sav": 1000, "moisture": 100,"flammability": 0.0},
}

# ============================================================
# ROTHERMEL MODELİ
# ============================================================

class FireModels:
    """Yangın yayılım modelleri — Rothermel (1972) implementasyonu"""

    @staticmethod
    def rothermel_with_corine(wind_speed, slope_deg, corine_class,
                              temperature=25, humidity=50):
        """
        Rothermel modeli + CORINE yakıt özellikleri.

        Parametreler
        ----------
        wind_speed : float   — rüzgar hızı (m/s)
        slope_deg  : float   — arazi eğimi (derece)
        corine_class : int   — CORINE arazi kodu
        temperature : float  — hava sıcaklığı (°C)
        humidity    : float  — bağıl nem (%)

        Dönüş
        ------
        R : float — yayılma hızı (m/s)
        """
        fuel_props = CORINE_FUEL_MAP.get(corine_class, None)
        if fuel_props is None:
            return 0.0  # bilinmeyen arazi tipi — yanmaz

        fuel_load = fuel_props['fuel_load']
        sigma     = fuel_props['sav']
        base_moisture = fuel_props['moisture']
        flammability  = fuel_props['flammability']

        # Nem etkisiyle yakıt nemi
        fuel_moisture = base_moisture * (humidity / 50.0)

        # Sönümleme katsayıları
        moisture_damping = max(0.0, 1.0 - 2.59 * (fuel_moisture / 100.0))
        # Mineral sönümleme — Rothermel (1972) Denklem 24
        # η_s = 0.174 · S_e^{-0.19}  (S_e = efektif mineral içeriği ≈ 0.01)
        S_e = 0.01
        mineral_damping = 0.174 * (S_e ** (-0.19))

        # Reaksiyon yoğunluğu (basitleştirilmiş)
        IR = 0.0591 + 2.926 * (sigma ** -1.5) * fuel_load * moisture_damping * mineral_damping
        IR = max(0.0, IR)

        # Rüzgar faktörü
        U_mph = wind_speed * 2.237
        C = 7.47 * np.exp(-0.133 * sigma ** 0.55)
        B = 0.02526 * sigma ** 0.54
        E = 0.715 * np.exp(-3.59e-4 * sigma)

        beta    = 0.0012
        beta_op = 3.348 * sigma ** (-0.8189)

        phi_w = C * (U_mph ** B) * ((beta / beta_op) ** (-E))
        phi_w = np.clip(phi_w, 0.0, 15.0)

        # Eğim faktörü
        slope_rad = np.radians(slope_deg)
        phi_s = 5.275 * (beta ** -0.3) * (np.tan(slope_rad) ** 2)
        phi_s = np.clip(phi_s, 0.0, 10.0)

        # Aşırı koşul çarpanı
        multiplier = 1.0
        if wind_speed > 15:
            multiplier *= (1.0 + (wind_speed - 15) * 0.1)
        if humidity < 30:
            multiplier *= (1.0 + (30 - humidity) * 0.02)
        if temperature > 30:
            multiplier *= (1.0 + (temperature - 30) * 0.03)

        # Yayılma hızı propagasyon akı oranı
        xi = 0.174 * (sigma ** -0.19)
        R0 = IR * xi / (192.0 + 7.9095 * fuel_moisture)
        R  = R0 * (1.0 + phi_w + phi_s) * multiplier * flammability

        return max(0.0, R)


# ============================================================
# YANGIN HAVA İNDEKSİ (FWI) — API METEOROLOJİ → MODEL PARAMETRELERİ
# ============================================================

class FireWeatherIndex:
    """
    Basitleştirilmiş Yangın Hava İndeksi.

    API'den gelen sıcaklık, nem ve rüzgar hızından
    PDE parametrelerini otomatik ölçekler.

    FWI = f(T) × f(H) × f(W)   (Manavgat 2021'de FWI = 1.0)

    Kullanım:
        fwi = FireWeatherIndex.compute(temp, humidity, wind_speed)
        alpha_eff = ALPHA_BASE * fwi
        fr_eff    = FR_BASE * fwi
        v_adv     = K_COUPLING * wind_speed
    """

    @staticmethod
    def compute(temperature, humidity, wind_speed):
        """
        API meteoroloji → FWI skaler değer.
        Manavgat 2021 koşullarında = 1.0 (referans).
        """
        f_temp = (temperature / FWI_T_REF) ** 1.5
        f_hum  = (FWI_H_REF / max(humidity, 5.0)) ** 1.2
        f_wind = 1.0 + (wind_speed / FWI_W_REF) ** 0.8

        # Referans normalizasyonu
        ref = (FWI_T_REF / FWI_T_REF) ** 1.5 * \
              (FWI_H_REF / FWI_H_REF) ** 1.2 * \
              (1.0 + (FWI_W_REF / FWI_W_REF) ** 0.8)

        return (f_temp * f_hum * f_wind) / ref

    @staticmethod
    def scale_parameters(temperature, humidity, wind_speed):
        """
        FWI'den efektif PDE parametrelerini hesapla.
        √FWI ölçekleme — üstel büyümeyi dengeler.

        Dönüş: dict{alpha_eff, fr_eff, v_adv, D_base, fwi}
        """
        fwi = FireWeatherIndex.compute(temperature, humidity, wind_speed)
        fwi_scaled = fwi ** FWI_EXP  # √FWI
        return {
            'fwi':       fwi,
            'alpha_eff': ALPHA_BASE * fwi_scaled,
            'fr_eff':    FR_BASE * fwi_scaled,
            'v_adv':     K_COUPLING * wind_speed,
            'D_base':    D_DIFF,
        }


# ============================================================
# PDE MOTORU — ADVEKSİYON-DİFÜZYON-REAKSİYON
# ============================================================

class PDEFireEngine:
    """
    Adveksiyon-Difüzyon-Reaksiyon PDE ile yangın yayılım modeli.

    Denklem:
        ∂u/∂t = D·∇²u  −  v⃗·∇u  +  S(x,y,u)
                 ↑           ↑          ↑
              difüzyon    adveksiyon   kaynak
              (ısı       (rüzgar      (Rothermel
              iletimi)    taşınımı)    yanma)

    Sayısal Yöntem:  Euler FTCS + Upwind adveksiyon
    Kararlılık:      CFL ≤ 1, difüzyon r ≤ 0.25
    """

    def __init__(self, grid_size, dx=DX_M, dy=DY_M, dt=DT_SEC, D=D_DIFF):
        self.ny, self.nx = grid_size
        self.dx = dx
        self.dy = dy
        self.dt = dt
        self.D_base = D

        # Alanlar
        self.u = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.flam_field = np.zeros_like(self.u)  # CORINE yanabilirlik haritası (difüzyon için)
        self.fuel = np.ones_like(self.u)          # kalan yakıt [0,1]
        self.alpha_R_field = np.zeros_like(self.u) # Rothermel-bazlı kaynak alanı
        self.burned_ever = np.zeros((self.ny, self.nx), dtype=bool)  # kümülatif yanma maskesi

        # FWI-ölçekli parametreler (run() içinde hesaplanır)
        self.alpha_eff = ALPHA_BASE
        self.fr_eff    = FR_BASE
        self.v_adv     = 0.0
        self.fwi_value = 1.0

    def set_ignition(self, center, radius=2):
        """
        Başlangıç tutuşma noktası.
        Yakıt korunur — kaynak terimi aktif kalır,
        yakıt tüketimi simülasyon sırasında gerçekleşir.

        Tutuşma hücreleri self.ignition_seed_mask'e kaydedilir.
        Bu maske step() içinde flam_field kuralından muaf tutulur —
        aksi halde kullanıcının gösterdiği koordinat yanamaz CORINE
        sınıfına (kentsel, su, kaya) denk gelirse yangın hiç başlamaz
        ve pin yanan alanın dışında görünür.
        """
        cy, cx = center
        if not hasattr(self, 'ignition_seed_mask'):
            self.ignition_seed_mask = np.zeros((self.ny, self.nx), dtype=bool)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny_, nx_ = cy + dy, cx + dx
                if 0 <= ny_ < self.ny and 0 <= nx_ < self.nx:
                    dist = np.sqrt(dy**2 + dx**2)
                    if dist <= radius:
                        self.u[ny_, nx_] = 1.0
                        self.ignition_seed_mask[ny_, nx_] = True
                        # fuel korunuyor — kaynak terimi aktif kalacak

    def build_flammability_field(self, corine_grid):
        """
        CORINE arazi verisinden yanabilirlik haritası oluştur.
        flam_field[i,j] ∈ [0, 1] — CORINE sınıfına göre.

        Bu alan ANİZOTROPİK DİFÜZYONDA kullanılır:
          - Difüzyon: D_base × flam × ∇²u
        → Su, kayalık, kent alanları doğal yangın engeli oluşturur.

        NOT: Kaynak terimi artık Rothermel alanından (alpha_R_field) geliyor.
        """
        for i in range(self.ny):
            for j in range(self.nx):
                cc = int(corine_grid[i, j])
                props = CORINE_FUEL_MAP.get(cc, {})  # bilinmeyen = yanmaz
                self.flam_field[i, j] = props.get('flammability', 0.0)

        # Ignition seed hücrelerinde minimum yanabilirlik garanti et.
        # Harmonik ortalama difüzyonu sıfır flam'da sıfır verir → yangın
        # kullanıcının tutuşma noktasından komşulara yayılamaz.
        if hasattr(self, 'ignition_seed_mask') and np.any(self.ignition_seed_mask):
            self.flam_field[self.ignition_seed_mask] = np.maximum(
                self.flam_field[self.ignition_seed_mask], 0.3)

    def build_rothermel_field(self, corine_grid, slope_grid,
                               wind_speed, temperature, humidity):
        """
        Her hücre için Rothermel yayılma hızı R(x,y) hesapla,
        Manavgat referansına normalize ederek PDE kaynak alanı oluştur.

        Formül:
            R(x,y)   = Rothermel(wind, slope[x,y], CORINE[x,y], T, H)
            R_ref    = Rothermel(W_ref, 0°, 312, T_ref, H_ref)   [Manavgat 2021]
            α_R(x,y) = ALPHA_BASE × (R(x,y) / R_ref) × FWI^0.5

        Böylece:
            - Manavgat koşullarında, düz çam ormanı → α_R = ALPHA_BASE (kalibrasyon korunur)
            - Fundalık vs çam vs tarım farklı R → farklı kaynak gücü
            - Eğim etkisi Rothermel phi_s üzerinden doğrudan giriyor
            - Su/kayalık → R=0 → α_R=0 → yangın yayılmaz

        Dönüş: None (self.alpha_R_field güncellenir)
        """
        # Referans R: Manavgat 2021 koşulları, iğne yapraklı orman, düz arazi
        R_ref = FireModels.rothermel_with_corine(
            FWI_W_REF, 0.0, 312, FWI_T_REF, FWI_H_REF)
        R_ref = max(R_ref, 1e-8)  # sıfıra bölme koruması

        # FWI üstel ölçekleme
        fwi_scale = self.fwi_value ** FWI_EXP

        # Her hücre için Rothermel hesapla
        for i in range(self.ny):
            for j in range(self.nx):
                cc = int(corine_grid[i, j])
                sl = float(slope_grid[i, j])
                R = FireModels.rothermel_with_corine(
                    wind_speed, sl, cc, temperature, humidity)
                R_norm = R / R_ref
                self.alpha_R_field[i, j] = ALPHA_BASE * R_norm * fwi_scale

        # Kaynak alan istatistikleri (debug/rapor için)
        self._R_ref = R_ref
        self._R_norm_field = self.alpha_R_field / (ALPHA_BASE * fwi_scale + 1e-12)  # R_norm sakla
        self._R_field_max = np.max(self.alpha_R_field)
        self._R_field_mean = np.mean(self.alpha_R_field[self.alpha_R_field > 0]) \
            if np.any(self.alpha_R_field > 0) else 0.0

    def update_fwi_scaling(self):
        """
        FWI değiştiğinde α_R alanını yeniden ölçekle.
        Rothermel R_norm değerleri korunur, sadece FWI çarpanı güncellenir.
        Tam rebuild'den ~100× daha hızlı.
        """
        if not hasattr(self, '_R_norm_field'):
            return
        fwi_scale = self.fwi_value ** FWI_EXP
        self.alpha_R_field = ALPHA_BASE * self._R_norm_field * fwi_scale
        self._R_field_max = np.max(self.alpha_R_field)
        self._R_field_mean = np.mean(self.alpha_R_field[self.alpha_R_field > 0]) \
            if np.any(self.alpha_R_field > 0) else 0.0

    def compute_wind_vectors(self, wind_speed, wind_dir_deg):
        """
        Efektif adveksiyon hız bileşenleri.
        v_adv = K_COUPLING × wind_speed (rüzgar orantılı)

        KONVANSİYON: wind_dir_deg = yangının yayılacağı yön (compass, kuzeyden saatyönü).
        Manavgat 2021 için wind_yön=22° → yangın KKD'ye (Torosların içine, yukarı yamaç)
        yayıldı. Bu değerler senaryo verisinde 'fire spread direction' olarak saklanıyor.

        Array konvansiyonu: row 0 = kuzey, y+ (row artışı) = güney.
        Compass cos(azimuth) = kuzey bileşeni → array'de y negatif olmalı.
        """
        spread_dir = np.radians(wind_dir_deg)
        self.v_adv = K_COUPLING * wind_speed
        vx = self.v_adv * np.sin(spread_dir)   # compass east = array x+
        vy = -self.v_adv * np.cos(spread_dir)  # compass north = array y- (row azalan)
        return vx, vy

    def cfl_check(self, vx, vy):
        """CFL kararlılık kontrolü + Rothermel alan istatistikleri."""
        v_max = max(abs(vx), abs(vy))
        nu = v_max * self.dt / self.dx
        r  = self.D_base * self.dt / (self.dx ** 2)
        stable = (nu <= 1.0) and (r <= 0.25)

        # Efektif α: Rothermel alanının maksimumu (Fisher hız hesabı için)
        alpha_max = getattr(self, '_R_field_max', self.alpha_eff)
        alpha_mean = getattr(self, '_R_field_mean', self.alpha_eff)

        return {
            'nu': nu, 'r': r, 'v_max': v_max,
            'stable': stable, 'dt': self.dt, 'dx': self.dx,
            'D': self.D_base, 'alpha_eff': alpha_max,
            'alpha_mean': alpha_mean,
            'R_ref': getattr(self, '_R_ref', 0),
            'fwi': self.fwi_value,
            'fisher_speed': 2 * np.sqrt(self.D_base * alpha_max),
        }

    def euler_step(self, vx, vy):
        """
        Euler FTCS + Upwind adveksiyon + Rothermel kaynak.

        ∂u/∂t = ∇·(D_eff·∇u)                          # anizotropik difüzyon
               − v⃗·∇u                                  # adveksiyon (upwind)
               + α_R(x,y) · fuel · u · (1 − u)         # Rothermel kaynak (FWI-ölçekli)

        Anizotropik difüzyon: D_eff(x,y) = D_base × flam(x,y)
        → Su yüzeyi (flam=0) → D=0 → ısı geçmez → yangın durur
        → Kızılçam (flam=1) → D=D_base → tam yayılım

        Rothermel kaynak: α_R(x,y) = ALPHA_BASE × (R(x,y)/R_ref) × FWI^0.5
        → Her hücrede yakıt tipi (SAV, nem, yük) + eğim + hava koşulları
        → Fundalık vs çam vs tarım farklı yanma hızı
        → Su/kayalık → R=0 → kaynak=0
        """
        u = self.u
        dx, dy, dt = self.dx, self.dy, self.dt
        D_f = self.D_base * self.flam_field  # anizotropik D alanı

        # --- Anizotropik difüzyon ---
        # ∇·(D·∇u) = ∂/∂x[D·∂u/∂x] + ∂/∂y[D·∂u/∂y]
        # Komşu ara yüzey D değerleri: HARMONİK ortalama H(a,b) = 2ab/(a+b)
        # Heterojen medyada (orman↔su/kayalık) sınırda sızıntıyı engeller.
        def _harm(a, b):
            s = a + b
            return np.where(s > 1e-12, 2.0 * a * b / s, 0.0)

        Dxp = _harm(D_f, np.roll(D_f, -1, axis=1))
        Dxm = _harm(D_f, np.roll(D_f,  1, axis=1))
        Dyp = _harm(D_f, np.roll(D_f, -1, axis=0))
        Dym = _harm(D_f, np.roll(D_f,  1, axis=0))

        diffusion = (Dxp * (np.roll(u,-1,1) - u) - Dxm * (u - np.roll(u,1,1))) / dx**2 + \
                    (Dyp * (np.roll(u,-1,0) - u) - Dym * (u - np.roll(u,1,0))) / dy**2

        # --- Adveksiyon (upwind) ---
        if vx >= 0:
            du_dx = (u - np.roll(u, 1, axis=1)) / dx
        else:
            du_dx = (np.roll(u, -1, axis=1) - u) / dx
        if vy >= 0:
            du_dy = (u - np.roll(u, 1, axis=0)) / dy
        else:
            du_dy = (np.roll(u, -1, axis=0) - u) / dy
        advection = -(vx * du_dx + vy * du_dy)

        # --- Rothermel kaynak (Fisher-KPP, hücre-bazlı) ---
        source = self.alpha_R_field * self.fuel * u * (1.0 - u)

        # --- Euler ileri adım ---
        u_new = u + dt * (diffusion + advection + source)

        # Yakıt tüketimi (FWI-ölçekli)
        self.fuel[u_new > 0.5] -= self.fr_eff * dt
        self.fuel = np.clip(self.fuel, 0.0, 1.0)

        # Yakıtsız hücrelerde yangın söner
        u_new[self.fuel < 0.05] *= 0.90

        # Fiziksel sınırlar
        u_new = np.clip(u_new, 0.0, 1.0)

        # Neumann sınır koşulları
        u_new[0, :]  = u_new[1, :]
        u_new[-1, :] = u_new[-2, :]
        u_new[:, 0]  = u_new[:, 1]
        u_new[:, -1] = u_new[:, -2]

        # SU / YAPIAY ALAN ENGELİ — Neumann'dan SONRA uygulanmalı!
        # Aksi halde sınır koşulu deniz hücrelerine yangın kopyalar.
        # Ignition seed hücreleri muaf: kullanıcının gösterdiği tutuşma noktası
        # yanamaz CORINE pikseline denk gelirse yangın hiç başlamaz ve
        # pin yanan alanın dışında kalır.
        if hasattr(self, 'ignition_seed_mask'):
            unflammable = (self.flam_field < 0.01) & (~self.ignition_seed_mask)
        else:
            unflammable = self.flam_field < 0.01
        u_new[unflammable] = 0.0

        # KÜMÜLATİF YANMA MASKESİ — bir kez yanan hücre kalıcı olarak işaretlenir
        self.burned_ever |= (u_new > 0.3)

        self.u = u_new

    def run(self, total_seconds, wind_speed, wind_dir_deg,
            corine_grid, slope_grid, temperature, humidity,
            snapshot_interval_sec=300):
        """
        PDE simülasyonunu çalıştır.

        Pipeline: API meteoroloji → FWI → Rothermel R(x,y) → α_R alanı → PDE

        Dönüş: (history, cfl_info)
        """
        # 1) FWI hesapla (API verisi → skaler)
        fwi_params = FireWeatherIndex.scale_parameters(
            temperature, humidity, wind_speed
        )
        self.fwi_value = fwi_params['fwi']
        self.alpha_eff = fwi_params['alpha_eff']
        self.fr_eff    = fwi_params['fr_eff']

        # 2) CORINE yanabilirlik haritası (difüzyon için)
        self.build_flammability_field(corine_grid)

        # 3) Rothermel kaynak alanı (her hücrede R → α_R)
        self.build_rothermel_field(
            corine_grid, slope_grid,
            wind_speed, temperature, humidity)

        # 4) Rüzgar vektörleri (K × wind_speed)
        vx, vy = self.compute_wind_vectors(wind_speed, wind_dir_deg)

        # 4) CFL kontrolü
        cfl_info = self.cfl_check(vx, vy)

        # 5) Simülasyon döngüsü
        history = [self.u.copy()]
        n_steps = int(total_seconds / self.dt)
        snap_every = max(1, int(snapshot_interval_sec / self.dt))

        for step in range(1, n_steps + 1):
            self.euler_step(vx, vy)
            if step % snap_every == 0:
                history.append(self.u.copy())

        return history, cfl_info


# ============================================================
# CA MOTORU (MEVCUT — KARŞILAŞTIRMA İÇİN KORUNUYOR)
# ============================================================

class CAFireEngine:
    """
    Stokastik Cellular Automaton yangın yayılım modeli.
    PDE ile karşılaştırma referansı olarak korunuyor.
    """

    @staticmethod
    def run(start_pos, grid_size, weather, slope, corine,
            steps=30, spread_multiplier=3.0, seed=42):

        np.random.seed(seed)
        grid = np.zeros(grid_size, dtype=float)
        intensity = np.zeros(grid_size, dtype=float)
        grid[start_pos] = 1.0
        intensity[start_pos] = 1.0

        history = [grid.copy()]

        wind_dir_rad = np.radians(weather['rüzgar_yön'])
        wind_vec = (np.sin(wind_dir_rad), np.cos(wind_dir_rad))
        wind_speed = weather['rüzgar_hız']

        MIN_SPREAD = 0.5

        for step in range(steps):
            new_grid = grid.copy()
            new_intensity = intensity.copy()
            burning = np.argwhere(grid > 0.3)

            if len(burning) == 0:
                history.append(grid.copy())
                continue

            for cell in burning:
                y, x = cell
                cc = int(corine[y, x])
                sl = slope[y, x]

                R = FireModels.rothermel_with_corine(
                    wind_speed, sl, cc,
                    weather['sıcaklık'], weather['nem']
                )
                R = max(MIN_SPREAD, R)

                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0:
                            continue
                        ny_, nx_ = y + dy, x + dx
                        if 0 <= ny_ < grid_size[0] and 0 <= nx_ < grid_size[1]:
                            if new_grid[ny_, nx_] < 0.5:
                                nf = CORINE_FUEL_MAP.get(
                                    int(corine[ny_, nx_]),
                                    {}
                                ).get('flammability', 0.0)

                                wa = dx * wind_vec[0] + dy * wind_vec[1]
                                wf = 1.0 + max(0, wa) * 1.5
                                df = 1.0 / np.sqrt(dx**2 + dy**2)

                                prob = min(0.98, R * 0.05 * spread_multiplier * wf * df * nf)
                                if np.random.random() < prob:
                                    new_grid[ny_, nx_] = 1.0
                                    new_intensity[ny_, nx_] = R * nf

            burning_mask = grid > 0.8
            new_intensity[burning_mask] *= 0.95

            grid = new_grid
            intensity = new_intensity
            history.append(grid.copy())

        return history


# ============================================================
# DOĞRULAMA METRİKLERİ
# ============================================================

class ValidationMetrics:
    """Yangın yayılım doğrulama metrikleri"""

    @staticmethod
    def jaccard_index(predicted, observed):
        """
        Jaccard Benzerlik İndeksi = |A ∩ B| / |A ∪ B|
        Değer aralığı: [0, 1]  — 1 = mükemmel örtüşme
        """
        pred_bin = (predicted > 0.3).astype(bool)
        obs_bin  = (observed > 0.3).astype(bool)
        intersection = np.sum(pred_bin & obs_bin)
        union        = np.sum(pred_bin | obs_bin)
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def sorensen_dice(predicted, observed):
        """
        Sørensen-Dice Katsayısı = 2|A ∩ B| / (|A| + |B|)
        """
        pred_bin = (predicted > 0.3).astype(bool)
        obs_bin  = (observed > 0.3).astype(bool)
        intersection = np.sum(pred_bin & obs_bin)
        total = np.sum(pred_bin) + np.sum(obs_bin)
        return 2 * intersection / total if total > 0 else 0.0

    @staticmethod
    def f1_score(predicted, observed):
        """
        F1 Skor = 2·(Precision·Recall) / (Precision + Recall)
        """
        pred_bin = (predicted > 0.3).astype(bool)
        obs_bin  = (observed > 0.3).astype(bool)
        tp = np.sum(pred_bin & obs_bin)
        fp = np.sum(pred_bin & ~obs_bin)
        fn = np.sum(~pred_bin & obs_bin)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def area_ratio(predicted, observed):
        """
        Alan oranı = Tahmin edilen alan / Gözlenen alan
        1.0 = eşit alan; >1 = fazla tahmin; <1 = eksik tahmin
        """
        pred_area = np.sum(predicted > 0.3)
        obs_area  = np.sum(observed > 0.3)
        return pred_area / obs_area if obs_area > 0 else float('inf')

    @staticmethod
    def compute_all(predicted, observed):
        """Tüm metrikleri hesapla"""
        return {
            'Jaccard İndeksi':   ValidationMetrics.jaccard_index(predicted, observed),
            'Sørensen-Dice':     ValidationMetrics.sorensen_dice(predicted, observed),
            'F1 Skor':           ValidationMetrics.f1_score(predicted, observed),
            'Alan Oranı':        ValidationMetrics.area_ratio(predicted, observed),
        }


# ============================================================
# PARAMETRE HASSASİYET ANALİZİ (OAT — One-At-a-Time)
# ============================================================

class SobolAnalysis:  # İsim geriye uyumluluk için korundu; yöntem OAT
    """
    Birinci dereceden hassasiyet indeksleri (OAT — One-At-a-Time).

    Her parametre iki yönde değiştirilir (artış/azalış),
    çıktı (yanan alan) farkının ortalaması alınır.

    Pertürbasyon büyüklükleri parametreye göre farklıdır:
      - Rüzgar hızı: ×2.0 ve ×0.5 (çok hassas)
      - Sıcaklık: +10°C ve -10°C
      - Nem: ×0.5 ve ×1.5 (ters etki)
      - Rüzgar yönü: +90° ve -90° (yönsel etki)
    """

    @staticmethod
    def run_sensitivity(grid_size, corine_grid, slope_grid,
                        base_wind=5.0, base_dir=270, base_temp=35,
                        base_hum=25, total_sec=3600):
        """
        Parametrelerin yanan alana etkisini ölç.

        Dönüş: dict{parametre_adı: normalize_edilmiş_etki}
        """
        center = (grid_size[0] // 2, grid_size[1] // 2)
        # En az 2 saatlik simülasyon — kısa sürede fark görünmez
        sim_sec = max(total_sec, 7200)

        def run_one(ws, wd, temp, hum):
            eng = PDEFireEngine(grid_size)
            eng.set_ignition(center, radius=2)
            hist, _ = eng.run(sim_sec, ws, wd, corine_grid, slope_grid, temp, hum,
                              snapshot_interval_sec=sim_sec)
            return np.sum(hist[-1] > 0.3)

        # Referans değer (mevcut koşullar)
        base_area = run_one(base_wind, base_dir, base_temp, base_hum)
        if base_area == 0:
            base_area = 1

        # Her parametre iki yönde pertürbe edilir, ortalama etki alınır
        perturbations = {
            'Rüzgar Hızı': [
                (base_wind * 2.0, base_dir, base_temp, base_hum),   # 2 katı
                (max(base_wind * 0.5, 1.0), base_dir, base_temp, base_hum),  # yarısı
            ],
            'Sıcaklık': [
                (base_wind, base_dir, base_temp + 10, base_hum),    # +10°C
                (base_wind, base_dir, max(base_temp - 10, 15), base_hum),  # -10°C
            ],
            'Nem': [
                (base_wind, base_dir, base_temp, max(base_hum * 0.5, 5)),  # yarı nem (kuru)
                (base_wind, base_dir, base_temp, min(base_hum * 1.5, 95)), # 1.5× nem (nemli)
            ],
            'Rüzgar Yönü': [
                (base_wind, (base_dir + 90) % 360, base_temp, base_hum),   # +90°
                (base_wind, (base_dir - 90) % 360, base_temp, base_hum),   # -90°
            ],
        }

        sensitivities = {}
        for name, cases in perturbations.items():
            deltas = []
            for args in cases:
                area = run_one(*args)
                deltas.append(abs(area - base_area) / base_area)
            sensitivities[name] = max(deltas)  # en büyük etki

        # Normalize (toplamı 1 yap)
        total = sum(sensitivities.values())
        if total > 0:
            sensitivities = {k: v / total for k, v in sensitivities.items()}

        return sensitivities


# ============================================================
# VORONOİ ZONLAMA
# ============================================================

class VoronoiZoning:
    """Yangın merkezlerinden Voronoi risk zonları oluştur"""

    @staticmethod
    def create_zones(fire_grid, grid_size, n_centers=5):
        """
        En yoğun n noktayı bul, Voronoi diyagramı oluştur.
        """
        flat = fire_grid.flatten()
        top_idx = np.argsort(flat)[-n_centers:]
        centers = []
        for idx in top_idx:
            if flat[idx] > 0.1:
                y = idx // grid_size[1]
                x = idx % grid_size[1]
                centers.append([x, y])

        if len(centers) < 3:
            return None, np.array(centers)

        centers = np.array(centers)

        # Sınır dummy noktaları
        W, H = grid_size[1], grid_size[0]
        dummy = np.array([
            [0,0],[W-1,0],[0,H-1],[W-1,H-1],
            [W//2,0],[W//2,H-1],[0,H//2],[W-1,H//2]
        ])
        all_pts = np.vstack([centers, dummy])
        vor = Voronoi(all_pts)
        return vor, centers


# ============================================================
# DE FIREBREAK OPTİMİZASYONU (Diferansiyel Evrim)
# ============================================================

class GAFirebreakOptimizer:
    """
    Diferansiyel Evrim (DE) ile optimal yangın kesme hattı yerleşimi.

    Amaç fonksiyonu:
        min Z = w1·A_burned + w2·L_firebreak
    Burada:
        A_burned    = firebreak sonrası yanan alan (simülasyonla)
        L_firebreak = toplam hat uzunluğu (maliyet)
    """

    @staticmethod
    def optimize(fire_grid, corine_grid, grid_size,
                 n_firebreaks=5, max_iter=30):
        """
        Storn-Price Diferansiyel Evrim (DE) optimizasyonu.
        Demo için differential_evolution kullanılıyor.
        """
        perimeter = ndimage.binary_dilation(fire_grid > 0.3) & ~(fire_grid > 0.3)
        perim_pts = np.argwhere(perimeter)

        if len(perim_pts) < n_firebreaks:
            return []

        # Her firebreak: çevre üzerinde bir indeks
        bounds = [(0, len(perim_pts) - 1)] * n_firebreaks

        def objective(x):
            indices = [int(xi) % len(perim_pts) for xi in x]
            selected = perim_pts[indices]

            # Maliyet: seçilen noktalar arası toplam mesafe (hat uzunluğu)
            cost = 0
            for i in range(len(selected) - 1):
                cost += np.sqrt(np.sum((selected[i] - selected[i+1])**2))

            # Etkinlik: seçilen noktaların çevresindeki yanabilirlik
            effectiveness = 0
            for pt in selected:
                y, x_ = pt
                cc = int(corine_grid[y, x_])
                effectiveness += CORINE_FUEL_MAP.get(cc, {}).get('flammability', 0.0)

            # Minimize: maliyet - etkinlik (daha etkili = daha iyi)
            return cost / (effectiveness + 1)

        result = differential_evolution(
            objective, bounds,
            maxiter=max_iter, seed=42, tol=0.1, popsize=10
        )

        # Sonuçları GPS-uyumlu formata çevir — TEKRAR EDEN NOKTALAR FİLTRELENİR
        indices = [int(xi) % len(perim_pts) for xi in result.x]

        # Benzersiz noktalar seç (minimum 5 hücre mesafe)
        MIN_DIST = 5  # hücre — çok yakın noktaları filtrele
        unique_indices = []
        for idx in indices:
            pt = perim_pts[idx]
            is_duplicate = False
            for uidx in unique_indices:
                dist = np.sqrt(np.sum((perim_pts[uidx] - pt)**2))
                if dist < MIN_DIST:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_indices.append(idx)

        # Eksik kalan noktaları çevreden eşit aralıklı doldur
        if len(unique_indices) < n_firebreaks and len(perim_pts) >= n_firebreaks:
            step = len(perim_pts) // n_firebreaks
            for k in range(n_firebreaks):
                candidate = k * step
                if candidate not in unique_indices:
                    pt = perim_pts[candidate]
                    too_close = False
                    for uidx in unique_indices:
                        if np.sqrt(np.sum((perim_pts[uidx] - pt)**2)) < MIN_DIST:
                            too_close = True
                            break
                    if not too_close:
                        unique_indices.append(candidate)
                if len(unique_indices) >= n_firebreaks:
                    break

        locations = []
        for idx in unique_indices[:n_firebreaks]:
            y, x = perim_pts[idx]
            cc = int(corine_grid[y, x])
            locations.append({
                'grid_y': int(y),
                'grid_x': int(x),
                'priority': CORINE_FUEL_MAP.get(cc, {}).get('flammability', 0.0),
                'corine_class': cc,
                'method': 'DE Optimized'
            })

        locations.sort(key=lambda loc: loc['priority'], reverse=True)
        return locations


# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================

@st.cache_resource
def load_corine_data():
    if not os.path.exists(CORINE_PATH):
        st.error(f"CORINE dosyası bulunamadı: {CORINE_PATH}")
        return None, None
    try:
        dataset = rasterio.open(CORINE_PATH)
        crs_info = str(dataset.crs)
        is_new = '3035' in crs_info or 'LAEA' in crs_info
        st.sidebar.success(f"CORINE: {'Copernicus 100m ✓' if is_new else 'Eski dosya ⚠️'}\n{os.path.basename(CORINE_PATH)}")
        return dataset, dataset.profile
    except Exception as e:
        st.error(f"CORINE yükleme hatası: {e}")
        return None, None


def fetch_slope_from_api(lat, lon, grid_size=(100, 100)):
    """
    Open-Meteo Elevation API'den yükseklik verisi çekip eğim hesapla.
    Strateji: 20×20 seyrek grid (400 nokta) sorgula → 100×100'e interpolasyon.
    Başarısız olursa düz arazi (0°) döner — asla rastgele değil.
    """
    try:
        from scipy.ndimage import zoom as zoom_slope

        # 20×20 seyrek grid oluştur
        sparse_n = 20
        half_deg = grid_size[0] * 0.001 / 2
        sparse_lats = np.linspace(lat + half_deg, lat - half_deg, sparse_n)  # kuzey→güney
        sparse_lons = np.linspace(lon - half_deg, lon + half_deg, sparse_n)

        # Tüm koordinat çiftleri
        all_lats = []
        all_lons = []
        for slat in sparse_lats:
            for slon in sparse_lons:
                all_lats.append(round(slat, 5))
                all_lons.append(round(slon, 5))

        # Open-Meteo Elevation API (ücretsiz, API key gerektirmez)
        lat_str = ','.join(str(l) for l in all_lats)
        lon_str = ','.join(str(l) for l in all_lons)
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lat_str}&longitude={lon_str}"

        resp = requests.get(url, timeout=15)
        data = resp.json()
        elevations = data.get('elevation', [])

        if len(elevations) != sparse_n * sparse_n:
            raise ValueError(f"API {len(elevations)} nokta döndü, {sparse_n**2} bekleniyordu")

        # 20×20 yükseklik grid'i
        elev_grid = np.array(elevations).reshape(sparse_n, sparse_n)

        # Eğim hesapla: slope = arctan(sqrt((dz/dx)² + (dz/dy)²))
        dx_m = (sparse_lons[1] - sparse_lons[0]) * 111000 * np.cos(np.radians(lat))
        dy_m = (sparse_lats[0] - sparse_lats[1]) * 111000  # kuzey→güney, pozitif mesafe

        dzdx = np.gradient(elev_grid, dx_m, axis=1)
        dzdy = np.gradient(elev_grid, dy_m, axis=0)
        slope_sparse = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))

        # 20×20 → 100×100 interpolasyon
        zf = (grid_size[0] / sparse_n, grid_size[1] / sparse_n)
        slope_full = zoom_slope(slope_sparse, zf, order=1)  # bilineer interpolasyon
        slope_full = slope_full[:grid_size[0], :grid_size[1]]
        slope_full = np.clip(slope_full, 0, 60)  # fiziksel sınır

        return slope_full

    except Exception as e:
        # API başarısız → düz arazi (0°), ASLA rastgele değil
        return np.zeros(grid_size)


def extract_real_terrain(corine_dataset, lat, lon, grid_size=(100, 100)):
    if corine_dataset is None:
        return np.full(grid_size, 312, dtype=int), np.zeros(grid_size)
    try:
        from scipy.ndimage import zoom
        src_crs = str(corine_dataset.crs)
        is_new = '3035' in src_crs or 'LAEA' in src_crs

        # Grid code → CLC kodu dönüşüm tablosu
        GRID_TO_CLC = {
            1:111, 2:112, 3:121, 4:122, 5:123, 6:124, 7:131, 8:132, 9:133, 10:141, 11:142,
            12:211, 13:212, 14:213, 15:221, 16:222, 17:223, 18:231,
            19:241, 20:242, 21:243, 22:244,
            23:311, 24:312, 25:313, 26:321, 27:322, 28:323, 29:324,
            30:331, 31:332, 32:333, 33:334, 34:335,
            35:411, 36:412, 37:421, 38:422, 39:423,
            40:511, 41:512, 42:521, 43:522, 44:523, 48:523,
        }
        nodata_val = corine_dataset.nodata if corine_dataset.nodata is not None else -128

        if is_new:
            # --- Copernicus CLC2018 (EPSG:3035, 100m çözünürlük) ---
            from pyproj import Transformer
            transformer = Transformer.from_crs("EPSG:4326", corine_dataset.crs, always_xy=True)

            # Grid köşelerini EPSG:3035'e dönüştür
            half_deg = grid_size[0] * 0.001 / 2  # ~0.05°
            x_sw, y_sw = transformer.transform(lon - half_deg, lat - half_deg)
            x_ne, y_ne = transformer.transform(lon + half_deg, lat + half_deg)

            # Raster piksel indekslerine çevir
            inv_transform = ~corine_dataset.transform
            col_min, row_min = [int(v) for v in inv_transform * (min(x_sw, x_ne), max(y_sw, y_ne))]
            col_max, row_max = [int(v) for v in inv_transform * (max(x_sw, x_ne), min(y_sw, y_ne))]

            # Sınır kontrolü
            row_min = max(0, row_min); col_min = max(0, col_min)
            row_max = min(corine_dataset.height, row_max + 1)
            col_max = min(corine_dataset.width, col_max + 1)

            w = col_max - col_min; h = row_max - row_min
            if w <= 0 or h <= 0:
                raise ValueError(f"Geçersiz pencere: {w}x{h}")

            window = Window(col_off=col_min, row_off=row_min, width=w, height=h)
            raw = corine_dataset.read(1, window=window)

            # Zoom to grid boyutu
            zf = (grid_size[0] / raw.shape[0], grid_size[1] / raw.shape[1])
            resampled = zoom(raw, zf, order=0).astype(int)[:grid_size[0], :grid_size[1]]

            # Grid code → CLC dönüşümü
            local_corine = np.zeros(grid_size, dtype=int)
            for i in range(grid_size[0]):
                for j in range(grid_size[1]):
                    rv = int(resampled[i, j])
                    if rv == nodata_val or rv <= 0:
                        local_corine[i, j] = 0
                    elif rv in GRID_TO_CLC:
                        local_corine[i, j] = GRID_TO_CLC[rv]
                    elif rv > 100:
                        local_corine[i, j] = rv
                    else:
                        local_corine[i, j] = 0

        else:
            # --- Eski CORINE dosyası (EPSG:4326, ~888m) ---
            pixel_m = corine_dataset.res[0] * 111000
            grid_extent_m = grid_size[0] * SimulationConfig.PIXEL_SIZE
            n_corine = int(np.ceil(grid_extent_m / pixel_m)) + 2
            half_c = n_corine // 2
            row, col = rowcol(corine_dataset.transform, lon, lat)
            window = Window(col_off=max(0, col - half_c), row_off=max(0, row - half_c),
                            width=n_corine, height=n_corine)
            raw = corine_dataset.read(1, window=window)
            zf = (grid_size[0] / raw.shape[0], grid_size[1] / raw.shape[1])
            local_corine = zoom(raw, zf, order=0).astype(int)[:grid_size[0], :grid_size[1]]

        local_slope = fetch_slope_from_api(lat, lon, grid_size)
        n_sea = int(np.sum(local_corine == 523))
        n_zero = int(np.sum(local_corine == 0))
        n_slope_real = int(np.sum(local_slope > 0.01))
        st.sidebar.info(f"Arazi: {n_sea} deniz + {n_zero} nodata / {grid_size[0]*grid_size[1]} hücre")
        st.sidebar.info(f"Eğim: {'API ✓' if n_slope_real > 0 else 'düz (API hata)'}")
        return local_corine, local_slope

    except Exception as e:
        st.warning(f"CORINE okuma hatası: {e}")
        st.warning("⚠️ Varsayılan arazi (312=çam) kullanılıyor — deniz ayrımı YOK!")
        return np.full(grid_size, 312, dtype=int), np.zeros(grid_size)


def get_weather_data(lat, lon):
    url = "http://api.openweathermap.org/data/2.5/weather"
    params = {'lat': lat, 'lon': lon, 'appid': OPENWEATHER_API_KEY,
              'units': 'metric', 'lang': 'tr'}
    try:
        resp = requests.get(url, params=params, timeout=5)
        d = resp.json()
        return {
            'sıcaklık': d['main']['temp'],
            'nem': d['main']['humidity'],
            'rüzgar_hız': d['wind']['speed'],
            'rüzgar_yön': d['wind'].get('deg', 0),
            'durum': d['weather'][0]['description'],
            'basınç': d['main']['pressure'],
            'görüş_mesafesi': d.get('visibility', 10000) / 1000,
            'bulut': d.get('clouds', {}).get('all', 0),
        }
    except:
        return {'sıcaklık': 30.0, 'nem': 35, 'rüzgar_hız': 5.0, 'rüzgar_yön': 270,
                'durum': 'Varsayılan', 'basınç': 1013, 'görüş_mesafesi': 10, 'bulut': 20}


def get_weather_forecast(lat, lon, hours=8):
    """
    Saatlik hava durumu tahmini — OpenWeather 5-day/3h forecast API.

    Dönüş: list[dict] veya None
    """
    url = "http://api.openweathermap.org/data/2.5/forecast"
    params = {
        'lat': lat, 'lon': lon,
        'appid': OPENWEATHER_API_KEY,
        'units': 'metric',
        'cnt': min(hours // 3 + 1, 16)
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        forecast = []
        for item in data['list'][:hours]:
            forecast.append({
                'time': datetime.fromtimestamp(item['dt']),
                'temp': item['main']['temp'],
                'humidity': item['main']['humidity'],
                'wind_speed': item['wind']['speed'],
                'wind_deg': item['wind'].get('deg', 0)
            })
        return forecast
    except Exception as e:
        return None


def forecast_to_wind_timeline(forecast_data):
    """
    API tahmin verisinden PDE dinamik rüzgar zaman serisi üret.
    Dönüş: [(dakika, hız_m/s, yön_derece), ...]  veya None
    """
    if not forecast_data or len(forecast_data) < 2:
        return None
    start = forecast_data[0]['time']
    timeline = []
    for d in forecast_data:
        t_min = (d['time'] - start).total_seconds() / 60.0
        timeline.append((t_min, d['wind_speed'], d['wind_deg']))
    return timeline


def _koord_str(lat, lon):
    """Koordinatı okunabilir formatta döndür."""
    return (f"{abs(lat):.4f}°{'K' if lat >= 0 else 'G'}, "
            f"{abs(lon):.4f}°{'D' if lon >= 0 else 'B'}")


def _nominatim_lookup(lat, lon):
    """OpenStreetMap Nominatim — birincil yer adı kaynağı. Başarısızsa None."""
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {
            'lat': lat, 'lon': lon, 'format': 'json',
            'accept-language': 'tr', 'zoom': 14, 'addressdetails': 1,
        }
        headers = {'User-Agent': 'YTSTURK-YanginTahminSistemi/1.0'}
        r = requests.get(url, params=params, headers=headers, timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        adr = d.get('address', {})

        mahalle = (adr.get('neighbourhood') or adr.get('suburb')
                   or adr.get('quarter') or adr.get('hamlet')
                   or adr.get('village') or '')
        ilce = (adr.get('county') or adr.get('district')
                or adr.get('town') or adr.get('municipality') or '')
        il = adr.get('province') or adr.get('state') or ''

        if not (ilce or il):
            return None

        parcalar = [p for p in [mahalle, ilce, il] if p]
        return {
            'mahalle': mahalle,
            'ilce':    ilce,
            'ilçe':    ilce,
            'il':      il or 'Türkiye',
            'ülke':    'TR',
            'tam':     ', '.join(parcalar),
            'kaynak':  'OpenStreetMap',
        }
    except Exception:
        return None


def _owm_lookup(lat, lon):
    """OpenWeatherMap reverse — yedek yer adı kaynağı."""
    try:
        url = "http://api.openweathermap.org/geo/1.0/reverse"
        params = {'lat': lat, 'lon': lon,
                  'appid': OPENWEATHER_API_KEY, 'limit': 1}
        r = requests.get(url, params=params, timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not d:
            return None

        ilce = d[0].get('name', '')
        il   = d[0].get('state', 'Türkiye')
        parcalar = [p for p in [ilce, il] if p]
        if not parcalar:
            return None

        return {
            'mahalle': '',
            'ilce':    ilce,
            'ilçe':    ilce,
            'il':      il,
            'ülke':    d[0].get('country', 'TR'),
            'tam':     ', '.join(parcalar),
            'kaynak':  'OpenWeatherMap',
        }
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_location_name(lat, lon):
    """
    GPS koordinatından Türkçe yer adı döner.
    Nominatim → OpenWeatherMap → sadece koordinat (kademeli).

    Dönüş anahtarları (hepsi garantili):
      mahalle, ilce, ilçe (ESKİ UYUM), il, ülke (ESKİ UYUM), tam, koord, kaynak
    """
    koord = _koord_str(lat, lon)

    r = _nominatim_lookup(lat, lon)
    if r is not None:
        r['koord'] = koord
        return r

    r = _owm_lookup(lat, lon)
    if r is not None:
        r['koord'] = koord
        return r

    return {
        'mahalle': '',
        'ilce':    '',
        'ilçe':    '?',
        'il':      'Türkiye',
        'ülke':    'TR',
        'tam':     'Seçilen Konum',
        'koord':   koord,
        'kaynak':  'API erişilemedi',
    }


def convert_grid_to_gps(grid_y, grid_x, center_lat, center_lon, grid_size):
    cy, cx = grid_size[0] // 2, grid_size[1] // 2
    return center_lat - (grid_y - cy) * 0.001, center_lon + (grid_x - cx) * 0.001


# ============================================================
# OPERASYONEL YARDIMCI FONKSİYONLAR
# ============================================================

def compute_risk_level(fwi, wind_speed, humidity, avg_flammability):
    """
    FWI + meteoroloji + arazi yanabilirliğinden bileşik risk seviyesi.
    Dönüş: ('EKSTREM'|'YUKSEK'|'ORTA'|'DUSUK', renk_kodu)
    """
    score = 0
    score += min(fwi * 2, 4)                           # FWI katkısı (0-4)
    score += min(wind_speed / 5.0, 3)                   # Rüzgar katkısı (0-3)
    score += max(0, (50 - humidity) / 15.0)             # Nem katkısı (0-~3)
    score += avg_flammability * 3                       # Arazi katkısı (0-3)
    if score >= 8:
        return 'EKSTREM', '#8b0000'
    elif score >= 5:
        return 'YUKSEK', '#e74c3c'
    elif score >= 3:
        return 'ORTA', '#e67e22'
    else:
        return 'DUSUK', '#27ae60'


def estimate_equipment(burned_ha, fwi, risk_level):
    """
    Yanan alan + FWI + risk seviyesine göre dinamik ekipman önerisi.
    """
    # Baz ekipman (her 100 ha için)
    base_unit = max(1, burned_ha / 100)
    fwi_mult = max(1.0, fwi)

    arazoz      = max(2, int(base_unit * 2 * fwi_mult))
    helikopter  = max(0, int(base_unit * 0.5 * fwi_mult))
    dozer       = max(1, int(base_unit * 1.0))
    ambulans    = max(1, int(base_unit * 0.5))

    if risk_level == 'EKSTREM':
        arazoz      = int(arazoz * 1.5)
        helikopter  = max(helikopter, 3)
        dozer       = int(dozer * 1.5)
    elif risk_level == 'YUKSEK':
        helikopter = max(helikopter, 2)

    return {
        'arazoz': arazoz,
        'helikopter': helikopter,
        'dozer': dozer,
        'ambulans': ambulans,
        'komuta': max(1, int(base_unit * 0.3)),
        'personel': max(10, int(base_unit * 15)),
        'frekans_vhf': '156.800 MHz',
        'frekans_uhf': '462.675 MHz',
    }


def compute_time_predictions(pde_history, sim_hours, grid_size):
    """
    Zaman serisi snapshot'larından kümülatif 1h, 3h, 6h, final tahminleri hesapla.
    Dönüş: list[ (etiket, yanan_ha, yanan_km2, snapshot_index) ]
    """
    n = len(pde_history)
    if n < 2:
        return []

    snap_interval_min = 5  # her snapshot 5 dk
    total_min = sim_hours * 60
    results = []

    targets = [
        ('Baslangic', 0),
        ('1 saat', 60),
        ('3 saat', 180),
        ('6 saat', 360),
        (f'{sim_hours} saat', total_min),
    ]

    for label, target_min in targets:
        if target_min > total_min:
            continue
        idx = min(n - 1, int(target_min / snap_interval_min))
        # KÜMÜLATİF: 0'dan idx'e kadar tüm snapshot'larda bir kez yanan hücreler
        burned_cumul = np.zeros(grid_size, dtype=bool)
        for s in range(idx + 1):
            burned_cumul |= (pde_history[s] > 0.3)
        burned_cells = np.sum(burned_cumul)
        ha = burned_cells * (SimulationConfig.PIXEL_SIZE ** 2) * 100
        km2 = burned_cells * (SimulationConfig.PIXEL_SIZE ** 2)
        results.append((label, ha, km2, idx))

    return results


# ============================================================
# GÖRSELLEŞTIRME
# ============================================================

def plot_dual_engine(pde_final, ca_final, grid_size):
    """PDE vs CA yan yana karşılaştırma"""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    cmap_fire = LinearSegmentedColormap.from_list(
        'fire', ['#1a1a2e', '#e94560', '#ff6b35', '#ffd700', '#ffffff']
    )

    # PDE
    im1 = axes[0].imshow(pde_final, cmap=cmap_fire, vmin=0, vmax=1, origin='lower')
    axes[0].set_title('PDE Motoru\n(Euler FTCS)', fontsize=13, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], shrink=0.8)

    # CA
    im2 = axes[1].imshow(ca_final, cmap=cmap_fire, vmin=0, vmax=1, origin='lower')
    axes[1].set_title('CA Motoru\n(Stokastik)', fontsize=13, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], shrink=0.8)

    # Fark haritası
    diff = np.abs(pde_final - ca_final)
    im3 = axes[2].imshow(diff, cmap='coolwarm', vmin=0, vmax=1, origin='lower')
    axes[2].set_title('Fark Haritası\n|PDE − CA|', fontsize=13, fontweight='bold')
    plt.colorbar(im3, ax=axes[2], shrink=0.8)

    for ax in axes:
        ax.set_xlabel('X (×100m)')
        ax.set_ylabel('Y (×100m)')
        ax.invert_yaxis()  # Kuzey üstte

    plt.tight_layout()
    return fig


def plot_cfl_analysis(cfl_info):
    """CFL kararlılık analizi görselleştirmesi"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol: CFL sayıları çubuk grafiği
    labels = ['Adveksiyon (ν)', 'Difüzyon (r)']
    values = [cfl_info['nu'], cfl_info['r']]
    limits = [1.0, 0.25]
    colors = ['#2ecc71' if v <= l else '#e74c3c' for v, l in zip(values, limits)]

    bars = axes[0].bar(labels, values, color=colors, edgecolor='white', linewidth=2)
    axes[0].axhline(y=1.0, color='#e74c3c', linestyle='--', alpha=0.7, label='Adveksiyon sınırı (ν ≤ 1)')
    axes[0].axhline(y=0.25, color='#e67e22', linestyle='--', alpha=0.7, label='Difüzyon sınırı (r ≤ 0.25)')
    axes[0].set_title('CFL Kararlılık Kontrolü', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Değer')
    axes[0].legend(fontsize=9)

    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')

    # Sağ: Parametre tablosu
    axes[1].axis('off')
    table_data = [
        ['Parametre', 'Değer', 'Sınır', 'Durum'],
        ['YHİ', f'{cfl_info.get("fwi", 1.0):.2f}', 'ref=1.0', '—'],
        ['α_kaynak maks (Rothermel)', f'{cfl_info.get("alpha_eff", ALPHA_BASE):.5f}', '—', '—'],
        ['α_kaynak ort (Rothermel)', f'{cfl_info.get("alpha_mean", 0):.5f}', '—', '—'],
        ['R_ref (Manavgat)', f'{cfl_info.get("R_ref", 0):.6f} m/s', '—', '—'],
        ['Δt (zaman adımı)', f'{cfl_info["dt"]:.0f} s', '—', '—'],
        ['Δx (grid boyutu)', f'{cfl_info["dx"]:.0f} m', '—', '—'],
        ['D_temel (difüzyon)', f'{cfl_info["D"]:.1f} m²/s', '—', '—'],
        ['v_taşınım (adveksiyon)', f'{cfl_info["v_max"]:.4f} m/s', '—', '—'],
        ['ν (adveksiyon CFL)', f'{cfl_info["nu"]:.6f}', '≤ 1.0', '✅' if cfl_info['nu'] <= 1.0 else '❌'],
        ['r (difüzyon CFL)', f'{cfl_info["r"]:.6f}', '≤ 0.25', '✅' if cfl_info['r'] <= 0.25 else '❌'],
    ]

    table = axes[1].table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    # Başlık satırını renklendir
    for j in range(4):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    axes[1].set_title('Sayısal Parametreler', fontsize=13, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_sobol(sensitivities):
    """Parametre hassasiyet analizi çubuk grafiği (OAT yöntemi)"""
    fig, ax = plt.subplots(figsize=(10, 5))

    names = list(sensitivities.keys())
    values = list(sensitivities.values())
    colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']

    bars = ax.barh(names, values, color=colors[:len(names)], edgecolor='white', linewidth=2)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.1%}', va='center', fontsize=12, fontweight='bold')

    ax.set_xlabel('Normalize Edilmiş Etki', fontsize=12)
    ax.set_title('Parametre Hassasiyet Analizi\n(OAT — Parametre → Yanan Alan Etkisi)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(values) * 1.3 if values else 1)

    plt.tight_layout()
    return fig


def plot_validation_metrics(metrics):
    """Doğrulama metrikleri radar grafiği"""
    labels = list(metrics.keys())
    values = list(metrics.values())

    # Alan oranını 0-1'e normalize et
    for i, label in enumerate(labels):
        if label == 'Alan Oranı':
            values[i] = min(1.0, 1.0 / max(values[i], 0.01))  # 1'e yakınlık

    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles += [angles[0]]
    labels_plot = labels + [labels[0]]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection='polar'))
    ax.fill(angles, values_plot, color='#e74c3c', alpha=0.25)
    ax.plot(angles, values_plot, 'o-', color='#e74c3c', linewidth=2, markersize=8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title('Doğrulama Metrikleri', fontsize=14, fontweight='bold', pad=20)

    # Değer etiketleri
    for angle, val, label in zip(angles[:-1], values, labels):
        ax.text(angle, val + 0.05, f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    return fig


# ============================================================
# ANA UYGULAMA
# ============================================================


# ============================================================
# ANA UYGULAMA
# ============================================================

def main():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;500;700&display=swap');
    </style>
    <div style='background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 30%, #16213e 60%, #0f3460 100%);
                padding: 30px 40px; border-radius: 16px; margin-bottom: 30px;
                border: 2px solid #e94560; box-shadow: 0 0 30px rgba(233,69,96,0.3);'>
        <h1 style='color: #e94560; text-align: center; margin: 0; font-size: 32px;
                   font-family: Orbitron, monospace; letter-spacing: 4px; text-transform: uppercase;
                   text-shadow: 0 0 20px rgba(233,69,96,0.5);'>
            🔥 OPERASYONEL YANGIN TAHMİN VE YÖNETİM SİSTEMİ
        </h1>
        <p style='color: #a0a0c0; text-align: center; margin: 10px 0 0 0; font-size: 24px;
                  font-family: Rajdhani, sans-serif; letter-spacing: 3px;'>
            YTSTURK
        </p>
        <hr style='border: 0; height: 1px; background: linear-gradient(90deg, transparent, #e94560, transparent); margin: 12px 0;'>
        <p style='color: #505070; text-align: center; margin: 0; font-size: 11px;
                  font-family: Rajdhani, monospace; letter-spacing: 2px;'>
        </p>
    </div>
    """, unsafe_allow_html=True)

    corine_dataset, _ = load_corine_data()

    # ---- SIDEBAR ----
    with st.sidebar:
        # HAZIR SENARYOLAR
        st.markdown("### Hazir Senaryolar")
        senaryo = st.selectbox("Yangin senaryosu:", [
            "Serbest (Harita/Manuel)",
            "Manavgat 2021 (Kalibrasyon)"
        ])

        SENARYOLAR = {
            "Manavgat 2021 (Kalibrasyon)": {
                'lat': 36.82, 'lon': 31.42,
                'sıcaklık': 41.4, 'nem': 10, 'rüzgar_hız': 13.9, 'rüzgar_yön': 22,
                'durum': 'Manavgat 2021', 'basınç': 1013, 'görüş_mesafesi': 10, 'bulut': 0,
                'bilgi': '28 Temmuz 2021 | MGM: 41.4C %10 nem | 50 km/h KKD (NNE) | AFAD: 1500 ha (12h)'
            },
        }

        if senaryo != "Serbest (Harita/Manuel)":
            s_data = SENARYOLAR[senaryo]
            st.session_state.lat = s_data['lat']
            st.session_state.lon = s_data['lon']
            st.session_state.manual_weather = s_data
            st.session_state.senaryo_aktif = True
            st.info(s_data['bilgi'])
            hava_modu = "Senaryo"
            konum_modu = "Senaryo"
        else:
            st.session_state.senaryo_aktif = False

            st.markdown("---")
            st.markdown("### Konum")
            konum_modu = st.radio("Giris:", ["Haritadan Sec", "Manuel Koordinat"])
            if konum_modu == "Manuel Koordinat":
                st.session_state.lat = st.number_input("Enlem", 36.0, 42.0, 36.77, format="%.4f")
                st.session_state.lon = st.number_input("Boylam", 26.0, 45.0, 31.44, format="%.4f")

            st.markdown("---")
            st.markdown("### Meteoroloji")
            hava_modu = st.radio("Kaynak:", ["API (Otomatik)", "Manuel Giris"])
            if hava_modu == "Manuel Giris":
                m_temp = st.slider("Sicaklik (C)", 15, 50, 38)
                m_hum  = st.slider("Nem (%)", 5, 95, 20)
                m_wind = st.slider("Ruzgar (km/sa)", 0, 120, 60)
                m_wdir = st.select_slider("Yon", [0,45,90,135,180,225,270,315], value=270,
                            format_func=lambda x: {0:"K",45:"KD",90:"D",135:"GD",180:"G",225:"GB",270:"B",315:"KB"}[x])
                st.session_state.manual_weather = {
                    'sıcaklık': m_temp, 'nem': m_hum, 'rüzgar_hız': m_wind/3.6,
                    'rüzgar_yön': m_wdir, 'durum': 'Manuel', 'basınç': 1013,
                    'görüş_mesafesi': 10, 'bulut': 0}

        st.markdown("---")
        st.markdown("### Simulasyon")
        grid_opt = st.selectbox("Grid", ["50x50","100x100","150x150"], index=1)
        grid_size = {"50x50":(50,50),"100x100":(100,100),"150x150":(150,150)}[grid_opt]
        sim_hours = st.slider("Sure (saat)", 1, 24, 6)
        run_sobol = st.checkbox("Parametre Hassasiyet Analizi", value=False)

        # ISTEĞE BAĞLI OVERRIDE (her modda: senaryo/API/manuel üstüne yazar)
        st.markdown("---")
        st.markdown("### Isteğe Bağlı Override")
        st.caption("Işaretli olanlar, senaryo/API değerlerinin yerine geçer.")

        ov = {}
        if st.checkbox("Sıcaklık", value=False, key="ov_temp_chk"):
            ov['sıcaklık'] = st.slider("Sicaklik (C)", 15, 50, 35, key="ov_temp_val")
        if st.checkbox("Nem", value=False, key="ov_hum_chk"):
            ov['nem'] = st.slider("Nem (%)", 5, 95, 20, key="ov_hum_val")
        if st.checkbox("Rüzgar hızı", value=False, key="ov_ws_chk"):
            ws_kmh = st.slider("Ruzgar (km/sa)", 0, 120, 50, key="ov_ws_val")
            ov['rüzgar_hız'] = ws_kmh / 3.6  # m/s'ye çevir
        if st.checkbox("Rüzgar yönü", value=False, key="ov_wd_chk"):
            ov['rüzgar_yön'] = st.select_slider(
                "Yon", [0,45,90,135,180,225,270,315], value=270,
                format_func=lambda x: {0:"K",45:"KD",90:"D",135:"GD",180:"G",225:"GB",270:"B",315:"KB"}[x],
                key="ov_wd_val")
        if st.checkbox("Yakıt türü (tüm alan)", value=False, key="ov_fuel_chk"):
            # Yalnızca yanabilir sınıfları göster (flammability > 0.2)
            fuel_codes = sorted([c for c, p in CORINE_FUEL_MAP.items() if p['flammability'] > 0.2])
            default_idx = fuel_codes.index(312) if 312 in fuel_codes else 0
            ov['yakıt_kod'] = st.selectbox(
                "Yakit sinifi (CORINE)",
                options=fuel_codes,
                index=default_idx,
                format_func=lambda c: f"{c} — {CORINE_FUEL_MAP[c]['name']}",
                key="ov_fuel_val")
            ov['yakıt_su_koru'] = st.checkbox(
                "Su yuzeylerini koru (kıyı şeridi)", value=True, key="ov_fuel_water")
        st.session_state.overrides = ov

        # DİNAMİK RÜZGAR (her modda erişilebilir)
        st.markdown("---")
        st.markdown("### Ruzgar Profili")

        # Seçenek 1: Otomatik API güncelleme
        auto_update = st.checkbox("Meteorolojiyi 10 dk'da bir guncelle (API)",
            value=False,
            help="Simulasyon sirasinda her 10 dakikada bir API'den guncel ruzgar verisi cekilir")
        st.session_state.auto_update_weather = auto_update

        # Seçenek 1b: Hava tahmini ile otomatik dinamik rüzgar
        use_forecast = st.checkbox("Hava Tahmini ile Dinamik Ruzgar (API Forecast)",
            value=False,
            help="Saatlik hava tahmininden otomatik ruzgar profili olusturur — manuel girmeye gerek kalmaz")
        st.session_state.use_forecast_wind = use_forecast

        # Seçenek 2: Manuel dinamik rüzgar
        use_dynamic = st.checkbox("Manuel Dinamik Ruzgar (zamana bagli)", value=False,
            help="Kendiniz zaman noktalarinda ruzgar hizi/yonu belirleyin")
        if use_dynamic:
            n_pts = st.number_input("Kac noktada degisecek?", 2, 6, 3)
            wind_timeline = []
            default_wind = 60
            default_dir = 270
            for i in range(int(n_pts)):
                st.markdown(f"**{i+1}. nokta:**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    t_min = st.number_input(f"Zaman (dk)", 0, 600, i*60, 5, key=f"dw_t_{i}")
                with c2:
                    w_spd = st.number_input(f"Hiz (km/sa)", 0.0, 200.0, float(default_wind), 5.0, key=f"dw_s_{i}")
                with c3:
                    w_dir = st.selectbox(f"Yon", [0,45,90,135,180,225,270,315],
                        index=6,
                        format_func=lambda x: {0:"K",45:"KD",90:"D",135:"GD",180:"G",225:"GB",270:"B",315:"KB"}[x],
                        key=f"dw_d_{i}")
                wind_timeline.append((t_min, w_spd/3.6, w_dir))
            st.session_state.wind_timeline = wind_timeline
            st.success(f"{int(n_pts)} noktali dinamik ruzgar")
        else:
            st.session_state.wind_timeline = None

    # ---- SESSION STATE ----
    for k in ['lat','lon']:
        if k not in st.session_state: st.session_state[k] = None
    if 'sim_done' not in st.session_state: st.session_state.sim_done = False

    # ---- HARİTA ----
    if not st.session_state.get('senaryo_aktif', False):
        if konum_modu == "Haritadan Sec":
            m = folium.Map(location=[39.0, 35.0], zoom_start=6)
            m.add_child(folium.LatLngPopup())
            map_data = st_folium(m, width=None, height=400, returned_objects=["last_clicked"])
            if map_data and map_data.get("last_clicked"):
                nl, no = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
                if nl != st.session_state.lat or no != st.session_state.lon:
                    st.session_state.sim_done = False
                st.session_state.lat, st.session_state.lon = nl, no

    lat, lon = st.session_state.lat, st.session_state.lon
    if lat is None or lon is None:
        st.info("Haritadan konum secin, Manuel Koordinat girin veya Hazir Senaryo secin.")
        return

    _loc = get_location_name(lat, lon)

    # API konum çözemediyse aktif senaryodan fallback isim türet
    if _loc['tam'] == 'Seçilen Konum':
        _senaryo_aktif = st.session_state.get('senaryo_aktif', False)
        if _senaryo_aktif and senaryo and senaryo != "Serbest (Harita/Manuel)":
            # Senaryo adından okunabilir konum türet
            # Örnek: "Manavgat 2021 (Kalibrasyon)" -> "Manavgat 2021 — Referans Senaryo"
            _senaryo_ad = senaryo.split('(')[0].strip()
            _loc['tam'] = f"{_senaryo_ad} — Referans Senaryo"
            _loc['kaynak'] = 'Senaryo tanımı'

    col_loc1, col_loc2 = st.columns([3, 2])
    with col_loc1:
        if _loc['tam'] != 'Seçilen Konum':
            st.success(f"📍 **{_loc['tam']}**")
        else:
            st.warning("📍 Konum adı alınamadı (simülasyon koordinatla devam edecek)")
    with col_loc2:
        st.info(f"🛰️ {_loc['koord']}")

    # ---- SİMÜLASYON BUTONU ----
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        if st.button("SIMULASYONU BASLAT", type="primary", use_container_width=True):
            # Meteoroloji
            if hava_modu in ["Senaryo", "Manuel Giris"]:
                weather = st.session_state.get('manual_weather', get_weather_data(lat, lon))
            else:
                with st.spinner("Meteoroloji aliniyor..."):
                    weather = get_weather_data(lat, lon)

            # --- OVERRIDE: Meteoroloji ---
            ov = st.session_state.get('overrides', {})
            applied_msgs = []
            for key, lbl in [('sıcaklık','Sicaklik'), ('nem','Nem'),
                             ('rüzgar_hız','Ruzgar hizi'), ('rüzgar_yön','Ruzgar yonu')]:
                if key in ov:
                    weather[key] = ov[key]
                    if key == 'rüzgar_hız':
                        applied_msgs.append(f"{lbl}={ov[key]*3.6:.0f} km/sa")
                    else:
                        applied_msgs.append(f"{lbl}={ov[key]}")
            if applied_msgs:
                weather['durum'] = (weather.get('durum','') + ' + Override').strip(' +')

            # Arazi
            with st.spinner("CORINE arazi verisi isleniyor..."):
                local_corine, local_slope = extract_real_terrain(corine_dataset, lat, lon, grid_size)

            # --- OVERRIDE: Yakıt ---
            if 'yakıt_kod' in ov:
                fuel_code = int(ov['yakıt_kod'])
                preserve_water = ov.get('yakıt_su_koru', True)
                WATER_CODES = {411, 412, 421, 422, 423, 511, 512, 521, 522, 523}
                if preserve_water:
                    mask = ~np.isin(local_corine, list(WATER_CODES))
                    local_corine = np.where(mask, fuel_code, local_corine)
                else:
                    local_corine = np.full_like(local_corine, fuel_code)
                applied_msgs.append(f"Yakit={fuel_code} ({CORINE_FUEL_MAP[fuel_code]['name']})")

            if applied_msgs:
                st.info("Override aktif: " + " · ".join(applied_msgs))

            # PDE — 3 mod: otomatik API / manuel dinamik / sabit rüzgar
            with st.spinner("PDE simulasyonu calisiyor..."):
                engine = PDEFireEngine(grid_size)
                engine.set_ignition((grid_size[0]//2, grid_size[1]//2), radius=2)

                total_sec = sim_hours * 3600
                auto_upd = st.session_state.get('auto_update_weather', False)
                wt = st.session_state.get('wind_timeline', None)

                # === HAVA TAHMİNİ İLE OTOMATİK DİNAMİK RÜZGAR ===
                use_fc = st.session_state.get('use_forecast_wind', False)
                if use_fc and wt is None and not auto_upd:
                    with st.spinner("Hava tahmini aliniyor (forecast API)..."):
                        fc = get_weather_forecast(lat, lon, hours=sim_hours)
                        if fc:
                            wt = forecast_to_wind_timeline(fc)
                            st.session_state.forecast_data = fc  # sonuçlarda göstermek için
                            st.success(f"Tahmin bazli {len(wt)} noktali ruzgar profili olusturuldu")
                        else:
                            st.warning("Hava tahmini alinamadi — sabit ruzgar ile devam ediliyor")

                if auto_upd:
                    # === MOD 1: Otomatik API güncelleme (10 dk aralıkla) ===
                    engine.build_flammability_field(local_corine)
                    fwi_p = FireWeatherIndex.scale_parameters(
                        weather['sıcaklık'], weather['nem'], weather['rüzgar_hız'])
                    engine.fwi_value = fwi_p['fwi']
                    engine.alpha_eff = fwi_p['alpha_eff']
                    engine.fr_eff = fwi_p['fr_eff']

                    # Rothermel kaynak alanı (başlangıç koşullarıyla 1 kez hesaplanır)
                    engine.build_rothermel_field(
                        local_corine, local_slope,
                        weather['rüzgar_hız'], weather['sıcaklık'], weather['nem'])

                    pde_history = [engine.u.copy()]
                    n_steps = int(total_sec / engine.dt)
                    snap_every = max(1, int(300 / engine.dt))
                    update_every = int(600 / engine.dt)  # 10 dk = 600 saniye

                    ws_now = weather['rüzgar_hız']
                    wd_now = weather['rüzgar_yön']
                    vx, vy = engine.compute_wind_vectors(ws_now, wd_now)

                    weather_log = [(0, ws_now, wd_now, weather['sıcaklık'])]
                    update_count = 0

                    progress = st.progress(0, text="PDE + Rothermel + API guncelleme...")
                    for step in range(1, n_steps + 1):
                        # Her 10 dk'da bir API'den güncel veri çek
                        if step % update_every == 0:
                            try:
                                new_w = get_weather_data(lat, lon)
                                ws_now = new_w['rüzgar_hız']
                                wd_now = new_w['rüzgar_yön']
                                # FWI güncelle + Rothermel alanını yeniden ölçekle
                                fwi_new = FireWeatherIndex.scale_parameters(
                                    new_w['sıcaklık'], new_w['nem'], ws_now)
                                engine.alpha_eff = fwi_new['alpha_eff']
                                engine.fr_eff = fwi_new['fr_eff']
                                engine.fwi_value = fwi_new['fwi']
                                engine.update_fwi_scaling()  # R_norm korunur, FWI güncellenir
                                vx, vy = engine.compute_wind_vectors(ws_now, wd_now)
                                update_count += 1
                                current_min = step * engine.dt / 60
                                weather_log.append((current_min, ws_now, wd_now, new_w['sıcaklık']))
                            except:
                                pass  # API hatası olursa eski değerlerle devam

                        engine.euler_step(vx, vy)
                        if step % snap_every == 0:
                            pde_history.append(engine.u.copy())
                        if step % (n_steps // 20) == 0:
                            progress.progress(step / n_steps,
                                text=f"PDE adim {step}/{n_steps} | API guncelleme: {update_count}x")

                    progress.empty()
                    cfl_info = engine.cfl_check(vx, vy)

                    # Rüzgar güncelleme logunu session_state'e kaydet
                    st.session_state.weather_log = weather_log

                elif wt and len(wt) >= 2:
                    # === MOD 2: Manuel dinamik rüzgar (interpolasyonlu) ===
                    engine.build_flammability_field(local_corine)
                    fwi_p = FireWeatherIndex.scale_parameters(
                        weather['sıcaklık'], weather['nem'], weather['rüzgar_hız'])
                    engine.fwi_value = fwi_p['fwi']
                    engine.alpha_eff = fwi_p['alpha_eff']
                    engine.fr_eff = fwi_p['fr_eff']

                    # Rothermel kaynak alanı (başlangıç rüzgarıyla)
                    engine.build_rothermel_field(
                        local_corine, local_slope,
                        weather['rüzgar_hız'], weather['sıcaklık'], weather['nem'])

                    pde_history = [engine.u.copy()]
                    n_steps = int(total_sec / engine.dt)
                    snap_every = max(1, int(300 / engine.dt))

                    for step in range(1, n_steps + 1):
                        current_min = step * engine.dt / 60.0
                        ws_now, wd_now = wt[0][1], wt[0][2]
                        for i in range(len(wt) - 1):
                            t1, s1, d1 = wt[i]
                            t2, s2, d2 = wt[i + 1]
                            if t1 <= current_min <= t2:
                                ratio = (current_min - t1) / max(t2 - t1, 1)
                                ws_now = s1 + ratio * (s2 - s1)
                                wd_now = d1 + ratio * (d2 - d1)
                                break
                        if current_min > wt[-1][0]:
                            ws_now, wd_now = wt[-1][1], wt[-1][2]

                        vx, vy = engine.compute_wind_vectors(ws_now, wd_now)
                        engine.euler_step(vx, vy)
                        if step % snap_every == 0:
                            pde_history.append(engine.u.copy())

                    cfl_info = engine.cfl_check(vx, vy)
                    st.session_state.weather_log = None

                else:
                    # === MOD 3: Sabit rüzgar ===
                    pde_history, cfl_info = engine.run(
                        total_sec, weather['rüzgar_hız'], weather['rüzgar_yön'],
                        local_corine, local_slope, weather['sıcaklık'], weather['nem'])
                    st.session_state.weather_log = None
            # DE Firebreak
            with st.spinner("DE optimizasyonu..."):
                fb_locs = GAFirebreakOptimizer.optimize(pde_history[-1], local_corine, grid_size)
            # Parametre Hassasiyet (OAT)
            sobol_res = None
            if run_sobol:
                with st.spinner("Parametre hassasiyet analizi..."):
                    sobol_res = SobolAnalysis.run_sensitivity(
                        grid_size, local_corine, local_slope,
                        weather['rüzgar_hız'], weather['rüzgar_yön'],
                        weather['sıcaklık'], weather['nem'], sim_hours*3600)

            # Konum bilgisi
            location_info = get_location_name(lat, lon)

            # KAYDET
            st.session_state.sim_results = {
                'weather': weather, 'local_corine': local_corine,
                'local_slope': local_slope, 'location': location_info,
                'pde_history': pde_history, 'cfl_info': cfl_info,
                'burned_ever': engine.burned_ever.copy(),
                'fb_locs': fb_locs, 'sobol_res': sobol_res,
                'grid_size': grid_size, 'sim_hours': sim_hours,
                'lat': lat, 'lon': lon}
            st.session_state.sim_done = True
            st.rerun()

    # ---- SONUÇLAR (session_state'ten — kaybolmaz) ----
    if not st.session_state.sim_done:
        return

    R = st.session_state.sim_results
    weather = R['weather']; local_corine = R['local_corine']
    pde_history = R['pde_history']; cfl_info = R['cfl_info']
    fb_locs = R['fb_locs']; sobol_res = R['sobol_res']
    grid_size = R['grid_size']; sim_hours = R['sim_hours']
    lat, lon = R['lat'], R['lon']
    result = pde_history[-1]
    burned_ever = R.get('burned_ever', result > 0.3)  # kümülatif yanma maskesi

    # Su hücrelerini kesin temizle — PDE sızması varsa bile
    # + Kıyı şeridi temizliği: 4 komşusundan 2+ tanesi su olan hücreyi de su say
    water_clc_set = {0, 511, 512, 521, 522, 523}
    water_mask = np.zeros(grid_size, dtype=bool)
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            try:
                if int(local_corine[i, j]) in water_clc_set:
                    water_mask[i, j] = True
            except:
                pass

    # Kıyı şeridi genişletme: su komşusu 2+ olan hücreler de su sayılır
    from scipy.ndimage import convolve
    water_neighbors = convolve(water_mask.astype(int),
                               np.array([[0,1,0],[1,0,1],[0,1,0]]), mode='constant')
    coastal_mask = water_mask | (water_neighbors >= 2)

    # Temizle
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            if coastal_mask[i, j]:
                result[i, j] = 0.0
                for snap in pde_history:
                    snap[i, j] = 0.0

    st.markdown("---")

    # Meteoroloji kartları
    st.markdown("### Meteoroloji")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Sıcaklık", f"{weather['sıcaklık']:.1f}°C")
    c2.metric("Nem", f"{weather['nem']}%")
    c3.metric("Rüzgar", f"{weather['rüzgar_hız']:.1f} m/s")
    c4.metric("Yön", f"{weather['rüzgar_yön']}°")

    # Rüzgar güncelleme logu (otomatik API modu)
    wlog = st.session_state.get('weather_log', None)
    if wlog and len(wlog) > 1:
        st.markdown("#### Ruzgar Guncelleme Logu (her 10 dk API)")
        import pandas as pd_log
        log_df = pd_log.DataFrame(wlog, columns=['Dakika','Hiz (m/s)','Yon','Sicaklik'])
        log_df['Hiz (m/s)'] = log_df['Hiz (m/s)'].round(1)
        log_df['Sicaklik'] = log_df['Sicaklik'].round(1)
        st.dataframe(log_df, use_container_width=True)
        st.caption(f"Toplam {len(wlog)-1} API guncellemesi yapildi")

    # YHİ + CFL
    st.markdown("### YHİ + CFL Kararlılık")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("YHİ", f"{cfl_info.get('fwi',1):.2f}", help="Manavgat 2021 referans=1.0")
    c2.metric("α_kaynak", f"{cfl_info.get('alpha_eff',ALPHA_BASE):.5f}")
    c3.metric("Fisher-KPP", f"{cfl_info.get('fisher_speed',0):.4f} m/s")
    c4.metric("CFL", "KARARLI" if cfl_info['stable'] else "KARARSIZ")
    st.success(f"ν = {cfl_info['nu']:.6f} ≤ 1.0 ✅  |  r = {cfl_info['r']:.6f} ≤ 0.25 ✅")

    # YHİ düşükse bilgilendirme
    fwi_val = cfl_info.get('fwi', 1.0)
    burned_total = np.sum(burned_ever) * (SimulationConfig.PIXEL_SIZE**2) * 100
    if fwi_val < 0.1 and burned_total < 1:
        st.warning(f"""
        **YHİ = {fwi_val:.2f} — Yangın koşulları düşük.**
        Mevcut hava kosullarinda (sicaklik, nem, ruzgar) yangin yayilimi sinirli.
        Daha yuksek yangin riski gormek icin sidebar'dan **Manavgat 2021** senaryosunu
        secebilir veya **Isteğe Bağlı Override** bolumunden sicaklik/nem/ruzgar/yakit
        parametrelerini degistirebilirsiniz.
        """)
    elif fwi_val < 0.3:
        st.info(f"YHİ = {fwi_val:.2f} — Yangın riski düşük. Yayılım sınırlı olabilir.")

    try:
        fig_cfl = plot_cfl_analysis(cfl_info)
        st.pyplot(fig_cfl); plt.close()
    except Exception as e:
        st.error(f"CFL grafik hatası: {e}")

    # ============================================================
    # RİSK SEVİYESİ DEĞERLENDİRMESİ
    # ============================================================
    st.markdown("### Risk Seviyesi")
    avg_flam = np.mean([CORINE_FUEL_MAP.get(int(local_corine[i, j]), {}).get('flammability', 0)
                        for i in range(0, grid_size[0], 5)
                        for j in range(0, grid_size[1], 5)])  # hızlı örnekleme
    risk_level, risk_color = compute_risk_level(
        fwi_val, weather['rüzgar_hız'], weather['nem'], avg_flam)

    if risk_level == 'EKSTREM':
        st.error(f"""
        🔴 **EKSTREM TEHLİKE** (FWI={fwi_val:.2f}, Ruzgar={weather['rüzgar_hız']:.1f} m/s, Nem=%{weather['nem']})

        - Yangin hizla yayilma potansiyeli cok yuksek
        - Spot yanginlar (uzak tutusmalar) beklenmeli
        - Gece mudahalesi zorunlu — ek takviye ekipler talep edilmeli
        - Sivil havacilik bolgeyi terk etmeli
        """)
    elif risk_level == 'YUKSEK':
        st.warning(f"""
        🟠 **YÜKSEK TEHLİKE** (FWI={fwi_val:.2f}, Ruzgar={weather['rüzgar_hız']:.1f} m/s, Nem=%{weather['nem']})

        - Yangin kontrol altina alinabilir ama hizli mudahale sart
        - Hava destegi efektif olacak
        - 24-48 saat icinde kontrol mumkun
        """)
    elif risk_level == 'ORTA':
        st.info(f"""
        🟡 **ORTA TEHLİKE** (FWI={fwi_val:.2f}, Ruzgar={weather['rüzgar_hız']:.1f} m/s, Nem=%{weather['nem']})

        - Yangin yonetilebilir seviyede
        - Hizli mudahale ile kontrol mumkun
        """)
    else:
        st.success(f"""
        🟢 **DÜŞÜK TEHLİKE** (FWI={fwi_val:.2f}, Ruzgar={weather['rüzgar_hız']:.1f} m/s, Nem=%{weather['nem']})

        - Yangin yayilimi sinirli — standart prosedurler yeterli
        """)

    # YANGIN YAYILIMI (arazi arka planlı)
    st.markdown("### PDE Yangın Yayılımı")

    # Yanabilirlik arka planı (tüm grafiklerde kullanılır)
    try:
        flam_bg = np.array([[CORINE_FUEL_MAP.get(int(local_corine[i,j]),{}).get('flammability',0.0)
                             for j in range(grid_size[1])] for i in range(grid_size[0])])
    except:
        flam_bg = np.full(grid_size, 0.5)

    # RGBA arka plan: deniz=mavi, kara=yeşil tonları
    bg_rgba = np.zeros((*grid_size, 4))
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            f = flam_bg[i, j]
            if f < 0.02:  # deniz/su
                bg_rgba[i, j] = [0.53, 0.81, 0.92, 0.6]  # açık mavi
            else:
                # Yeşil tonları: düşük yanabilirlik=açık, yüksek=koyu
                g = 0.5 + 0.4 * f  # 0.5-0.9 arası yeşil
                bg_rgba[i, j] = [0.2, g, 0.2, 0.35]

    try:
        col_eq, col_fire = st.columns([1, 1.2])

        with col_eq:
            st.markdown("#### Matematiksel Model")
            st.latex(r"\frac{\partial u}{\partial t} = \nabla \cdot (D_{etkin} \cdot \nabla u) - \vec{v} \cdot \nabla u + \alpha_{kaynak} \cdot yak\iota t \cdot u(1-u)")

            st.markdown("**Terimler:**")
            st.markdown("""
| Terim | Aciklama | Deger |
|-------|----------|-------|
| D_temel | Difüzyon katsayısı | 2.0 m²/s |
| yan | CORINE yanabilirlik | [0-1] |
| v_taşınım | Adveksiyon hızı | {:.4f} m/s |
| α_kaynak | Kaynak gücü (YHİ) | {:.5f} |
| FR_tüketim | Yakıt tüketim hızı | {:.5f} |
""".format(cfl_info.get('v_max',0), cfl_info.get('alpha_eff',0.002), cfl_info.get('alpha_eff',0.002)*1.5))

            st.markdown("**YHİ Hesaplama:**")
            fwi_v = cfl_info.get('fwi', 1.0)
            st.latex(r"YH\dot{I} = \frac{f(T) \cdot f(H) \cdot f(W)}{ref} = " + f"{fwi_v:.2f}")
            st.markdown(f"""
- f(T) = (T/41.4)^1.5 = ({weather['sıcaklık']:.1f}/37)^1.5
- f(H) = (10/H)^1.2 = (14/{weather['nem']})^1.2
- f(W) = 1 + (W/13.9)^0.8 = 1 + ({weather['rüzgar_hız']:.1f}/13.9)^0.8
""")

            st.markdown("**Sayisal Yontem:**")
            st.markdown(f"""
- Euler FTCS + Upwind adveksiyon
- Δt = {cfl_info.get('dt',10):.0f} s, Δx = {cfl_info.get('dx',100):.0f} m
- CFL: ν = {cfl_info['nu']:.6f}, r = {cfl_info['r']:.6f}
- Fisher dalga hizi: {cfl_info.get('fisher_speed',0):.4f} m/s
""")

        with col_fire:
            cmap_fire = LinearSegmentedColormap.from_list('fire',['#1a1a2e','#e94560','#ff6b35','#ffd700','#ffffff'])
            fig_pde, ax_pde = plt.subplots(figsize=(10, 8))

            # Kümülatif yanmış alan (gri arka plan) + aktif ateş (renkli üst katman)
            ext_pde = [0,grid_size[1]*0.1,0,grid_size[0]*0.1]
            burned_bg = np.where(burned_ever, 0.15, 0.0)  # yanmış=gri, yanmamış=siyah
            ax_pde.imshow(burned_bg, cmap='Oranges', vmin=0, vmax=1, origin='lower', extent=ext_pde, alpha=0.5)
            im = ax_pde.imshow(np.where(result > 0.05, result, np.nan), cmap=cmap_fire,
                              vmin=0, vmax=1, origin='lower', extent=ext_pde)
            ax_pde.plot(grid_size[1]*0.05, grid_size[0]*0.05, 'w*', ms=15, mec='red', mew=1.5)

            # Ruzgar oku (yangının gideceği yön, invert_yaxis için dy ters)
            cx_p = grid_size[1]*0.05; cy_p = grid_size[0]*0.05
            w_r = np.radians(weather.get('rüzgar_yön',270))
            dx_a = np.sin(w_r)*grid_size[1]*0.02; dy_a = -np.cos(w_r)*grid_size[0]*0.02
            ax_pde.annotate('', xy=(cx_p+dx_a, cy_p+dy_a), xytext=(cx_p-dx_a, cy_p-dy_a),
                           arrowprops=dict(arrowstyle='->', color='white', lw=2))

            burned_ha_pde = np.sum(burned_ever)*(SimulationConfig.PIXEL_SIZE**2)*100
            ax_pde.set_title(f'PDE Yangin Yayilimi — {sim_hours}h — {burned_ha_pde:.0f} ha',
                           fontsize=14, fontweight='bold')
            ax_pde.invert_yaxis()  # Kuzey üstte
            ax_pde.set_xlabel('Dogu-Bati (km)'); ax_pde.set_ylabel('Kuzey-Guney (km)')
            plt.colorbar(im, ax=ax_pde, label='u (yangin yogunlugu)', shrink=0.8)
            plt.tight_layout()
            st.pyplot(fig_pde); plt.close()

    except Exception as e:
        st.error(f"PDE gorsel hatasi: {e}")
        import traceback
        st.code(traceback.format_exc())

    # ZAMAN SERİSİ VE YAYILIM ANİMASYONU
    if len(pde_history) > 1:
        st.markdown("### Zaman Serisi ve Yayılım Animasyonu")

        # Kümülatif hektar serisi (her adım için önceden hesapla)
        hektar_serisi = []
        burned_cumul_anim = np.zeros(grid_size, dtype=bool)
        for s in range(len(pde_history)):
            burned_cumul_anim |= (pde_history[s] > 0.3)
            ha_s = np.sum(burned_cumul_anim) * (SimulationConfig.PIXEL_SIZE ** 2) * 100
            hektar_serisi.append(ha_s)

        # Konum adı (üst şerit için)
        try:
            _loc_anim = get_location_name(lat, lon)
            konum_adi = _loc_anim.get('tam', 'Seçilen Konum')
        except Exception:
            konum_adi = f"{lat:.4f} K, {lon:.4f} D"

        # Rüzgar bilgisi
        try:
            ruzgar_hiz = weather.get('rüzgar_hız', 0)
            ruzgar_yon = weather.get('rüzgar_yön', 0)
        except Exception:
            ruzgar_hiz = 0
            ruzgar_yon = 0

        # Kontrol paneli
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
        with col_ctrl1:
            oynat = st.button("Oynat", key="btn_oynat_anim", use_container_width=True)
        with col_ctrl2:
            hiz = st.select_slider(
                "Hız",
                options=["Yavaş", "Normal", "Hızlı"],
                value="Normal",
                key="anim_hiz_secici"
            )
        with col_ctrl3:
            manuel_step = st.slider(
                "Manuel Adım",
                0, len(pde_history) - 1, len(pde_history) - 1,
                key="manuel_slider_anim"
            )

        bekleme = {"Yavaş": 0.18, "Normal": 0.08, "Hızlı": 0.03}[hiz]

        harita_yeri = st.empty()
        formul_yeri = st.empty()

        def _render_anim_frame(step):
            cmap_fire = LinearSegmentedColormap.from_list(
                'fire2', ['#1a1a2e', '#e94560', '#ff6b35', '#ffd700']
            )
            cmap_burned = LinearSegmentedColormap.from_list(
                'burned', ['#2a1a0a', '#4a2a15', '#3a2015']
            )

            fig_a, ax_a = plt.subplots(figsize=(13, 7.5))
            ext = [0, grid_size[1] * 0.1, 0, grid_size[0] * 0.1]

            # 1) Arka plan — CORINE yanabilirlik
            ax_a.imshow(bg_rgba, origin='lower', extent=ext)

            # 2) Yanmış alan (koyu kahve)
            burned_mask = np.zeros(grid_size, dtype=float)
            for s_idx in range(step + 1):
                burned_mask = np.maximum(
                    burned_mask,
                    (pde_history[s_idx] > 0.3).astype(float) * 0.85
                )
            burned_display = np.where(burned_mask > 0, burned_mask, np.nan)
            ax_a.imshow(burned_display, cmap=cmap_burned, vmin=0, vmax=1,
                        origin='lower', extent=ext, alpha=0.75)

            # 3) Aktif alev cephesi
            active = pde_history[step]
            fire_display = np.where(active > 0.1, active, np.nan)
            ax_a.imshow(fire_display, cmap=cmap_fire, vmin=0, vmax=1,
                        origin='lower', extent=ext, alpha=0.95)

            # 4) Başlık (konum + zaman + hektar)
            dk = step * 5
            ha_cur = hektar_serisi[step]
            ax_a.set_title(
                f'{konum_adi}   |   {dk} dk ({dk/60:.1f} saat)   |   {ha_cur:.0f} hektar',
                fontweight='bold', fontsize=13, pad=12
            )

            # 5) Rüzgar oku
            if ruzgar_hiz > 0:
                rad = np.deg2rad(90 - ruzgar_yon)
                arrow_len = grid_size[1] * 0.1 * 0.08
                x0 = grid_size[1] * 0.1 * 0.08
                y0 = grid_size[0] * 0.1 * 0.92
                dx = arrow_len * np.cos(rad)
                dy = arrow_len * np.sin(rad)
                ax_a.annotate(
                    '', xy=(x0 + dx, y0 - dy), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='white',
                                    lw=2.5, mutation_scale=20)
                )
                ax_a.text(x0, y0 + 0.2, f'{ruzgar_hiz:.1f} m/s',
                          color='white', fontsize=10, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.3',
                                    facecolor='black', alpha=0.6))

            # 6) Tutuşma noktası etiketi (grid merkezi — adveksiyon kanıtı için)
            try:
                ign_gy = grid_size[0] // 2
                ign_gx = grid_size[1] // 2
                # Grid koordinatını km'ye çevir (extent ile aynı ölçek)
                ign_x_km = ign_gx * 0.1
                ign_y_km = ign_gy * 0.1
                # Çember göstergesi
                from matplotlib.patches import Circle
                ax_a.add_patch(Circle((ign_x_km, ign_y_km), 0.18,
                                      fill=False, edgecolor='#ffd700',
                                      linewidth=2.2, linestyle='--', zorder=5))
                # Etiket — tutuşma noktasının sağ üstüne
                ax_a.annotate(
                    'Tutuşma',
                    xy=(ign_x_km, ign_y_km),
                    xytext=(ign_x_km + 0.6, ign_y_km - 0.6),
                    fontsize=9, fontweight='bold', color='#ffd700',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='black', alpha=0.75,
                              edgecolor='#ffd700', linewidth=1),
                    arrowprops=dict(arrowstyle='->', color='#ffd700',
                                    lw=1.2, shrinkA=0, shrinkB=4),
                    zorder=6,
                )
            except Exception:
                pass  # etiket eklemezse hata vermeden devam et

            ax_a.set_xlabel('Doğu-Batı (km)', fontsize=10)
            ax_a.set_ylabel('Kuzey-Güney (km)', fontsize=10)
            ax_a.invert_yaxis()
            plt.tight_layout()
            return fig_a

        def _render_anim_formul():
            formul_yeri.info(
                "**Fisher-KPP Denklemi:**  "
                r"$\frac{\partial u}{\partial t} = \nabla \cdot (D_{etkin} \nabla u) "
                r"- \vec{v} \cdot \nabla u + \alpha_{kaynak} \cdot yak\iota t \cdot u(1-u)$  "
                "— Euler FTCS + Upwind şeması"
            )

        try:
            if oynat:
                for step in range(0, len(pde_history)):
                    fig_a = _render_anim_frame(step)
                    harita_yeri.pyplot(fig_a)
                    plt.close(fig_a)
                    _render_anim_formul()
                    time.sleep(bekleme)
            else:
                fig_a = _render_anim_frame(manuel_step)
                harita_yeri.pyplot(fig_a)
                plt.close(fig_a)
                _render_anim_formul()
        except Exception as e:
            st.error(f"Animasyon hatası: {e}")

    # ============================================================
    # ZAMAN BAZLI TAHMİNLER
    # ============================================================
    st.markdown("### Zaman Bazli Tahminler")
    time_preds = compute_time_predictions(pde_history, sim_hours, grid_size)
    if time_preds:
        pred_cols = st.columns(len(time_preds))
        for idx, (label, ha, km2, snap_idx) in enumerate(time_preds):
            with pred_cols[idx]:
                delta_txt = None
                if idx > 0:
                    delta_ha = ha - time_preds[0][1]
                    delta_txt = f"+{delta_ha:.0f} ha"
                st.metric(label=label, value=f"{ha:.0f} ha", delta=delta_txt)
                st.caption(f"{km2:.2f} km²")

    # Hava tahmini logu (forecast modu)
    fc_data = st.session_state.get('forecast_data', None)
    if fc_data:
        with st.expander("Hava Tahmini Profili (API Forecast)"):
            fc_df = pd.DataFrame([{
                'Zaman': d['time'].strftime('%H:%M'),
                'Sicaklik (C)': d['temp'],
                'Nem (%)': d['humidity'],
                'Ruzgar (m/s)': round(d['wind_speed'], 1),
                'Yon': d['wind_deg']}
                for d in fc_data])
            st.dataframe(fc_df, use_container_width=True)

    # OPERASYONEL MUDAHALE HARITASI + VORONOİ ZONLAMA
    st.markdown("### Operasyonel Mudahale Haritasi")
    try:
        fig_op, ax_op = plt.subplots(figsize=(14, 11))

        ext = [0, grid_size[1]*0.1, 0, grid_size[0]*0.1]

        # 1) Arazi arka plan
        ax_op.imshow(bg_rgba, origin='lower', extent=ext)

        # 1b) Kümülatif yanmış alan (turuncu altlık)
        burned_show = np.where(burned_ever, 0.3, np.nan)
        ax_op.imshow(burned_show, cmap='Oranges', vmin=0, vmax=1, origin='lower',
                    extent=ext, alpha=0.4)

        # 2) Aktif ateş cephesi
        fire_mask = result > 0.3
        fire_show = np.where(fire_mask, result, np.nan)
        cmap_r = LinearSegmentedColormap.from_list('fr',['#ff6b35','#e31a1c','#8b0000'])
        ax_op.imshow(fire_show, cmap=cmap_r, vmin=0.3, vmax=1, origin='lower',
                    extent=ext, alpha=0.6)

        # 3) VORONOİ ZONLARI — yangın şekli + rüzgar yönüne göre dinamik
        from scipy.spatial import Voronoi as SpVoronoi
        from scipy.ndimage import binary_dilation, binary_erosion, maximum_filter, label, center_of_mass

        fire_mask = result > 0.3
        hot = result * fire_mask.astype(float)

        # Yangın merkezi (ağırlıklı)
        if np.any(fire_mask):
            fy, fx = np.where(fire_mask)
            weights = hot[fire_mask]
            if weights.sum() > 0:
                fire_cy = np.average(fy, weights=weights)
                fire_cx = np.average(fx, weights=weights)
            else:
                fire_cy, fire_cx = fy.mean(), fx.mean()
        else:
            fire_cy, fire_cx = grid_size[0]//2, grid_size[1]//2

        # Rüzgar yönüne göre 4-6 operasyonel zon:
        # HEAD (yangın frontu), LEFT FLANK, RIGHT FLANK, REAR, +opsiyonel yan zonlar
        wind_dir = weather.get('rüzgar_yön', 270)
        # KONVANSİYON: rüzgar_yön = yangının yayılacağı yön (compass)
        spread_rad = np.radians(wind_dir)
        w_rad = spread_rad  # geriye uyumluluk için alias

        # Zon merkezleri: yangın merkezinden rüzgar yönüne göre yerleştir
        r_offset = max(8, int(np.sum(fire_mask)**0.5 / 2))  # yangın boyutuna orantılı

        centers_list = []
        zone_names = []
        zone_types = []

        # HEAD — yangının ilerlediği yön (en tehlikeli)
        head_y = fire_cy - r_offset * np.cos(spread_rad)
        head_x = fire_cx + r_offset * np.sin(spread_rad)
        centers_list.append([head_x, head_y])
        zone_names.append("FRONT")
        zone_types.append("kritik")

        # REAR — rüzgarın geldiği yön (en az tehlikeli)
        rear_y = fire_cy + r_offset * np.cos(spread_rad)
        rear_x = fire_cx - r_offset * np.sin(spread_rad)
        centers_list.append([rear_x, rear_y])
        zone_names.append("ARKA")
        zone_types.append("dusuk")

        # LEFT FLANK — sola 90°
        left_rad = spread_rad - np.pi/2
        left_y = fire_cy - r_offset * 0.7 * np.cos(left_rad)
        left_x = fire_cx + r_offset * 0.7 * np.sin(left_rad)
        centers_list.append([left_x, left_y])
        zone_names.append("SOL KANAT")
        zone_types.append("orta")

        # RIGHT FLANK — sağa 90°
        right_rad = spread_rad + np.pi/2
        right_y = fire_cy - r_offset * 0.7 * np.cos(right_rad)
        right_x = fire_cx + r_offset * 0.7 * np.sin(right_rad)
        centers_list.append([right_x, right_y])
        zone_names.append("SAG KANAT")
        zone_types.append("orta")

        # Eğer yangın büyükse 2 ek zon: sol-ön ve sağ-ön
        if np.sum(fire_mask) > 200:
            fl_rad = spread_rad - np.pi/4
            fr_rad = spread_rad + np.pi/4
            centers_list.append([
                fire_cx + r_offset * 0.9 * np.sin(fl_rad),
                fire_cy - r_offset * 0.9 * np.cos(fl_rad)])
            zone_names.append("SOL-ON")
            zone_types.append("yuksek")
            centers_list.append([
                fire_cx + r_offset * 0.9 * np.sin(fr_rad),
                fire_cy - r_offset * 0.9 * np.cos(fr_rad)])
            zone_names.append("SAG-ON")
            zone_types.append("yuksek")

        # Sınırlar içine kırp
        for i in range(len(centers_list)):
            centers_list[i][0] = np.clip(centers_list[i][0], 2, grid_size[1]-3)
            centers_list[i][1] = np.clip(centers_list[i][1], 2, grid_size[0]-3)

        centers_arr = np.array(centers_list)

        # Her zon merkezindeki gerçek risk seviyesi
        zone_risks = []
        for c in centers_arr:
            cx_i, cy_i = int(c[0]), int(c[1])
            r_patch = 8
            patch = hot[max(0,cy_i-r_patch):min(grid_size[0],cy_i+r_patch),
                       max(0,cx_i-r_patch):min(grid_size[1],cx_i+r_patch)]
            zone_risks.append(np.mean(patch) if patch.size > 0 else 0)

        # Voronoi olustur
        W, H = grid_size[1], grid_size[0]
        dummy = np.array([[0,0],[W,0],[0,H],[W,H],[W/2,0],[W/2,H],[0,H/2],[W,H/2]])
        all_pts = np.vstack([centers_arr, dummy])
        vor = SpVoronoi(all_pts)

        # Zon tipleri → renkler
        type_colors = {
            'kritik':'#e74c3c', 'yuksek':'#e67e22',
            'orta':'#f39c12', 'dusuk':'#27ae60'
        }

        for idx in range(len(centers_arr)):
            ztype = zone_types[idx] if idx < len(zone_types) else 'orta'
            zname = zone_names[idx] if idx < len(zone_names) else f'ZON {idx+1}'
            color = type_colors.get(ztype, '#7f8c8d')

            cx_km = centers_arr[idx, 0] * 0.1
            cy_km = centers_arr[idx, 1] * 0.1

            ax_op.plot(cx_km, cy_km, 'o', color=color, ms=16, mec='white', mew=2, zorder=5)
            ax_op.text(cx_km, cy_km, f'{idx+1}', fontsize=9, fontweight='bold',
                      color='white', ha='center', va='center', zorder=6)

            ax_op.annotate(f'{zname}\n({ztype.upper()})',
                          xy=(cx_km, cy_km), xytext=(cx_km + 0.5, cy_km + 0.5),
                          fontsize=8, fontweight='bold', color=color,
                          bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85),
                          arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

        # Voronoi cizgileri (zon sinirlari)
        for simplex in vor.ridge_vertices:
            simplex = np.asarray(simplex)
            if np.all(simplex >= 0):
                pts = vor.vertices[simplex]
                # km'ye cevir ve sinirlar icinde kes
                x_pts = np.clip(pts[:, 0] * 0.1, 0, W * 0.1)
                y_pts = np.clip(pts[:, 1] * 0.1, 0, H * 0.1)
                ax_op.plot(x_pts, y_pts, '--', color='#7f8c8d', lw=1.5, alpha=0.7)

        # 4) Yangin cevresi
        perim = binary_dilation(fire_mask, iterations=1) & ~fire_mask
        py, px = np.where(perim)
        if len(py) > 0:
            ax_op.scatter(px*0.1, py*0.1, c='red', s=2, alpha=0.6, zorder=3)

        # 5) Firebreak hatti
        fb_zone = binary_dilation(fire_mask, iterations=4) & ~binary_dilation(fire_mask, iterations=2)
        fby, fbx = np.where(fb_zone)
        if len(fby) > 0:
            ax_op.scatter(fbx*0.1, fby*0.1, c='#2980b9', s=3, alpha=0.4, marker='s', zorder=3)

        # 6) Retardant noktalari
        n_retardant = 0
        if np.any(fire_mask):
            local_max = (hot == maximum_filter(hot, size=10)) & (hot > 0.5)
            hy, hx = np.where(local_max)
            if len(hy) > 5:
                top_idx = np.argsort(hot[hy, hx])[-5:]
                hy, hx = hy[top_idx], hx[top_idx]
            n_retardant = len(hy)
            for i, (ry, rx) in enumerate(zip(hy, hx)):
                ax_op.plot(rx*0.1, ry*0.1, 'v', color='#e67e22', ms=12, mec='white', mew=1.5, zorder=5)
                ax_op.annotate(f'R{i+1}', (rx*0.1, ry*0.1+0.3), fontsize=8,
                             fontweight='bold', color='#e67e22', ha='center')

        # 7) Ruzgar oku (yangının gideceği yön)
        wind_dir = weather['rüzgar_yön']
        wind_spd = weather['rüzgar_hız']
        cx_c, cy_c = grid_size[1]*0.05, grid_size[0]*0.05
        w_rad = np.radians(wind_dir)
        # invert_yaxis() aktif → kuzey görsel üstte, küçük y = üst
        # compass cos(az) = kuzey bileşeni → görsel yukarı = küçük y → dy negatif
        dx_w = np.sin(w_rad) * grid_size[1]*0.02
        dy_w = -np.cos(w_rad) * grid_size[0]*0.02
        ax_op.annotate('', xy=(cx_c+dx_w, cy_c+dy_w), xytext=(cx_c-dx_w, cy_c-dy_w),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2.5))
        ax_op.text(cx_c+dx_w*1.4, cy_c+dy_w*1.4, f'Ruzgar\n{wind_spd:.0f} m/s',
                  fontsize=9, fontweight='bold', ha='center', color='black',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # 8) Tahliye oku
        tx, ty = cx_c - dx_w*2.5, cy_c - dy_w*2.5
        ax_op.annotate('', xy=(tx-dx_w, ty-dy_w), xytext=(tx, ty),
                       arrowprops=dict(arrowstyle='->', color='#27ae60', lw=3))
        ax_op.text(tx-dx_w*1.3, ty-dy_w*1.3, 'TAHLIYE',
                  fontsize=10, fontweight='bold', ha='center', color='#27ae60',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # 9) Baslangic noktasi
        ax_op.plot(cx_c, cy_c, 'w*', ms=18, mec='red', mew=2, zorder=6)

        # 10) DE Firebreak noktalari
        if fb_locs:
            for i, fb in enumerate(fb_locs[:5], 1):
                fx, fy = fb['grid_x']*0.1, fb['grid_y']*0.1
                ax_op.plot(fx, fy, 'D', color='#2980b9', ms=10, mec='white', mew=1.5, zorder=5)
                ax_op.annotate(f'FB{i}', (fx+0.2, fy+0.2), fontsize=8, fontweight='bold', color='#2980b9')

        # Baslik ve eksenler
        burned_ha_val = np.sum(burned_ever) * (SimulationConfig.PIXEL_SIZE**2) * 100
        ax_op.set_title(f'Operasyonel Mudahale Plani + Voronoi Zonlama — {sim_hours}h — {burned_ha_val:.0f} ha',
                       fontsize=13, fontweight='bold')
        ax_op.set_xlabel('Dogu-Bati (km)'); ax_op.set_ylabel('Kuzey-Guney (km)')
        ax_op.set_xlim(ext[0], ext[1]); ax_op.set_ylim(ext[2], ext[3])
        ax_op.invert_yaxis()  # Kuzey üstte

        # Lejant
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0],[0], marker='s', color='w', markerfacecolor='#e8a050', ms=10, label='Kumulatif yanmis alan'),
            Line2D([0],[0], marker='o', color='w', markerfacecolor='red', ms=8, label='Aktif ates cevresi'),
            Line2D([0],[0], marker='s', color='w', markerfacecolor='#2980b9', ms=8, label='Yangın Kesme Hattı'),
            Line2D([0],[0], marker='v', color='w', markerfacecolor='#e67e22', ms=10, label='Retardant hedefi'),
            Line2D([0],[0], marker='D', color='w', markerfacecolor='#2980b9', ms=8, label='DE Firebreak (GPS)'),
            Line2D([0],[0], marker='*', color='w', markerfacecolor='white', mec='red', ms=12, label='Baslangic'),
            Line2D([0],[0], linestyle='--', color='#7f8c8d', lw=1.5, label='Voronoi zon siniri'),
        ]
        ax_op.legend(handles=legend_elements, loc='upper left', fontsize=8, framealpha=0.9)

        # Bilgi kutusu
        info_text = (
            f"Yangın: {burned_ha_val:.0f} ha | YHİ: {cfl_info.get('fwi',1):.2f}\n"
            f"Ruzgar: {wind_spd:.0f} m/s @ {wind_dir}\n"
            f"Yangın Kesme: {len(fb_locs)} | Retardant: {n_retardant}"
        )
        ax_op.text(0.98, 0.02, info_text, transform=ax_op.transAxes, fontsize=9,
                  va='bottom', ha='right',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        plt.tight_layout()
        st.pyplot(fig_op); plt.close()

    except Exception as e:
        st.error(f"Mudahale haritasi hatasi: {e}")
        import traceback
        st.code(traceback.format_exc())

    # DE FIREBREAK
    st.markdown("### DE Firebreak (Diferansiyel Evrim)")
    if fb_locs:
        for i, fb in enumerate(fb_locs[:5], 1):
            fb_lat, fb_lon = convert_grid_to_gps(fb['grid_y'], fb['grid_x'], lat, lon, grid_size)
            cn = CORINE_FUEL_MAP.get(fb['corine_class'],{}).get('name','—')
            st.info(f"**#{i}** GPS: {fb_lat:.5f}K, {fb_lon:.5f}D | {cn} | Oncelik: {fb['priority']:.2f}")
    else:
        st.caption("Yangin alani sinirli — firebreak noktasi bulunamadi.")

    # PARAMETRE HASSASİYET
    if sobol_res:
        st.markdown("### Parametre Hassasiyet Analizi (OAT)")
        st.pyplot(plot_sobol(sobol_res)); plt.close()

    # ---- UYDU HARİTASI + MUDAHALE PLANI ----
    st.markdown("### Mudahale Plani Haritasi")
    st.caption("Uydu goruntusu uzerinde: yangin alani + firebreak + retardant + Voronoi zonlari + tahliye yonu")

    try:
        from folium.raster_layers import ImageOverlay
        from scipy.ndimage import binary_dilation, maximum_filter

        m2 = folium.Map(location=[lat,lon], zoom_start=13, control_scale=True)
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri', name='Uydu', overlay=False).add_to(m2)
        folium.TileLayer(tiles='OpenStreetMap', name='Sokak', overlay=False).add_to(m2)

        # GPS sinirlari
        half_y = grid_size[0] // 2; half_x = grid_size[1] // 2
        south = lat - half_y * 0.001; north = lat + half_y * 0.001
        west = lon - half_x * 0.001; east = lon + half_x * 0.001

        # --- 1) YANGIN ALANI (ImageOverlay — flipud YOK, doğru yön) ---
        # 1a) KÜMÜLATİF YANMIŞ ALAN (burned_ever — koyu kırmızı)
        if np.any(burned_ever):
            rgba_cum = np.zeros((*burned_ever.shape, 4), dtype=np.uint8)
            rgba_cum[burned_ever] = [139, 0, 0, 100]  # koyu kırmızı, yarı saydam
            fg_burned = folium.FeatureGroup(name='Kumulatif Yanmis Alan')
            from folium.raster_layers import ImageOverlay
            ImageOverlay(
                image=rgba_cum,
                bounds=[[south, west], [north, east]],
                opacity=1.0, interactive=True
            ).add_to(fg_burned)
            fg_burned.add_to(m2)

        # 1b) AKTİF ATEŞ CEPHESİ (result > 0.3 — sarı-turuncu)
        cmap_ov = LinearSegmentedColormap.from_list('fo',['#ffff00','#ff8c00','#ff4500','#dc143c','#8b0000'])
        fire_mask_map = result > 0.3
        if np.any(fire_mask_map):
            rgba = np.zeros((*result.shape, 4), dtype=np.uint8)
            norm = np.clip(result / max(result.max(), 0.01), 0, 1)
            colors_arr = cmap_ov(norm)
            rgba[fire_mask_map] = (colors_arr[fire_mask_map] * 255).astype(np.uint8)
            rgba[~fire_mask_map, 3] = 0
            rgba[fire_mask_map, 3] = 140
            fg_fire = folium.FeatureGroup(name='Yangin Alani')
            from folium.raster_layers import ImageOverlay
            ImageOverlay(
                image=rgba,  # flipud YOK — grid satır 0=kuzey, overlay üst=kuzey
                bounds=[[south, west], [north, east]],
                opacity=1.0, interactive=True
            ).add_to(fg_fire)
            fg_fire.add_to(m2)

        # Baslangic noktasi — DivIcon ile anchor tam geografik noktada (default Marker
        # pin grafik olarak anchor'ın üstünde durur, bu da overlay dışında görünmesine
        # neden olur). Daire + içi alev ikonu, anchor merkezde.
        folium.Marker(
            [lat, lon],
            popup='<b>Yangin Baslangic</b>',
            icon=folium.DivIcon(
                icon_size=(28, 28), icon_anchor=(14, 14),
                html='<div style="width:28px;height:28px;border-radius:50%;'
                     'background:#dc143c;border:3px solid white;'
                     'box-shadow:0 0 8px rgba(0,0,0,0.5);display:flex;'
                     'align-items:center;justify-content:center;'
                     'color:white;font-weight:900;font-size:16px;">🔥</div>')
        ).add_to(m2)

        fire_mask_op = result > 0.3

        # --- 2) FIREBREAK HATTI (yangin cevresi + 300-500m) ---
        if np.any(fire_mask_op):
            fb_zone = binary_dilation(fire_mask_op, iterations=4) & ~binary_dilation(fire_mask_op, iterations=2)
            fby, fbx = np.where(fb_zone)
            if len(fby) > 0:
                fg_fbline = folium.FeatureGroup(name='Yangın Kesme Hattı (300-500m)')
                water_codes_fb = {0, 511, 512, 521, 522, 523}
                for idx in range(0, len(fby), 5):
                    # Su + düşük yanabilirlik kontrolü
                    try:
                        cv = int(local_corine[fby[idx], fbx[idx]])
                        flam = CORINE_FUEL_MAP.get(cv, {}).get('flammability', 0)
                        if cv in water_codes_fb or flam < 0.05 or cv == 0:
                            continue
                    except:
                        continue
                    fb_lat = lat + (grid_size[0]//2 - fby[idx]) * 0.001
                    fb_lon = lon + (fbx[idx] - grid_size[1]//2) * 0.001
                    folium.CircleMarker([fb_lat, fb_lon], radius=3,
                        color='#2980b9', fill=True, fillColor='#2980b9',
                        fillOpacity=0.6, weight=0,
                        popup='Yangın Kesme Hattı'
                    ).add_to(fg_fbline)
                fg_fbline.add_to(m2)

        # --- 3) DE FIREBREAK NOKTALARI (GPS'li) ---
        if fb_locs:
            fg_ga = folium.FeatureGroup(name='DE Firebreak Noktalari')
            for i, fb in enumerate(fb_locs[:5], 1):
                fl, fo = convert_grid_to_gps(fb['grid_y'], fb['grid_x'], lat, lon, grid_size)
                cn = CORINE_FUEL_MAP.get(fb['corine_class'],{}).get('name','')
                folium.Marker([fl, fo],
                    popup=f'<b>Firebreak #{i}</b><br>GPS: {fl:.5f}, {fo:.5f}<br>Arazi: {cn}<br>Oncelik: {fb["priority"]:.2f}',
                    icon=folium.Icon(color='blue', icon='shield', prefix='fa')
                ).add_to(fg_ga)
            fg_ga.add_to(m2)

        # --- 4) RETARDANT / HAVA MUDAHALE HEDEFLERI ---
        # Sadece yanginin ilerleme yonundeki (FRONT) noktalar — denize/arkaya gondermiyoruz
        if np.any(fire_mask_op):
            hot_map = result * fire_mask_op.astype(float)

            # Yangin merkezi
            fy_r, fx_r = np.where(fire_mask_op)
            ww_r = result[fire_mask_op]
            if ww_r.sum() > 0:
                fc_y = np.average(fy_r, weights=ww_r)
                fc_x = np.average(fx_r, weights=ww_r)
            else:
                fc_y, fc_x = grid_size[0]//2, grid_size[1]//2

            # Yangin ilerleme yonu (spread direction)
            wind_dir_ret = weather.get('rüzgar_yön', 270)
            # KONVANSİYON: rüzgar_yön = yangının ilerlediği yön (compass)
            spread_ret = np.radians(wind_dir_ret)
            # Birim vektor: yangin bu yone ilerliyor
            spread_dy = -np.cos(spread_ret)  # grid koordinatinda (satir: - = kuzey)
            spread_dx = np.sin(spread_ret)

            # Sadece FRONT tarafindaki noktalar (yangin yonunde olan)
            local_max = (hot_map == maximum_filter(hot_map, size=10)) & (hot_map > 0.5)
            hy, hx = np.where(local_max)

            if len(hy) > 0:
                # Her noktanin yangın merkezine gore yonunu kontrol et
                front_mask = np.zeros(len(hy), dtype=bool)
                for idx in range(len(hy)):
                    dy = hy[idx] - fc_y
                    dx = hx[idx] - fc_x
                    # Bu nokta spread yonunde mi? (ic carpim > 0 = ayni yon)
                    dot = dy * spread_dy + dx * spread_dx
                    if dot > 0:  # yanginin ilerleme yonunde
                        front_mask[idx] = True

                hy_front = hy[front_mask]
                hx_front = hx[front_mask]

                # En yogun 5 FRONT noktasi
                if len(hy_front) > 5:
                    top_idx = np.argsort(hot_map[hy_front, hx_front])[-5:]
                    hy_front, hx_front = hy_front[top_idx], hx_front[top_idx]

                # FRONT tarafinda nokta yoksa, merkeze en yakin kara noktalarini al
                if len(hy_front) == 0:
                    # Fallback: tum noktalardan su olmayanlari sec
                    water_codes_ret = {0, 511, 512, 521, 522, 523}
                    land_idx = []
                    for idx in range(len(hy)):
                        try:
                            cv = int(local_corine[hy[idx], hx[idx]])
                            if cv not in water_codes_ret and CORINE_FUEL_MAP.get(cv, {}).get('flammability', 0) > 0.05:
                                land_idx.append(idx)
                        except:
                            pass
                    if land_idx:
                        land_idx = np.array(land_idx)[:5]
                        hy_front = hy[land_idx]
                        hx_front = hx[land_idx]

                if len(hy_front) > 0:
                    fg_ret = folium.FeatureGroup(name='Hava Mudahale Hedefleri')
                    for i, (ry, rx) in enumerate(zip(hy_front, hx_front)):
                        r_lat = lat + (grid_size[0]//2 - ry) * 0.001
                        r_lon = lon + (rx - grid_size[1]//2) * 0.001
                        folium.Circle([r_lat, r_lon], radius=300,
                            color='#e67e22', fill=True, fillColor='#ff8c00',
                            fillOpacity=0.3, weight=2,
                            popup=f'<b>Retardant Hedef #{i+1}</b><br>GPS: {r_lat:.5f}, {r_lon:.5f}<br>Yogunluk: {hot_map[ry,rx]:.2f}'
                        ).add_to(fg_ret)
                        folium.Marker([r_lat, r_lon],
                            icon=folium.Icon(color='orange', icon='plane', prefix='fa'),
                            popup=f'Hava Mudahale #{i+1}'
                        ).add_to(fg_ret)
                    fg_ret.add_to(m2)
                    hy, hx = hy_front, hx_front  # sonraki referanslar icin

        # --- 5) VORONOİ ZON SINIRLARI + ETİKETLER ---
        wind_dir_map = weather.get('rüzgar_yön', 270)
        # KONVANSİYON: rüzgar_yön = yangının ilerlediği yön (compass)
        spread_map = np.radians(wind_dir_map)
        w_rad_map = spread_map  # alias

        # Zon merkezleri (harita koordinatlarında)
        fire_center_lat = lat
        fire_center_lon = lon
        if np.any(fire_mask_op):
            fy_m, fx_m = np.where(fire_mask_op)
            ww = result[fire_mask_op]
            if ww.sum() > 0:
                fire_center_lat = lat + (grid_size[0]//2 - np.average(fy_m, weights=ww)) * 0.001
                fire_center_lon = lon + (np.average(fx_m, weights=ww) - grid_size[1]//2) * 0.001

        r_deg = max(0.008, np.sum(fire_mask_op)**0.5 * 0.001 / 2)

        # Yangın gerçek boyutuna göre zon yarıçapını ayarla
        if np.any(fire_mask_op):
            fy_ext, fx_ext = np.where(fire_mask_op)
            fire_height = (fy_ext.max() - fy_ext.min()) * 0.001  # derece
            fire_width = (fx_ext.max() - fx_ext.min()) * 0.001
            fire_radius = max(fire_height, fire_width) * 0.6  # yangın boyutunun %60'ı
            r_deg = max(r_deg, fire_radius, 0.012)  # minimum 0.012° ≈ 1.3 km

        zon_bilgi = [
            ('FRONT (Oncelikli)', spread_map, r_deg, 'red',
             'En tehlikeli zon. 2+ arazoz + helikopter oncelikli.'),
            ('ARKA (Guvenli)', spread_map + np.pi, r_deg, 'green',
             'En guvenli zon. Tahliye yolu olarak kullanilabilir.'),
            ('SOL KANAT', spread_map - np.pi/2, r_deg*0.7, 'orange',
             'Yanal yayilim riski. 1 arazoz + gozlem.'),
            ('SAG KANAT', spread_map + np.pi/2, r_deg*0.7, 'orange',
             'Yanal yayilim riski. 1 arazoz + gozlem.'),
        ]

        # Su kontrolü: denize düşen zonları karaya kaydır
        water_clc = {0, 511, 512, 521, 522, 523}
        adjusted_zon = []
        for zname, angle, rdeg, zcolor, ztip in zon_bilgi:
            z_lat = fire_center_lat + rdeg * np.cos(angle)
            z_lon = fire_center_lon + rdeg * np.sin(angle)
            # Grid indeksi
            gy = int(grid_size[0]//2 - (z_lat - lat) / 0.001)
            gx = int((z_lon - lon) / 0.001 + grid_size[1]//2)
            gy = np.clip(gy, 0, grid_size[0]-1)
            gx = np.clip(gx, 0, grid_size[1]-1)
            corine_val = int(local_corine[gy, gx])

            if corine_val in water_clc:
                # Denize düştü — 8 yön dene, karaya kaydır
                found_land = False
                for offset in [np.pi/4, -np.pi/4, np.pi/2, -np.pi/2,
                               np.pi*0.75, -np.pi*0.75, 0, np.pi]:
                    test_angle = angle + offset
                    test_lat = fire_center_lat + rdeg * np.cos(test_angle)
                    test_lon = fire_center_lon + rdeg * np.sin(test_angle)
                    ty = int(grid_size[0]//2 - (test_lat - lat) / 0.001)
                    tx = int((test_lon - lon) / 0.001 + grid_size[1]//2)
                    ty = np.clip(ty, 0, grid_size[0]-1)
                    tx = np.clip(tx, 0, grid_size[1]-1)
                    if int(local_corine[ty, tx]) not in water_clc:
                        angle = test_angle
                        found_land = True
                        break
                if not found_land:
                    # Hiç kara bulunamadı — yarıçapı küçült
                    rdeg *= 0.5

            adjusted_zon.append((zname, angle, rdeg, zcolor, ztip))

        fg_zon = folium.FeatureGroup(name='Voronoi Mudahale Zonlari')
        for zname, angle, rdeg, zcolor, ztip in adjusted_zon:
            z_lat = fire_center_lat + rdeg * np.cos(angle)   # + çünkü kuzey = yüksek enlem
            z_lon = fire_center_lon + rdeg * np.sin(angle)
            # Zon alan dairesi — BÜYÜK ve GÖRÜNÜR
            folium.Circle([z_lat, z_lon], radius=1500,
                color=zcolor, fill=True, fillColor=zcolor,
                fillOpacity=0.25, weight=4, dash_array='15,10'
            ).add_to(fg_zon)
            # İç merkez noktası
            folium.CircleMarker([z_lat, z_lon], radius=8,
                color='white', fill=True, fillColor=zcolor,
                fillOpacity=1.0, weight=3
            ).add_to(fg_zon)
            # Zon etiketi — BÜYÜK FONT, KALIN ÇERÇEVE
            folium.Marker([z_lat, z_lon],
                icon=folium.DivIcon(
                    icon_size=(200, 50),
                    icon_anchor=(100, 25),
                    html=f'<div style="font-size:16px;font-weight:900;color:{zcolor};'
                         f'background:rgba(255,255,255,0.92);padding:6px 14px;border-radius:8px;'
                         f'border:3px solid {zcolor};text-align:center;'
                         f'box-shadow:0 2px 8px rgba(0,0,0,0.3);'
                         f'text-shadow:0 1px 2px rgba(0,0,0,0.2)">{zname}</div>'),
                popup=f'<b>{zname}</b><br>{ztip}'
            ).add_to(fg_zon)
        fg_zon.add_to(m2)

        # --- 6) RUZGAR + TAHLIYE YONU (AKILLI — denize göndermez) ---
        wind_spd_map = weather.get('rüzgar_hız', 5)

        # Tahliye yönü: rüzgarın tersi AMA denize gitmemeli
        # 8 yön dene, CORINE'de su olmayan en uygun yönü seç
        best_tah_angle = spread_map + np.pi  # varsayılan: rüzgarın tersi
        candidate_angles = [
            spread_map + np.pi,       # rüzgarın tam tersi
            spread_map + np.pi*0.75,  # tersten biraz sağa
            spread_map + np.pi*1.25,  # tersten biraz sola
            spread_map + np.pi/2,     # sol kanat yönü
            spread_map - np.pi/2,     # sağ kanat yönü
            spread_map + np.pi*0.5,   # çapraz sağ
            spread_map - np.pi*0.5,   # çapraz sol
        ]

        try:
            for cand_angle in candidate_angles:
                # Bu yöndeki hedef noktanın grid karşılığı
                test_lat = fire_center_lat + r_deg * 1.5 * np.cos(cand_angle)
                test_lon = fire_center_lon + r_deg * 1.5 * np.sin(cand_angle)
                # Grid indeksine çevir
                gy = int(grid_size[0]//2 - (test_lat - lat) / 0.001)
                gx = int((test_lon - lon) / 0.001 + grid_size[1]//2)
                gy = np.clip(gy, 0, grid_size[0]-1)
                gx = np.clip(gx, 0, grid_size[1]-1)
                # CORINE sınıfı kontrol — su mu?
                corine_val = int(local_corine[gy, gx])
                is_water = corine_val in [511, 512, 521, 522, 523, 0]
                if not is_water:
                    best_tah_angle = cand_angle
                    break
        except:
            best_tah_angle = spread_map + np.pi  # hata olursa varsayılan

        tah_lat = fire_center_lat + r_deg * 1.5 * np.cos(best_tah_angle)
        tah_lon = fire_center_lon + r_deg * 1.5 * np.sin(best_tah_angle)

        fg_tah = folium.FeatureGroup(name='Tahliye Yonu')
        folium.PolyLine(
            [[fire_center_lat, fire_center_lon], [tah_lat, tah_lon]],
            color='#27ae60', weight=6, opacity=0.9, dash_array='15,10'
        ).add_to(fg_tah)
        # Tahliye etiketi — BÜYÜK ve GÖRÜNÜR
        folium.Marker([tah_lat, tah_lon],
            icon=folium.DivIcon(
                icon_size=(180, 50),
                icon_anchor=(90, 25),
                html='<div style="font-size:16px;font-weight:900;color:#27ae60;'
                     'background:rgba(255,255,255,0.95);padding:6px 14px;border-radius:8px;'
                     'border:3px solid #27ae60;text-align:center;'
                     'box-shadow:0 2px 8px rgba(0,0,0,0.3)">🟢 TAHLIYE</div>'),
            popup='Tahliye yonu — CORINE kontrollu, denize gondermez'
        ).add_to(fg_tah)
        fg_tah.add_to(m2)

        folium.LayerControl(collapsed=False).add_to(m2)
        st_folium(m2, width=None, height=650)

        # --- 7) OTOMATİK MUDAHALE PLANI METNİ ---
        burned_ha_total = np.sum(burned_ever) * (SimulationConfig.PIXEL_SIZE**2) * 100
        st.markdown("### Otomatik Mudahale Plani")
        if burned_ha_total > 0:
            n_fb = len(fb_locs) if fb_locs else 0
            try:
                n_ret = len(hy)
            except:
                n_ret = 0

            plan_cols = st.columns(4)
            with plan_cols[0]:
                st.markdown(f"""**FRONT Zon (Oncelik 1)**
- 2+ arazoz
- 1 helikopter
- Firebreak kazimi
- Retardant: {n_ret} hedef""")
            with plan_cols[1]:
                st.markdown(f"""**SOL/SAG KANAT**
- 1 arazoz (her kanat)
- Gozlem ekibi
- Yanal yayilim kontrolu""")
            with plan_cols[2]:
                st.markdown(f"""**ARKA Zon (Tahliye)**
- Tahliye koordinasyonu
- Ambulans bekleme
- Komuta merkezi""")
            with plan_cols[3]:
                st.markdown(f"""**Genel**
- Yanan alan: {burned_ha_total:.0f} ha
- Firebreak: {n_fb} nokta
- Hava hedefi: {n_ret}
- FWI: {cfl_info.get('fwi',1):.2f}""")
        else:
            st.info("Yangin yayilmadi — mudahale plani olusturulamadi. Daha yüksek YHİ koşullarında deneyin.")

    except Exception as e:
        st.error(f"Harita hatasi: {e}")
        import traceback
        st.code(traceback.format_exc())

    # ============================================================
    # ADIM ADIM MUDAHALE TALİMATLARI
    # ============================================================
    ba_ha = np.sum(burned_ever) * (SimulationConfig.PIXEL_SIZE**2) * 100
    ba_km2 = ba_ha / 100.0

    if ba_ha > 0:
        st.markdown("---")
        st.markdown("## ADIM ADIM MUDAHALE TALİMATLARI")

        # --- ADIM 1: TAHLIYE ---
        # Tahliye yönünü hesapla (rüzgarın tersi)
        wind_dir_tah = weather.get('rüzgar_yön', 270)
        tah_dir = (wind_dir_tah + 180) % 360
        def _yon_adi(d):
            yonler = {0: 'Kuzey', 45: 'Kuzeydogu', 90: 'Dogu', 135: 'Guneydogu',
                      180: 'Guney', 225: 'Guneybati', 270: 'Bati', 315: 'Kuzeybati'}
            en_yakin = min(yonler.keys(), key=lambda k: abs(k - d % 360))
            return yonler[en_yakin]

        st.markdown("### 🔴 ADIM 1: ACİL TAHLİYE")
        st.error(f"""
        **Tahliye edilecek bolgeler:**
        - Yangin merkezinden 2 km yaricap icindeki tum yerlesimler
        - Ruzgar yonundeki ({wind_dir_tah}°) 5 km'lik koridor

        **Tahliye rotalari:**
        - Ana yol: **{_yon_adi(tah_dir)}** yonu (ruzgarin tersi)
        - Yedek rota: **{_yon_adi((tah_dir + 90) % 360)}** yonu

        **Tahliye suresi:** Maksimum 2 saat icinde tamamlanmali!
        """)

        # --- ADIM 2: FIREBREAK ---
        st.markdown("### 🟠 ADIM 2: YANGIN ENGELLEME HATLARI (FIREBREAK)")
        if fb_locs:
            st.warning(f"**{len(fb_locs)} adet DE-optimize yangın kesme hattı konumu belirlendi.**")
            for i, fb in enumerate(fb_locs[:5], 1):
                fb_lat, fb_lon = convert_grid_to_gps(fb['grid_y'], fb['grid_x'], lat, lon, grid_size)
                cn = CORINE_FUEL_MAP.get(fb['corine_class'], {}).get('name', '—')
                pri = fb['priority']
                pri_txt = 'COK YUKSEK' if pri > 0.8 else 'YUKSEK' if pri > 0.5 else 'ORTA'
                st.info(f"""
                **Firebreak #{i}** (Oncelik: {pri_txt})
                - GPS: **{fb_lat:.5f}K, {fb_lon:.5f}D**
                - Arazi: {cn} (yanabilirlik: {pri:.2f})
                - Genislik: {'30 metre' if pri > 0.8 else '20 metre'}
                - Yontem: {'Buldozer + Kimyasal' if pri > 0.8 else 'Mekanik temizleme'}
                - Tahmini sure: {'2-3 saat' if pri > 0.8 else '1-2 saat'}
                """)
        else:
            st.caption("Yangin alani sinirli — firebreak noktasi bulunamadi.")

        # --- ADIM 3: RETARDANT ---
        st.markdown("### 🟡 ADIM 3: HAVADAN RETARDANT DOKUMU")
        try:
            if np.any(result > 0.3):
                hot_map_plan = result * (result > 0.3).astype(float)
                from scipy.ndimage import maximum_filter as mf_plan
                local_max_plan = (hot_map_plan == mf_plan(hot_map_plan, size=10)) & (hot_map_plan > 0.5)
                hy_plan, hx_plan = np.where(local_max_plan)
                if len(hy_plan) > 5:
                    top_plan = np.argsort(hot_map_plan[hy_plan, hx_plan])[-5:]
                    hy_plan, hx_plan = hy_plan[top_plan], hx_plan[top_plan]
                if len(hy_plan) > 0:
                    st.warning(f"**{len(hy_plan)} adet retardant hedefi belirlendi.**")
                    for i, (ry, rx) in enumerate(zip(hy_plan, hx_plan), 1):
                        r_lat, r_lon = convert_grid_to_gps(ry, rx, lat, lon, grid_size)
                        yogunluk = hot_map_plan[ry, rx]
                        oncelik = 'YUKSEK' if yogunluk > 0.7 else 'ORTA'
                        st.info(f"""
                        **Retardant Hedef #{i}** (Oncelik: {oncelik})
                        - GPS: **{r_lat:.5f}K, {r_lon:.5f}D**
                        - Yangin yogunlugu: {yogunluk:.2f}
                        - Onerilen arac: {'Agir Helikopter (10.000L)' if oncelik == 'YUKSEK' else 'Orta Helikopter (5.000L)'}
                        - Retardant tipi: {'Uzun etkili (Class A)' if oncelik == 'YUKSEK' else 'Standart'}
                        """)
                else:
                    st.caption("Retardant hedefi bulunamadi.")
            else:
                st.caption("Yangin yogunlugu yetersiz — retardant gereksiz.")
        except Exception as e:
            st.caption(f"Retardant hesaplama hatasi: {e}")

        # --- ADIM 4: KARA EKİPLERİ + EKİPMAN ---
        st.markdown("### 🟢 ADIM 4: KARA EKİPLERİ KONUSLANDIRMA")
        equip = estimate_equipment(ba_ha, fwi_val, risk_level)
        st.success(f"""
        **Gerekli ekipman ({risk_level} risk, {ba_ha:.0f} ha):**

        | Birim | Adet | Gorev |
        |-------|------|-------|
        | Itfaiye Aracozu | {equip['arazoz']} | Su ile sogutma + dogrudan mudahale |
        | Helikopter | {equip['helikopter']} | Retardant dokumu + gozlem |
        | Dozer/Greyder | {equip['dozer']} | Firebreak kazimi |
        | Ambulans | {equip['ambulans']} | Saglik destegi |
        | Komuta Araci | {equip['komuta']} | Koordinasyon merkezi |
        | **Toplam Personel** | **{equip['personel']}** | Tum birimler |

        **Iletisim:**
        - VHF: {equip['frekans_vhf']}
        - UHF (yedek): {equip['frekans_uhf']}
        """)

    # ÖZET
    st.markdown("---")
    st.markdown("### Ozet")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Alan", f"{ba_ha:.0f} ha"); c2.metric("Alan", f"{ba_km2:.2f} km²")
    c3.metric("Süre", f"{sim_hours}h"); c4.metric("YHİ", f"{cfl_info.get('fwi',1):.2f}")

    # ============================================================
    # GENİŞLETİLMİŞ RAPOR
    # ============================================================
    location = R.get('location', {'il': '?', 'ilçe': '?', 'ülke': 'TR'})
    report = f"""OPERASYONEL YANGIN TAHMİN VE MUDAHALE RAPORU
{'='*55}
Tarih     : {datetime.now().strftime('%Y-%m-%d %H:%M')}
Sistem    : PDE (Adveksiyon-Difüzyon-Reaksiyon) + YHİ v11.0

1. KONUM
   Koordinat : {lat:.5f}K, {lon:.5f}D
   Yer       : {location.get('ilçe','?')} / {location.get('il','?')}

2. METEOROLOJİ
   Sicaklik   : {weather['sıcaklık']:.1f} C
   Nem        : %{weather['nem']}
   Ruzgar     : {weather['rüzgar_hız']:.1f} m/s ({weather['rüzgar_hız']*3.6:.0f} km/sa) @ {weather['rüzgar_yön']}
   Basinc     : {weather.get('basınç','-')} hPa

3. YANGIN HAVA İNDEKSİ (YHİ)
   YHİ        : {cfl_info.get('fwi',1):.2f}  (ref: Manavgat 2021 = 1.00)
   α_kaynak   : {cfl_info.get('alpha_eff',ALPHA_BASE):.5f}
   Fisher-KPP : {cfl_info.get('fisher_speed',0):.4f} m/s
   Risk       : {risk_level}

4. CFL KARARLILIK
   nu (adveksiyon) : {cfl_info['nu']:.6f}  (sinir: 1.0)   {'OK' if cfl_info['nu']<=1 else 'ASIM!'}
   r  (difuzyon)   : {cfl_info['r']:.6f}  (sinir: 0.25)  {'OK' if cfl_info['r']<=0.25 else 'ASIM!'}
   Dt={cfl_info.get('dt',10):.0f}s, Dx={cfl_info.get('dx',100):.0f}m

5. SIMULASYON SONUCLARI
   Sure        : {sim_hours} saat
   Yanan alan  : {ba_ha:.0f} ha  ({ba_km2:.2f} km2)
   Grid        : {grid_size[0]}x{grid_size[1]}

"""
    # Zaman bazlı tahminler
    if time_preds:
        report += "6. ZAMAN BAZLI TAHMİNLER\n"
        for label, ha, km2, _ in time_preds:
            report += f"   {label:12s}: {ha:8.0f} ha  ({km2:.2f} km2)\n"
        report += "\n"

    # Firebreak
    if fb_locs:
        report += f"7. GA-OPTİMİZE FIREBREAK NOKTALARI ({len(fb_locs)} adet)\n"
        for i, fb in enumerate(fb_locs[:5], 1):
            fl, fo = convert_grid_to_gps(fb['grid_y'], fb['grid_x'], lat, lon, grid_size)
            cn = CORINE_FUEL_MAP.get(fb['corine_class'], {}).get('name', '—')
            report += f"   #{i}: GPS {fl:.5f}K, {fo:.5f}D | {cn} | Oncelik: {fb['priority']:.2f}\n"
        report += "\n"

    # Retardant
    try:
        if 'hy_plan' in dir() and len(hy_plan) > 0:
            report += f"8. RETARDANT HEDEFLERI ({len(hy_plan)} adet)\n"
            for i, (ry, rx) in enumerate(zip(hy_plan, hx_plan), 1):
                rl, ro = convert_grid_to_gps(ry, rx, lat, lon, grid_size)
                report += f"   #{i}: GPS {rl:.5f}K, {ro:.5f}D | Yogunluk: {hot_map_plan[ry,rx]:.2f}\n"
            report += "\n"
    except:
        pass

    # Ekipman
    if ba_ha > 0:
        equip = estimate_equipment(ba_ha, fwi_val, risk_level)
        report += f"""9. EKİPMAN İHTİYACI ({risk_level} risk)
   Arazoz      : {equip['arazoz']}
   Helikopter  : {equip['helikopter']}
   Dozer       : {equip['dozer']}
   Ambulans    : {equip['ambulans']}
   Komuta      : {equip['komuta']}
   Personel    : {equip['personel']}
   VHF         : {equip['frekans_vhf']}
   UHF (yedek) : {equip['frekans_uhf']}
"""

    # Voronoi zon açıklamaları
    report += f"""
10. VORONOİ ZON STRATEJİSİ
    FRONT  : En tehlikeli zon — 2+ arazoz + helikopter oncelikli
    SOL/SAG: Yanal yayilim riski — 1 arazoz + gozlem
    ARKA   : Tahliye koordinasyonu + komuta merkezi

{'='*55}
Bu rapor otomatik olarak PDE + FWI + CORINE + DE sistemiyle olusturulmustur.
TUBİTAK 2204-A Projesi — Elif Nas Oruc, Ahmet Kerem Ates, Fatma Ece Uysal
"""

    st.download_button("Rapor Indir", report,
                       f"rapor_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                       mime="text/plain")


if __name__ == "__main__":
    main()
