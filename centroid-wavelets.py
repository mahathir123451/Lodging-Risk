#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wheat lodging risk centroid displacement vs NINO3.4 ENSO (wavelet, 2-8yr).
Lag-correlation r maps for two modes:
  - (ENSO=real, W=knn)  and  (ENSO=power, W=queen)
Each mode outputs 3 separate high-density panels for manual assembly:
  0_main : lag-correlation r map (RdBu) + p<0.05 dots + country boundaries
  1_hist : distribution of r with normal reference
  2_ts   : ENSO index time series (2-8 yr wavelet)
All 1200 dpi, English labels.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rasterio
import rasterio.features
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft
from scipy import stats as st
from collections import defaultdict

OUT_DPI = 1200
tif_dir    = r"H:\lodging forecast\centroid\output Winter"
shp_path   = r"H:\lodging forecast\centroid\APAC\APAC.shp"
sst_path   = r"H:\lodging forecast\Data\HadISST_sst.nc"
start_year, end_year = 1982, 2020
years = list(range(start_year, end_year + 1))
out_dir = r"H:\lodging forecast\centroid-wavelets"
os.makedirs(out_dir, exist_ok=True)
transformer = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)

TARGET = ["China","Japan","Mongolia","Korea,DPR","Korea Rep","Afghanistan","Bangladesh",
          "Bhutan","India","Maldives","Nepal","Pakistan","Sri Lanka","Brunei","Cambodia",
          "Indonesia","Laos","Malaysia","Myanmar (Burma)","Philippines","Singapore",
          "Thailand","Timor Leste","Vietnam","Australia","New Zealand","Fiji","Papua New Guinea",
          "Solomon Islands","Vanuatu","Kiribati","Marshall Islands","Nauru","Palau","Samoa",
          "Tonga","Tuvalu"]

# ================= load APAC boundaries =================
apac = gpd.read_file(shp_path)
if apac.crs is None:
    apac = apac.set_crs("EPSG:4326")
elif apac.crs.to_epsg() != 4326:
    apac = apac.to_crs("EPSG:4326")
apac['name'] = apac['CY_ENName'].astype(str).str.strip()
sel = apac[apac['name'].isin(TARGET)]
print(f"[INFO] matched target countries: {len(sel)}")
union_geom = sel.to_crs("EPSG:3395").geometry.union_all()

# ================= NINO3.4 wavelet (Morlet) =================
def morlet_power(ts, dt):
    n = len(ts); x = ts - np.mean(ts); dj, s0 = 0.25, 2*dt
    J = int(np.fix((np.log(n*dt/s0)/np.log(2))/dj))
    scales = s0*2**(np.arange(J+1)*dj)
    k = 2*np.pi*np.fft.fftfreq(n, dt); f = fft(x); k0 = 6.0
    W = np.zeros((len(scales), n), complex); period = np.zeros(len(scales))
    pos = k > 0
    for i, s in enumerate(scales):
        dau = np.sqrt(s*k[1]*n)*np.pi**(-0.25)*np.exp(-(s*k-k0)**2/2)*pos
        W[i] = ifft(f*dau)
        period[i] = s*4*np.pi/(k0+np.sqrt(2+k0**2))
    return period, W

ds = xr.open_dataset(sst_path)
nino = ds['sst'].where((ds.latitude>=-5)&(ds.latitude<=5)&
                       (ds.longitude>=-170)&(ds.longitude<=-120),drop=True)\
               .mean(dim=['latitude','longitude'])
tf = nino.time.values.astype('datetime64[M]').astype(int)/12 + 1970 + 0.5
v = nino.values.astype(float); ok = np.isfinite(v)
v = interp1d(tf[ok], v[ok], fill_value='extrapolate')(tf)
per, Wc = morlet_power(v - np.mean(v), 1/12)
band = (per>=2)&(per<=8)
print("[INFO] wavelet computed (2-8 yr band)")

# ================= reference grid =================
ref = rasterio.open(os.path.join(tif_dir, f"wheat_composite_risk_{start_year}.tif"))
H = ref.height; Wd = ref.width; transform = ref.transform
print(f"[INFO] ref raster: rows={H}, cols={Wd}")
yy, xx = np.meshgrid(np.arange(H), np.arange(Wd), indexing='ij')
xs = transform.c + (xx+0.5)*transform.a
ys = transform.f + (yy+0.5)*transform.e
lo, la = transformer.transform(xs.ravel(), ys.ravel())
lon_map = lo.reshape(H, Wd); lat_map = la.reshape(H, Wd)
del lo, la, xs, ys, xx, yy
union_mask = rasterio.features.geometry_mask([union_geom], transform=transform,
                                        invert=True, out_shape=(H, Wd))
print(f"[INFO] APAC valid cells={int(union_mask.sum())}")

# ================= core analysis functions =================
grid_deg = None
def cell_index(lon, lat):
    clon = int(np.floor((lon+180)/grid_deg)); clat = int(np.floor((lat+90)/grid_deg))
    return clat, clon

def compute_grid(gd):
    cxs = defaultdict(lambda: defaultdict(float)); cys = defaultdict(lambda: defaultdict(float))
    cw  = defaultdict(lambda: defaultdict(float))
    for year in years:
        fp = os.path.join(tif_dir, f"wheat_composite_risk_{year}.tif")
        if not os.path.exists(fp): continue
        with rasterio.open(fp) as src:
            data = src.read(1).astype(np.float32); nd = src.nodata
            if nd is not None and np.isfinite(nd): data[data==nd] = np.nan
            data = np.where(np.isfinite(data)&(data>0), data, np.nan)
        if data.shape != (H, Wd): data = data[:H, :Wd]
        valid = union_mask & np.isfinite(data) & (data>0)
        if np.sum(valid)==0: continue
        w = data[valid]; lns = lon_map[valid]; lts = lat_map[valid]
        for ww, lln, llt in zip(w, lns, lts):
            cid = cell_index(lln, llt)
            cxs[cid][year] += ww*lln; cys[cid][year] += ww*llt; cw[cid][year] += ww
    clon={}; clat={}; cyrs={}
    for cid in cw:
        ys = sorted(cw[cid].keys())
        clon[cid] = np.array([cxs[cid][y]/cw[cid][y] for y in ys])
        clat[cid] = np.array([cys[cid][y]/cw[cid][y] for y in ys])
        cyrs[cid] = np.array(ys)
    return clon, clat, cyrs

def to_disp(loa, laa):
    if len(loa) < 7: return None
    lat0 = np.deg2rad(np.mean(laa)); d = []
    for i in range(1, len(loa)):
        dlon = (loa[i]-loa[i-1])*111.32*np.cos(lat0)
        dlat = (laa[i]-laa[i-1])*110.574
        d.append(np.hypot(dlon, dlat))
    return np.array(d)

def lagpairs(disp_years, disp_vals, ens, lag):
    pairs = []
    for i, t in enumerate(disp_years):
        yp = t - lag
        if yp in ens: pairs.append((ens[yp], disp_vals[i]))
    if len(pairs) < 7: return None
    x = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs])
    if np.std(x)==0 or np.std(y)==0: return None
    r, pv = st.pearsonr(x, y)
    return r, pv

def build_rmap(clon, clat, cyrs, gd, lag, enso_dict):
    nr = int(180//gd); nc = int(360//gd)
    rmap = np.full((nr, nc), np.nan); pmap = np.full((nr, nc), np.nan)
    for cid in clon:
        r_, c_ = cid
        if len(clon[cid]) < 7: continue
        dp = to_disp(clon[cid], clat[cid])
        if dp is None: continue
        out = lagpairs(cyrs[cid][1:], dp, enso_dict, lag)
        if out is None: continue
        r, p = out
        if 0 <= r_ < rmap.shape[0] and 0 <= c_ < rmap.shape[1]:
            rmap[r_, c_] = r; pmap[r_, c_] = p
    return rmap, pmap

REGION_NOTE = ("Wheat belts: Huang-Huai-Hai Plain (N China), Indo-Gangetic Plain (S Asia), "
               "Murray-Darling Basin (S Australia)")

# ================= two modes, each -> 3 panels =================
SEL = [("real", "knn", 1, 0, "real-knn"),
       ("power","queen", 1, 0, "power-queen")]

for ENSO_MODE, W_MODE, gd, lag, tag in SEL:
    grid_deg = gd
    print(f"\n=== {tag}: ENSO={ENSO_MODE}, grid={gd}deg, lag={lag} ===")
    clon, clat, cyrs = compute_grid(gd)

    # ENSO index for this mode
    if ENSO_MODE == "power":
        ptime = (np.abs(Wc[band])**2).mean(axis=0)
    else:
        ptime = Wc[band].real.mean(axis=0)
    pyears = np.floor(tf).astype(int)
    pdf = pd.DataFrame({'y': pyears, 'p': ptime})
    pdf = pdf[(pdf['y']>=1982)&(pdf['y']<=2020)]
    enso_series = pdf.groupby('y')['p'].mean()
    ens_years = enso_series.index.values
    ens_vals  = enso_series.values
    enso_dict = enso_series.to_dict()

    rmap, pmap = build_rmap(clon, clat, cyrs, gd, lag, enso_dict)
    r_vals = rmap[np.isfinite(rmap)]
    sig_cnt = int(((pmap<0.05)&np.isfinite(pmap)).sum())
    print(f"    valid cells={len(r_vals)}, significant(p<0.05)={sig_cnt}")

    # ---- panel 0: main r map ----
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=OUT_DPI)
    norm = mpl.colors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im = ax.imshow(rmap, origin='lower', extent=[-180,180,-90,90],
                   cmap='RdBu_r', norm=norm, interpolation='nearest')
    sig = (pmap<0.05)&np.isfinite(pmap)&np.isfinite(rmap)
    if sig.sum()>0:
        ys_, xs_ = np.where(sig)
        ax.scatter(-180+(xs_+0.5)*(360/rmap.shape[1]),
                  -90+(ys_+0.5)*(180/rmap.shape[0]),
                  s=3, color='k', marker='.', alpha=0.5, zorder=4, label='p<0.05')
    sel.boundary.plot(ax=ax, color='0.25', linewidth=0.35, zorder=3)
    ax.set_xlim(45, 190); ax.set_ylim(-55, 70)
    ax.set_xlabel('Longitude (deg)'); ax.set_ylabel('Latitude (deg)')
    ax.set_title(f"ENSO {ENSO_MODE.upper()} | {gd} deg grid | lag={lag} | W={W_MODE}",
                fontsize=13, loc='left')
    ax.legend(loc='upper left', fontsize=8, frameon=True)
    cb = plt.colorbar(im, ax=ax, shrink=0.82); cb.set_label('Correlation r')
    fig.text(0.98, 0.02, REGION_NOTE, ha='right', va='bottom',
             fontsize=8, style='italic', color='0.35')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Panel_{tag}_lag{lag}_0_main.png"),
               dpi=OUT_DPI, bbox_inches='tight'); plt.close()
    print(f"[saved] Panel_{tag}_lag{lag}_0_main.png")

    # ---- panel 1: histogram of r ----
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=OUT_DPI)
    ax.hist(r_vals, bins=40, color='steelblue', edgecolor='white', density=True)
    ax.axvline(0, color='k', lw=0.8, ls='--')
    mu, sd = np.mean(r_vals), np.std(r_vals)
    xxg = np.linspace(r_vals.min(), r_vals.max(), 200)
    ax.plot(xxg, st.norm.pdf(xxg, mu, sd), 'r-', lw=1.4)
    ax.set_title(f'Distribution of r [{tag}, lag={lag}]', fontsize=12)
    ax.set_xlabel('Correlation r'); ax.set_ylabel('Density')
    ax.text(0.97, 0.95, f'n={len(r_vals)}\nmean={mu:.3f}\nsd={sd:.3f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Panel_{tag}_lag{lag}_1_hist.png"),
               dpi=OUT_DPI, bbox_inches='tight'); plt.close()
    print(f"[saved] Panel_{tag}_lag{lag}_1_hist.png")

    # ---- panel 2: ENSO time series ----
    fill_c = 'salmon' if ENSO_MODE=='real' else 'mediumseagreen'
    ylab = 'Wavelet real part' if ENSO_MODE=='real' else 'Wavelet power (2-8 yr)'
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=OUT_DPI)
    ax.fill_between(ens_years, ens_vals, 0, color=fill_c, alpha=0.5)
    ax.plot(ens_years, ens_vals, 'k-', lw=0.9)
    ax.axhline(0, color='k', lw=0.6, ls='--')
    ax.set_title(f"NINO3.4 ENSO index [{tag}]", fontsize=12)
    ax.set_xlabel('Year'); ax.set_ylabel(ylab)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Panel_{tag}_lag{lag}_2_ts.png"),
               dpi=OUT_DPI, bbox_inches='tight'); plt.close()
    print(f"[saved] Panel_{tag}_lag{lag}_2_ts.png")

print("\n[DONE] All panels saved for manual assembly:")
for _, _, _, _, tag in SEL:
    print(f"  Panel_{tag}_lag0_0_main.png | _1_hist.png | _2_ts.png")