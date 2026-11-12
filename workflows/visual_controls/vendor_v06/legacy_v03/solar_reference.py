"""Dependency-light, timestamp-only solar reference for the v0.3 baseline.

Solar coordinates: US Naval Observatory, Computing Approximate Solar Coordinates.
Refraction: NOAA solar-calculator correction, fixed standard atmosphere.
Clear GHI: Haurwitz, 1098*cos(z)*exp(-0.059/cos(z)).
This is explicitly NOT the Ineichen model and does not read future weather/GHI.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def apparent_zenith(times, latitude=39.7423, longitude=-105.1785, altitude=1828.8):
    t = pd.DatetimeIndex(times)
    if t.tz is None or t.hasnans:
        raise ValueError('Solar timestamps must be valid and timezone-aware.')
    u = t.tz_convert('UTC')
    # Use nanoseconds explicitly; pandas may otherwise retain microsecond units.
    ns = u.as_unit('ns').asi8
    jd = ns / 86400e9 + 2440587.5
    days = jd - 2451545.0
    g = np.deg2rad(np.mod(357.529 + 0.98560028*days,360.))
    q = np.mod(280.459 + 0.98564736*days,360.)
    lon = np.deg2rad(np.mod(q+1.915*np.sin(g)+0.020*np.sin(2*g),360.))
    eps = np.deg2rad(23.439 - 0.00000036*days)
    ra = np.mod(np.rad2deg(np.arctan2(np.cos(eps)*np.sin(lon),np.cos(lon))),360.)
    dec = np.arcsin(np.sin(eps)*np.sin(lon))
    eqt = 4*((q-ra+180.)%360.-180.)
    minute = u.hour.to_numpy()*60.+u.minute.to_numpy()+u.second.to_numpy()/60.
    tst = (minute+4*longitude+eqt)%1440.
    ha = np.deg2rad(tst/4.-180.)
    lat = np.deg2rad(latitude)
    cosz = np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)
    zen = np.rad2deg(np.arccos(np.clip(cosz,-1,1)))
    el = 90.-zen
    ref = np.zeros_like(el)
    m = (el>5)&(el<=85)
    tan = np.tan(np.deg2rad(el[m]))
    ref[m]=(58.1/tan-0.07/tan**3+0.000086/tan**5)/3600.
    m=(el>-0.575)&(el<=5)
    e=el[m]; ref[m]=(1735.-518.2*e+103.4*e**2-12.79*e**3+0.711*e**4)/3600.
    m=el<=-0.575
    ref[m]=-20.774/np.tan(np.deg2rad(el[m]))/3600.
    # Fixed pressure/temperature, not future meteorological observations.
    pressure_ratio=(1-2.25577e-5*altitude)**5.25588
    ref*=pressure_ratio*(283./285.)
    return zen-ref

def clear_ghi(times):
    z=apparent_zenith(times)
    mu=np.cos(np.deg2rad(z))
    result=np.zeros_like(mu)
    m=mu>0
    result[m]=1098.*mu[m]*np.exp(-0.059/mu[m])
    return result
