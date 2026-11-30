import difflib
import warnings
from pathlib import Path
import numpy as np

def check_geometry(path):
    """Raise if the STEP file doesnt exist, suggesting the closest existing name"""
    if path.exists():
        return
    available = sorted(p.stem for p in path.parent.glob("*.step")) #searches the parent folder for any *.step files
    close = difflib.get_close_matches(Path(shape).stem, available, n=1) #all found *.step file names with fuzzy 
                                                        #search close to the inputed one
    if close: #if there are files spelled close to what is inputed 
        hint = f" Did you mean '{close[0]}.step'?"
    else: hint = ""            
    raise FileNotFoundError(f"no geometry '{shape}'.{hint}\n"
                            f"Available: {', '.join(available)}")      


def check_material(material, materials):
    """Raise if the material name doesnt exist, suggesting the closest existing name"""
    #same logic as check_geometry
    if material in materials:
        return
    close = difflib.get_close_matches(materia, sorted(materials), n=1)
    if close:
        hint = f" Did you mean '{close[0]}.step'?"
    else: hint = "" 
    raise ValueError(f"unknown material '{material}'.{hint}\n"
                     f"Available: {', '.join(sorted(materials))}")


def check_material_values(material, E, nu, rho, eta):
    """Raise if the material's values are physically impossible"""
    if not 0 < nu < 0.5:
        raise ValueError(f"{material}: Poisson's ratio must be between 0 and 0.5, got {nu}")
    if E <= 0 or rho <= 0:
        raise ValueError(f"{material}: E and rho must be positive, got E={E}, rho={rho}")
    if not 0 <= eta < 1:
        raise ValueError(f"{material}: loss factor must be between 0 and 1, got {eta}") 


def check_inputs(viewer, maxh, n_modes, n_rigid, radius, tau, F0, duration,
                 strike_point, direction, mic):
    """Raise if any case's arguments are invalid"""
    if viewer not in ("k3d", "webgui"):
        raise ValueError("invalid viewer option, pick 'k3d' or 'webgui'")
    for name, value in [("tau", tau), ("F0", F0), ("duration", duration)]:
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    for name, value in [("maxh", maxh), ("radius", radius)]:
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if n_modes < 1:
        raise ValueError(f"n_modes must be at least 1, got {n_modes}")
    if n_rigid < 0:
        raise ValueError(f"n_rigid can't be negative, got {n_rigid}")
    if tau >= duration:
        raise ValueError(f"the contact time tau={tau} must be shorter than duration={duration}")
    for name, value in [("strike_point", strike_point), ("direction", direction), ("mic", mic)]:
        if value is not None and np.shape(value) != (3,):
            raise ValueError(f"{name} must have 3 coordinates, got {value}")
    if direction is not None and np.linalg.norm(direction) == 0:
        raise ValueError("direction must not be the zero vector")  


def check_rigid(rigid, freqs):
    """Warns if the dropped rigid modes arn't close to 0Hz"""
    if rigid.max() > 0.01 * freqs[0]: #biggest rigid mode not close to 0 but instead close to the first
                                      #elastic mode
        warnings.warn(f"rigid modes up to {rigid.max():.1f} Hz, not near 0 "
                      f"(first elastic mode {freqs[0]:.1f} Hz)")     


def check_strike(points, i, strike_point, radius, maxh, size):
    """Warns if the snapped point moved to far, or the strike patch is smaller than an element"""
    if strike_point is not None:
        moved = np.linalg.norm(points[i] - np.asarray(strike_point))
        if moved > 0.05 * size: #warning if the strike point snaped far
            warnings.warn(f"strike point moved {moved*1e3:.1f} mm to the nearest surface vertex")
    if radius < maxh: #warning if the strike patch is smaller than an element
        warnings.warn(f"strike radius {radius*1e3:.1f} mm is smaller than maxh {maxh*1e3:.1f} mm: "
                      "the force patch is poorly resolved")


def check_mic(mic, centre, size):
    """Warns if the mic is inside the soli's bounding box"""
    if np.all(np.abs(np.asarray(mic) - centre) < size / 2): #mic inside the bounding box
        warnings.warn(f"microphone at {mic} is inside the solid's bounding box")


def check_sound(pressure, freqs, fs):
    """Warns about NaNs in the sound and about modes to high to be heard"""
    if not np.isfinite(pressure).all():
        warnings.warn("the sound contains NaN or infinite values")
    too_high = int((freqs >= 0.45 * fs).sum())
    if too_high:
        warnings.warn(f"{too_high} modes are above {0.45*fs/1e3:.1f} kHz and were left out of the sound")