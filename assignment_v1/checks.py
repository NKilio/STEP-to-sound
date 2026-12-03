import difflib
import warnings
import numpy as np


#rough estimates of the amout of elements needed per wavelength for a mode to be able to resolve
PER_WAVELENGTH = {1: 8, 2: 4, 3: 2.5, 4: 2, 5: 1.8, 6: 1.7}

def short_warning(message, category, filename, lineno, line=None):
    return f"{message}\n"

warnings.formatwarning = short_warning #better warnings format


def check_geometry(path):
    """Raise if the STEP file doesnt exist, suggesting the closest existing name"""
    if path.exists():
        return
    available = sorted(p.stem for p in path.parent.glob("*.step")) #searches the parent folder for any *.step files
    close = difflib.get_close_matches(path.stem, available, n=1) #all found *.step file names with fuzzy 
                                                        #search close to the inputed one
    if close: #if there are files spelled close to what is inputed 
        hint = f" Did you mean '{close[0]}.step'?"
    else: hint = ""            
    raise FileNotFoundError(f"no geometry '{path.name}'.{hint}\n"
                            f"Available: {', '.join(available)}")      


def check_solid(solid, shape):
    """Checks if the solid's geometry consists of anything other than a single solid body"""
    if len(solid.solids) == 1: #solid.solids is the list of seperate solid bodies
        return
    if len(solid.solids) == 0: #checks if the solid consists only of a surfaces
        raise ValueError(f"{shape} contains no solid body, nothing to mesh")
    raise ValueError(f"{shape} contains more than one seperate bodies")


def check_size(size, shape):
    """Cheks is the size of the solid is in an acceptable range"""
    if 1e-3 <= size <= 10:
        return
    if size < 1e-3:
        raise ValueError(f"{shape} is only {size*1e3:.3f} mm across, STEP file was probably saved in m instead of mm")
    if size > 10:
        raise ValueError(f"{shape} is {size:.1f} m across, STEP file was probably saved in a unit smaller than mm")



def check_material(material, materials):
    """Raise if the material name doesnt exist, suggesting the closest existing name"""
    #same logic as check_geometry
    if material in materials:
        return
    close = difflib.get_close_matches(material, sorted(materials), n=1)
    if close:
        hint = f" Did you mean '{close[0]}'?"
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


def check_inputs(viewer, maxh, order, n_modes, n_rigid, radius, tau, F0, duration,
                 strike_point, direction, mic,):
    """Raise if any case's arguments are invalid"""
    if viewer not in ("k3d", "webgui"):
        raise ValueError("invalid viewer option, pick 'k3d' or 'webgui'")
    for name, value in [("tau", tau), ("F0", F0), ("duration", duration)]:
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    for name, value in [("maxh", maxh), ("radius", radius)]:
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if order not in (1, 2, 3, 4, 5, 6):
        raise ValueError(f"order must be 1, 2, 3, 4, 5 or 6")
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


def check_maxh(maxh, size):
    """Checks if the mesh is too coarse"""    
    if maxh is not None and maxh > size / 3:
        warnings.warn(f"too coarse of a mesh, pick a maxh <= {size / 3:.3g}")


def check_rigid(rigid, freqs):
    """Warns if the dropped rigid modes arn't close to 0Hz or if the first elastic mode is near 0Hz"""
    if rigid.max() > 0.01 * freqs[0]: #biggest rigid mode not close to 0 but instead close to the first
                                      #elastic mode
        warnings.warn(f"rigid modes up to {rigid.max():.1f} Hz, not near 0 "
                      f"(first elastic mode {freqs[0]:.1f} Hz)") 
    if freqs[0] < 1.0:
        warnings.warn(f"first elastic mdoe {freqs[0]:.3g} Hz is near zero "
                        "more than one body or n_rigid too small")

            
def check_n_modes(n_modes, n_rigid, ndof):
    if n_modes + n_rigid >= ndof:
        raise ValueError(f"asked for {n_modes} + {n_rigid} rigid modes, but the mesh has only {ndof} unknowns. "
                         "Choose less elastic modes or a finer mesh")


def check_strike(points, i, strike_point, radius, maxh, size, d, point_normals, limit = 0.3):
    """Warns if the snapped point moved to far, or the strike patch is smaller than an element or if the
    strike direction is almost tangent to the solids surface"""
    if strike_point is not None:
        moved = np.linalg.norm(points[i] - np.asarray(strike_point))
        if moved > 0.05 * size: #warning if the strike point snaped far
            warnings.warn(f"strike point moved {moved*1e3:.1f} mm to the nearest surface vertex")
    if radius < maxh: #warning if the strike patch is smaller than an element
        warnings.warn(f"strike radius {radius*1e3:.1f} mm is smaller than maxh {maxh*1e3:.1f} mm: "
                      "the force patch is poorly resolved")
    
    cos_angle = abs(d @ point_normals[i]) #|d (dot) n|
    if cos_angle < limit: #checks if the strike direction is nearly perpendicular to the surface normal
        angle = np.degrees(np.arccos(cos_angle)) #cos^(-1), turning the cos to an angle again
        warnings.warn(f"the strike direction is {angle:.0f}° from the surface normal so the strike is "
                      f"nearly tanget to the surface and the hammer mostly slides along the surface "
                      f"instead of pushing into it")


def check_mic(mic, centre, points, size):
    """Warns if the mic is inside the soli's bounding box or too close to the surface"""
    mic = np.asarray(mic)
    if np.all(np.abs(np.asarray(mic) - centre) < size / 2): #mic inside the bounding box
        warnings.warn(f"microphone at {mic} is inside the solid's bounding box")
    nearest = np.linalg.norm(points-mic, axis=1).min() #min of the distance to the mic of every surface vertex
    if nearest < size / 10:
        warnings.warn(f"microphone is only {nearest*1e3:.0f} mm away from the surface. "
                      f"Sound is dominated by the colsest patches")


def check_sound(pressure, W, freqs, fs):
    """Warns about NaNs in the sound and about modes to high to be heard"""
    if not np.isfinite(pressure).all():
        warnings.warn("the sound contains NaN or infinite values")
    elif not np.any(pressure): #everything inside pressure is 0
        if not np.any(W): #everything inside W is 0
            warnings.warn("no mode radiates to the microphone")
        else:
            warnings.warn("the sound is silent. The strike excites no mode that reaches the microphone") 
    too_high = int((freqs >= 0.45 * fs).sum())
    if too_high:
        warnings.warn(f"{too_high} modes are above {0.45*fs/1e3:.1f} kHz and were left out of the sound")


def check_resolution(freqs, mu, rho, maxh, order):
    """
    The shortest wavelength in the solid is about c_s / f_max, with c_s = sqrt(μ/ρ) the shear wave speed.
    P2 elements need roughly 3 or more elements per wavelength to be accurate.
    I compute the limit frequency f_ok = c_s / (per_wavelength(=3 here) * maxh(biggest element size))
    and count how many modes are above it. Those are not resolved well.
    """
    per_wavelength = PER_WAVELENGTH[order]
    c_s = np.sqrt(mu / rho) #shear wave speed
    f_ok = c_s / (per_wavelength * maxh) #limit frequency
    n_bad = int((freqs > f_ok).sum()) #number of modes above it (True counts as 1, False as 0)

    if n_bad: #True when n_bad != 0
        warnings.warn(f"{n_bad} of {len(freqs)} modes are above {f_ok:.0f} Hz, where the mesh has "
                      f"fewer than {per_wavelength} elements per shear wavelength. Their frequencies are "
                      f"untrustworthy. Use a smaller maxh for them")
    return f_ok