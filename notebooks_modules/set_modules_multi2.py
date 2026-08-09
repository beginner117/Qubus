from skimage.graph import route_through_array
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
import networkx as nx

# Local minima / image morphology
from scipy.ndimage import minimum_filter

# Fitting and geometry
from scipy.optimize import curve_fit, least_squares
from scipy.spatial import distance_matrix
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.signal import find_peaks
from scipy.sparse import diags, eye, kron, csr_matrix
from scipy.sparse.linalg import eigsh
# Physical constants
from scipy.constants import e, epsilon_0, hbar, m_e

# 3D visualization
import pyvista as pv
import plotly.graph_objects as go

import numpy as np
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import re



# ============================================================
# PHYSICAL AND NUMERICAL SETTINGS
# ============================================================

# Relative dielectric constant of silicon
EPSILON_R = 11.7

# In-plane effective mass
MASS_X_RATIO = 0.19
MASS_Y_RATIO = 0.19

# COMSOL coordinate unit:
# use 1e-9 if x and y are in nm
COORDINATE_TO_METRE = 1e-9

# Local harmonic-fit region around the detected dot
HARMONIC_FIT_RADIUS = 20.0

# Local region passed to the Schrödinger solver
SCHRODINGER_WINDOW_X = 60.0
SCHRODINGER_WINDOW_Y = 60.0

# Number of quantum orbitals
NUMBER_OF_STATES = 6

# Probability used to define the effective dot radius
PROBABILITY_FRACTION = 0.90

# Region used for line-cut barrier detection
BARRIER_ANALYSIS_HALF_WIDTH = 80.0

# Effective mass for WKB
WKB_MASS_RATIO = 0.19


def read_comsol_qdot_txt(filename):
    """
    Read COMSOL txt export with:
    - first 8 lines: metadata
    - line 9: long column heading
    - from line 10 onward: numerical data

    Expected numerical columns:
    x, y, z, V, -es.nD/e_const
    """

    filename = Path(filename)

    # Read first 8 metadata lines
    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        metadata = [next(f).strip() for _ in range(8)]
        header_line = next(f).strip()

    # Read numerical data after line 9
    data = pd.read_csv(filename,skiprows=9,sep=r"\s+",header=None,usecols=[0, 1, 2, 3, 4],
        names=["x", "y", "z", "V", "nD"],engine="python")

    # Remove empty or invalid rows
    data = data.dropna()

    # Convert all columns to numeric
    for col in ["x", "y", "z", "V", "nD"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()

    return metadata, header_line, data


def interpolate_comsol_plane(file_data,Nx=300,Ny=300,common_bounds=None):
    """
    Interpolate one COMSOL XY-plane dataset onto a regular grid.

    Parameters
    ----------
    file_data : dict
        Dictionary for one file from all_files_data.

    Nx, Ny : int
        Number of interpolation points in x and y.

    common_bounds : tuple or None
        Optional common bounds:(x_min, x_max, y_min, y_max)
        When None, the bounds of the current file are used.

    Returns
    -------
    result : dict
        Regular grids and interpolated physical quantities.
    """

    x = np.asarray(file_data["x"], dtype=float)
    y = np.asarray(file_data["y"], dtype=float)
    z = np.asarray(file_data["z"], dtype=float)
    V = np.asarray(file_data["V"], dtype=float)
    n2D = np.asarray(file_data["nD"], dtype=float)

    if common_bounds is None:
        x_min, x_max = np.nanmin(x), np.nanmax(x)
        y_min, y_max = np.nanmin(y), np.nanmax(y)
    else:
        x_min, x_max, y_min, y_max = common_bounds

    xi = np.linspace(x_min, x_max, Nx)
    yi = np.linspace(y_min, y_max, Ny)

    X, Y = np.meshgrid(xi, yi)

    # Linear interpolation
    V_grid = griddata(points=(x, y),values=V,xi=(X, Y),method="linear")

    n2D_grid = griddata(points=(x, y),values=n2D,xi=(X, Y),method="linear")

    # Nearest-neighbour interpolation fills points outside the
    # convex hull of the scattered COMSOL coordinates.
    V_nearest = griddata(points=(x, y),values=V,xi=(X, Y),method="nearest")

    n2D_nearest = griddata(points=(x, y),values=n2D,xi=(X, Y),method="nearest")

    V_grid = np.where(np.isnan(V_grid),V_nearest,V_grid)

    n2D_grid = np.where(np.isnan(n2D_grid),n2D_nearest,n2D_grid)

    # Electron potential energy
    U_J = -e * V_grid; U_eV = -V_grid

    return {"X": X,"Y": Y,"xi": xi,"yi": yi,"V_grid": V_grid,"n2D_grid": n2D_grid,"U_J": U_J,
        "U_eV": U_eV,"z0": float(np.nanmedian(z))}


def find_common_bounds(all_files_data, mode="intersection"):
    """
    Determine common x-y limits across all COMSOL files.

    Parameters
    ----------
    all_files_data : dict
        Dictionary containing all loaded datasets.

    mode : {"intersection", "union"}
        intersection:Uses only the region covered by every file.

        union:Uses the full region covered by any file.

    Returns
    -------
    bounds : tuple
        (x_min, x_max, y_min, y_max)
    """

    x_mins = []
    x_maxs = []
    y_mins = []
    y_maxs = []

    for results in all_files_data.values():
        x = np.asarray(results["x"], dtype=float)
        y = np.asarray(results["y"], dtype=float)

        x_mins.append(np.nanmin(x)); x_maxs.append(np.nanmax(x))
        y_mins.append(np.nanmin(y)); y_maxs.append(np.nanmax(y))

    if mode == "intersection":
        x_min = max(x_mins); x_max = min(x_maxs)
        y_min = max(y_mins); y_max = min(y_maxs)

        if x_min >= x_max or y_min >= y_max:
            raise ValueError(
                "The files do not have a common overlapping XY region."
            )

    elif mode == "union":
        x_min = min(x_mins); x_max = max(x_maxs)
        y_min = min(y_mins); y_max = max(y_maxs)

    else:
        raise ValueError("mode must be either 'intersection' or 'union'.")

    return x_min, x_max, y_min, y_max
 
def summarize_all_grids(all_grids):
    """
    Extract simple quantitative properties from every interpolated file.
    """

    rows = []

    for file_name, grid in all_grids.items():

        X = grid["X"]; Y = grid["Y"]
        V_grid = grid["V_grid"]; U_eV = grid["U_eV"]; n2D_grid = grid["n2D_grid"]

        # Minimum electron potential-energy position
        min_U_index = np.unravel_index(np.nanargmin(U_eV),U_eV.shape)

        dot_x = X[min_U_index]; dot_y = Y[min_U_index]
        dot_U_eV = U_eV[min_U_index]; dot_V = V_grid[min_U_index]

        # Maximum electrostatic-potential position
        max_V_index = np.unravel_index(np.nanargmax(V_grid),V_grid.shape)

        max_V_x = X[max_V_index]
        max_V_y = Y[max_V_index]

        rows.append({"configuration": file_name,"z0": grid["z0"],

            "V_min_V": np.nanmin(V_grid),"V_max_V": np.nanmax(V_grid),"V_mean_V": np.nanmean(V_grid),"V_std_V": np.nanstd(V_grid),

            "U_min_eV": np.nanmin(U_eV),"U_max_eV": np.nanmax(U_eV),

            "dot_x": dot_x,"dot_y": dot_y,"dot_V_V": dot_V, "dot_U_eV": dot_U_eV,

            "max_V_x": max_V_x,"max_V_y": max_V_y,

            "n2D_min": np.nanmin(n2D_grid),"n2D_max": np.nanmax(n2D_grid),"n2D_mean": np.nanmean(n2D_grid),"n2D_std": np.nanstd(n2D_grid),})

    summary = pd.DataFrame(rows)

    return summary

def plot_selected_contours(all_grids,selected_names,quantity="V_grid",colorbar_label="Electrostatic potential, V (V)",
    vmin=None,vmax=None,levels=100):
    """
    Display selected contour plots.
    """

    for file_name in selected_names:

        if file_name not in all_grids:
            print(f"Skipping unknown file: {file_name}")
            continue

        grid = all_grids[file_name]

        X = grid["X"]; Y = grid["Y"];Z = grid[quantity];z0 = grid["z0"]

        fig, ax = plt.subplots(figsize=(6, 5))

        contour = ax.contourf(X,Y,Z,levels=np.linspace(vmin, vmax, levels)
            if vmin is not None and vmax is not None
            else levels,vmin=vmin,vmax=vmax)

        fig.colorbar(contour,ax=ax,label=colorbar_label)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{file_name}\nCOMSOL plane at z = {z0:.6g}")
        ax.set_aspect("equal")

        plt.tight_layout()
        plt.show()


def save_all_contours(all_grids,output_directory,quantity="V_grid",
    colorbar_label="Electrostatic potential V (V)",title_label="Electrostatic potential",
    vmin=None,vmax=None,levels=100,dpi=180):
    """
    Save one contour image for every COMSOL file.
    """

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True,exist_ok=True)

    if vmin is not None and vmax is not None:
        contour_levels = np.linspace(vmin, vmax, levels)
    else:
        contour_levels = levels

    for file_name, grid in all_grids.items():

        fig, ax = plt.subplots(figsize=(6, 5))

        contour = ax.contourf(grid["X"],grid["Y"],grid[quantity],
            levels=contour_levels,vmin=vmin,vmax=vmax)

        fig.colorbar(contour,ax=ax,label=colorbar_label)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{title_label}: {file_name}\n"f"z = {grid['z0']:.6g}")
        ax.set_aspect("equal")

        fig.tight_layout()

        output_file = (output_directory /f"{file_name}_{quantity}.png")

        fig.savefig(output_file,dpi=dpi,bbox_inches="tight")

        plt.close(fig)

    print(f"Saved {len(all_grids)} contour plots to:\n"f"{output_directory.resolve()}")

def find_dot_near_guess(X,Y,U_eV,x_guess,y_guess,search_radius):
    """
    Find the minimum electron potential energy near an approximate quantum-dot coordinate.

    The search is restricted to a circular region around the supplied approximate coordinate.

    Parameters
    ----------
    X, Y : 2D numpy.ndarray
        Coordinate grids created using np.meshgrid.

    U_eV : 2D numpy.ndarray
        Electron potential-energy grid in eV.

    x_guess, y_guess : float
        Approximate dot coordinates.

    search_radius : float
        Radius of the circular local-search region, in the same units as X and Y.

    Returns
    -------
    result : dict
        Dictionary containing:
        - approximate coordinates
        - detected coordinates
        - minimum potential energy
        - grid indices
        - distance from the approximate coordinate
        - boundary warning
    """

    X = np.asarray(X); Y = np.asarray(Y); U_eV = np.asarray(U_eV)

    if X.shape != Y.shape or X.shape != U_eV.shape:
        raise ValueError("X, Y, and U_eV must have identical shapes.")

    if search_radius <= 0:
        raise ValueError("search_radius must be greater than zero.")

    # Distance of every grid point from the approximate dot position
    distance_from_guess = np.sqrt((X - x_guess)**2 +(Y - y_guess)**2)

    # Circular search mask
    search_mask = (distance_from_guess <= search_radius)

    # Also reject invalid potential-energy points
    valid_mask = (search_mask & np.isfinite(U_eV))

    if not np.any(valid_mask):
        raise ValueError(
            "No valid interpolation points were found inside the "
            f"search region centred at ({x_guess}, {y_guess}) "
            f"with radius {search_radius}."
        )

    # Set all points outside the local region to infinity
    U_local = np.where(valid_mask,U_eV,np.inf)

    # Find the minimum only inside the local circular region
    flat_index = np.argmin(U_local)

    iy, ix = np.unravel_index(flat_index,U_local.shape)

    x_dot = float(X[iy, ix]); y_dot = float(Y[iy, ix]); U_dot_eV = float(U_eV[iy, ix])

    distance_to_guess = float(np.sqrt((x_dot - x_guess)**2 +(y_dot - y_guess)**2))

    # A result close to the search-circle boundary may indicate that the actual minimum lies outside the chosen region.
    boundary_fraction = (distance_to_guess / search_radius)

    near_search_boundary = (boundary_fraction >= 0.90)

    return {"x_guess": float(x_guess),"y_guess": float(y_guess),"search_radius": float(search_radius),

        "x_dot": x_dot,"y_dot": y_dot,"U_dot_eV": U_dot_eV,

        "ix": int(ix),"iy": int(iy),

        "distance_to_guess": distance_to_guess,
        "boundary_fraction": boundary_fraction,
        "near_search_boundary": near_search_boundary,

        "search_mask": search_mask
    }

def natural_sort_key(text):
    """
    Sort filenames containing numbers in numerical order.
    """
    return [int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(text))]

def extract_y_line_cut(X,Y,quantity_grid,
    x_dot,y_dot=None):
    """
    Extract a line cut along the y-direction through a detected dot.

    The line cut is evaluated at the grid x-coordinate closest to
    the detected dot x-coordinate.

    Parameters
    ----------
    X, Y : 2D numpy.ndarray
        Regular coordinate grids.

    quantity_grid : 2D numpy.ndarray
        Quantity from which the line cut is extracted, such as U_eV,
        V_grid, or n2D_grid.

    x_dot : float
        Detected dot x-coordinate.

    y_dot : float or None
        Detected dot y-coordinate. Used to calculate relative y.

    Returns
    -------
    result : dict
        Contains the y-coordinate, relative y-coordinate, line-cut
        values, selected x-coordinate, and grid-column index.
    """

    X = np.asarray(X); Y = np.asarray(Y); quantity_grid = np.asarray(quantity_grid)

    if (X.shape != Y.shape or X.shape != quantity_grid.shape):
        raise ValueError("X, Y, and quantity_grid must have identical shapes.")

    # On a meshgrid, x values are constant down each column
    x_axis = X[0, :]

    # Find the grid column closest to the detected dot x-coordinate
    ix_cut = int(np.nanargmin(np.abs(x_axis - x_dot)))

    x_cut = float(x_axis[ix_cut])

    # Extract y coordinates and quantity values along that column
    y_cut = Y[:, ix_cut].copy()
    quantity_cut = quantity_grid[:, ix_cut].copy()

    # Remove invalid values
    valid = (np.isfinite(y_cut)
        & np.isfinite(quantity_cut))

    y_cut = y_cut[valid]
    quantity_cut = quantity_cut[valid]

    if y_dot is None:
        y_relative = None
    else:
        y_relative = y_cut - y_dot

    return {"x_dot": float(x_dot),
        "y_dot": (None if y_dot is None
            else float(y_dot)),
        "x_cut": x_cut,
        "ix_cut": ix_cut,
        "y": y_cut,
        "y_relative": y_relative,
        "quantity": quantity_cut,
        "x_grid_error": float(
            x_cut - x_dot)}


#1
def find_linecut_barriers(coordinate,U_eV,dot_coordinate=0.0,
    analysis_half_width=80.0,minimum_peak_prominence=0.0):
    """
    Find the nearest left and right potential barriers around a dot.

    Parameters
    ----------
    coordinate : 1D numpy.ndarray
        Spatial coordinate. This can be absolute y or relative y.

    U_eV : 1D numpy.ndarray
        Electron potential energy along the line cut, in eV.

    dot_coordinate : float
        Coordinate of the detected dot. For centered line cuts this is 0.

    analysis_half_width : float
        Only points within:dot_coordinate +/- analysis_half_widthare considered.

    minimum_peak_prominence : float
        Minimum peak prominence in eV. Use zero initially.

    Returns
    -------
    result : dict
        Dot minimum, left/right barrier coordinates, barrier energies,and barrier heights.
    """

    coordinate = np.asarray(coordinate,dtype=float)

    U_eV = np.asarray(U_eV,dtype=float)

    valid = (np.isfinite(coordinate) & np.isfinite(U_eV))

    coordinate = coordinate[valid]
    U_eV = U_eV[valid]

    # Sort by coordinate
    sort_index = np.argsort(coordinate)

    coordinate = coordinate[sort_index]
    U_eV = U_eV[sort_index]

    # Restrict the analysis to the local dot region
    local_mask = (coordinate >= dot_coordinate - analysis_half_width) & (coordinate <= dot_coordinate + analysis_half_width)

    coordinate_local = coordinate[local_mask]
    U_local = U_eV[local_mask]

    if len(coordinate_local) < 5:
        raise ValueError("Too few points inside the barrier-analysis region.")

    # Grid point nearest to the detected dot coordinate
    dot_index = int(np.argmin(np.abs(coordinate_local - dot_coordinate)))

    dot_position = float(coordinate_local[dot_index])

    dot_energy = float(U_local[dot_index])

    # Find local maxima
    peaks, peak_properties = find_peaks(U_local,prominence=minimum_peak_prominence)

    left_peaks = peaks[peaks < dot_index]

    right_peaks = peaks[peaks > dot_index]

    # Select the nearest local peak on the left
    if len(left_peaks) > 0:

        left_index = int(left_peaks[-1])

        left_method = "nearest local maximum"

    else:
        # Fallback: maximum on the left side
        if dot_index == 0:
            left_index = None
        else:
            left_index = int(np.argmax(U_local[:dot_index]))

        left_method = "maximum in left interval"

    # Select the nearest local peak on the right
    if len(right_peaks) > 0:

        right_index = int(right_peaks[0])

        right_method = "nearest local maximum"

    else:
        # Fallback: maximum on the right side
        if dot_index >= len(U_local) - 1:
            right_index = None
        else:
            right_relative_index = int(
                np.argmax(U_local[dot_index + 1:]))

            right_index = (dot_index + 1 + right_relative_index)

        right_method = "maximum in right interval"

    if left_index is None:
        left_position = np.nan
        left_energy = np.nan
        left_barrier_height = np.nan
    else:
        left_position = float(coordinate_local[left_index])

        left_energy = float(U_local[left_index])

        left_barrier_height = (left_energy - dot_energy)

    if right_index is None:
        right_position = np.nan
        right_energy = np.nan
        right_barrier_height = np.nan
    else:
        right_position = float(coordinate_local[right_index])

        right_energy = float(U_local[right_index])

        right_barrier_height = (right_energy - dot_energy)

    finite_heights = [height for height in [left_barrier_height,right_barrier_height] if np.isfinite(height) and height > 0]

    if finite_heights:
        limiting_barrier_height = min(finite_heights)
    else:
        limiting_barrier_height = np.nan

    return {"coordinate": coordinate_local,"U_eV": U_local,

        "dot_index": dot_index,"dot_position": dot_position,"dot_energy_eV": dot_energy,

        "left_index": left_index,"left_barrier_position": left_position,"left_barrier_energy_eV": left_energy,
        "left_barrier_height_eV":float(left_barrier_height),"left_method": left_method,

        "right_index": right_index,"right_barrier_position": right_position,"right_barrier_energy_eV": right_energy,
        "right_barrier_height_eV":float(right_barrier_height),
        "right_method": right_method,"limiting_barrier_height_eV":float(limiting_barrier_height)}
##1

def harmonic_potential_2d(coordinates,U0,x0,y0,kxx,kyy,kxy):
    """
    Rotated 2D quadratic potential.
    Near a stable minimum, almost any potential looks like a paraboloid. Here we use 2D paraboloid equation.
    """

    x, y = coordinates

    dx = x - x0; dy = y - y0

    return (U0 + 0.5*kxx*dx**2 + 0.5*kyy*dy**2 + kxy*dx*dy)

def fit_local_harmonic_potential(X,Y,energy_grid_eV,x_dot,y_dot,fit_radius=20.0):
    """
    Fit a local 2D harmonic potential around a detected dot.
    Only points inside the fitting radius are used. Because harmonic approximation is only valid close to the minimum.
    """

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    energy_grid_eV = np.asarray(energy_grid_eV,dtype=float)

    distance = np.sqrt((X - x_dot)**2 + (Y - y_dot)**2)

    fit_mask = (distance <= fit_radius) & np.isfinite(energy_grid_eV)  #Only points inside the fitting radius are used.

    if np.count_nonzero(fit_mask) < 20:   #Making sure there are enough data points
        raise ValueError("Too few points inside the harmonic-fit region.")

    x_fit = X[fit_mask]; y_fit = Y[fit_mask]; U_fit = energy_grid_eV[fit_mask]  #Now you only have the nearby coordinates and energies.

    U0_guess = float(np.min(U_fit))  #Minimum guess energy is simply the smallest observed value.

    energy_range = float(np.max(U_fit) - np.min(U_fit))

    curvature_guess = max(2.0*energy_range / fit_radius**2,1e-12)

    initial_guess = [U0_guess,x_dot,y_dot,curvature_guess,curvature_guess,0.0]  #U_0, x_0, y_0, k_xx, k_yy, k_xy

    #preventing the optimizer from wandering into unphysical regions.
    lower_bounds = [U0_guess - max(energy_range, 1e-6),x_dot - fit_radius,y_dot - fit_radius,0.0,0.0,-np.inf]

    upper_bounds = [U0_guess + max(energy_range, 1e-6),x_dot + fit_radius,y_dot + fit_radius,np.inf,np.inf,np.inf]
    
    #finds the quadratic surface that best matches the measured potential.
    parameters, covariance = curve_fit(harmonic_potential_2d,(x_fit, y_fit),U_fit,p0=initial_guess, bounds=(lower_bounds, upper_bounds),maxfev=50000)     

    (U0,x0,y0,kxx,kyy,kxy) = parameters

    fitted_values = harmonic_potential_2d((x_fit, y_fit),*parameters)

    residuals = U_fit - fitted_values  #The tells you how well the harmonic approximation matches the actual data.

    rmse_eV = np.sqrt(np.mean(residuals**2))

    hessian = np.array([[kxx, kxy],[kxy, kyy]])  #describes the curvature of the potential.

    principal_curvatures, principal_axes = (np.linalg.eigh(hessian))

    # Largest curvature first
    order = np.argsort(principal_curvatures)[::-1]

    principal_curvatures = (principal_curvatures[order])

    principal_axes = (principal_axes[:, order])

    if np.any(principal_curvatures <= 0):
        raise ValueError("The fitted point is not a stable 2D harmonic minimum.")

    return {"U0_eV": float(U0),"x0": float(x0),"y0": float(y0),

        "kxx_eV_per_unit2": float(kxx),"kyy_eV_per_unit2": float(kyy),"kxy_eV_per_unit2": float(kxy),

        "principal_curvatures_eV_per_unit2":principal_curvatures, "principal_axes":principal_axes,
        
        "rmse_eV": float(rmse_eV), "covariance":covariance,"fit_radius":float(fit_radius)}


def calculate_harmonic_properties(harmonic_fit, distribution, probability_fraction,
    mass_1_ratio=0.19,mass_2_ratio=0.19,coordinate_to_metre=1e-9):
    """
    Calculate harmonic frequencies, orbital widths, energy spacings, and an equivalent probability radius.
    """

    curvatures = np.asarray(harmonic_fit["principal_curvatures_eV_per_unit2"],dtype=float)

    if np.any(curvatures <= 0):
        raise ValueError("Harmonic curvatures must be positive.")

    # Convert eV/unit² to J/m²
    curvatures_J_per_m2 = (curvatures* e/ coordinate_to_metre**2)

    masses = np.array([mass_1_ratio * m_e, mass_2_ratio * m_e])

    omega = np.sqrt(curvatures_J_per_m2/ masses)

    oscillator_length_m = np.sqrt(hbar/ (masses * omega))

    # Standard deviation of |psi|²
    sigma_m = (oscillator_length_m/ np.sqrt(2.0))

    sigma_nm = sigma_m * 1e9

    excitation_energy_meV = (hbar* omega/ e* 1e3)

    if distribution == "gaussian":
    # 2D Gaussian probability ellipse
        gaussian_scale = np.sqrt(-2.0* np.log(1.0 - probability_fraction))
    
    if distribution == "FWHM":
        # 2D Gaussian FWHM ellipse
        gaussian_scale = np.sqrt(2.0* np.log(2.0))

    semi_axes_nm = (gaussian_scale* sigma_nm)

    equivalent_radius_nm = np.sqrt(semi_axes_nm[0]* semi_axes_nm[1])

    rms_radius_nm = np.sqrt(sigma_nm[0]**2+ sigma_nm[1]**2)

    return {"omega_1_rad_s":float(omega[0]),

        "omega_2_rad_s":float(omega[1]),

        "harmonic_spacing_1_meV":float(excitation_energy_meV[0]),

        "harmonic_spacing_2_meV":float(excitation_energy_meV[1]),

        "sigma_1_nm":float(sigma_nm[0]),

        "sigma_2_nm":float(sigma_nm[1]),

        "semi_axis_1_nm":float(semi_axes_nm[0]),

        "semi_axis_2_nm":float(semi_axes_nm[1]),

        "rms_radius_nm":float(rms_radius_nm),

        "equivalent_radius_nm":float(equivalent_radius_nm),

        "probability_fraction":float(probability_fraction)}

def calculate_disk_capacitance(radius,epsilon_r=11.7,coordinate_to_metre=1e-9):
    """
    Calculate isolated-disk capacitance and charging energies.

    Parameters
    ----------
    radius : float
        Effective disk radius in COMSOL coordinate units.

    epsilon_r : float
        Relative dielectric constant.

    coordinate_to_metre : float
        Conversion from coordinate units to metres.

    Returns
    -------
    dict
        Radius, capacitance, and charging-energy values.
    """

    if (radius is None or not np.isfinite(radius) or radius <= 0):
        return {"radius_nm": np.nan,"capacitance_F": np.nan,
            "capacitance_aF": np.nan,"charging_energy_e2_over_2C_meV": np.nan,"charging_energy_e2_over_C_meV": np.nan}

    radius_m = radius * coordinate_to_metre

    capacitance_F = (8.0* epsilon_0* epsilon_r* radius_m)  #8*e_0*e_r*r_m

    charging_energy_J = (e**2/ (2.0 * capacitance_F))

    addition_scale_J = (e**2/ capacitance_F)

    return {"radius_nm":float(radius_m * 1e9),"capacitance_F":float(capacitance_F), "capacitance_aF":float(capacitance_F * 1e18),

        "charging_energy_e2_over_2C_meV":float(charging_energy_J/ e* 1e3), "charging_energy_e2_over_C_meV":float(addition_scale_J/ e* 1e3)}


def extract_local_dot_window(X,Y,energy_grid_eV,x_dot,y_dot,window_x=60.0,window_y=60.0):
    """
    Extract a rectangular potential-energy region around a dot.
    """

    x_axis = np.asarray(X[0, :],dtype=float)

    y_axis = np.asarray(Y[:, 0],dtype=float)

    x_mask = ((x_axis >= x_dot - window_x) & (x_axis <= x_dot + window_x))

    y_mask = ((y_axis >= y_dot - window_y) & (y_axis <= y_dot + window_y))

    if np.count_nonzero(x_mask) < 10:
        raise ValueError("Too few x points in Schrödinger window.")

    if np.count_nonzero(y_mask) < 10:
        raise ValueError("Too few y points in Schrödinger window.")

    x_local = x_axis[x_mask]
    y_local = y_axis[y_mask]

    energy_local_eV = np.asarray(energy_grid_eV[np.ix_(y_mask, x_mask)],dtype=float)

    if not np.all(np.isfinite(energy_local_eV)):
        raise ValueError("Schrödinger potential contains invalid values.")

    X_local, Y_local = np.meshgrid(x_local,y_local)

    return {"x": x_local,"y": y_local,"X": X_local,"Y": Y_local,"energy_eV": energy_local_eV}

def solve_2d_schrodinger(local_window,number_of_states=6,mass_x_ratio=0.19,mass_y_ratio=0.19,coordinate_to_metre=1e-9):
    """
    Solve the 2D effective-mass Schrödinger equation.
    """
    x = np.asarray(local_window["x"],dtype=float)

    y = np.asarray(local_window["y"],dtype=float)

    energy_eV = np.asarray(local_window["energy_eV"],dtype=float)

    Nx = len(x)
    Ny = len(y)

    dx_values = np.diff(x)
    dy_values = np.diff(y)

    #The average spacing is taken because finite differences require a constant grid spacing.
    dx = float(np.mean(dx_values))
    dy = float(np.mean(dy_values))

    if not np.allclose(dx_values,dx,rtol=1e-5):
        raise ValueError("The local x-grid is not uniformly spaced.")

    if not np.allclose(dy_values,dy,rtol=1e-5):
        raise ValueError("The local y-grid is not uniformly spaced.")

    dx_m = dx * coordinate_to_metre
    dy_m = dy * coordinate_to_metre

    m_x = mass_x_ratio * m_e
    m_y = mass_y_ratio * m_e

    Dxx = diags([np.ones(Nx - 1),-2.0 * np.ones(Nx),np.ones(Nx - 1)],offsets=[-1, 0, 1],format="csr") / dx_m**2
    Dyy = diags([np.ones(Ny - 1),-2.0 * np.ones(Ny),np.ones(Ny - 1)],offsets=[-1, 0, 1],format="csr") / dy_m**2
    
    #Identity matrices are required for constructing the two-dimensional operator using Kronecker products.
    Ix = eye(Nx,format="csr")
    Iy = eye(Ny,format="csr")

    #The Kronecker product applies the x-direction second derivative to every row of the two-dimensional grid without affecting the y direction.
    #Likewise applies the y-direction derivative independently to every column. Adding these two matrices gives the full two-dimensional kinetic-energy operator.
    T_x_J = (-(hbar**2)/ (2.0 * m_x)* kron(Iy,Dxx,format="csr"))
    T_y_J = (-(hbar**2)/ (2.0 * m_y)* kron(Dyy,Ix,format="csr"))

    T_eV = (T_x_J + T_y_J) / e   #Kinetic energy matrix (in eV)

    V_eV = diags(energy_eV.ravel(order="C"),offsets=0,format="csr")

    H_eV = T_eV + V_eV  #Hamiltonian describing the dot within the effective-mass approximation.

    matrix_size = H_eV.shape[0]

    if number_of_states >= matrix_size:
        raise ValueError("Too many requested eigenstates.")

    sigma = float(np.min(energy_eV)) #shift parameter which guides the solver toward the lowest-energy bound states, which are the physically relevant states for a confined electron.

    #solving the eigenvalue problem
    eigenvalues_eV, eigenvectors = eigsh(H_eV,k=number_of_states,sigma=sigma,which="LM") #gives allowed energy levels and their corresponding wavefunctions

    order = np.argsort(eigenvalues_eV)

    eigenvalues_eV = (eigenvalues_eV[order])

    eigenvectors = (eigenvectors[:, order])

    wavefunctions = []
    probability_densities = []

    #Normalise each wavefunction
    for state_index in range(number_of_states):
        psi = eigenvectors[:,state_index].reshape((Ny, Nx),order="C")

        norm = np.sqrt(np.sum(np.abs(psi)**2)*dx_m*dy_m)

        psi = psi / norm

        wavefunctions.append(psi)

        probability_densities.append(np.abs(psi)**2)

    return {"x": x,"y": y,"X": local_window["X"],"Y": local_window["Y"],

        "energy_grid_eV":energy_eV,"eigenvalues_eV":eigenvalues_eV,"wavefunctions":np.asarray(wavefunctions),

        "probability_densities":np.asarray(probability_densities),"T_eV": T_eV,"dx_m": dx_m,"dy_m": dy_m}

def calculate_schrodinger_energies(schrodinger_result):
    """
    Calculate kinetic, potential, and total energy expectations.
    """

    eigenvalues_eV = (schrodinger_result["eigenvalues_eV"])

    wavefunctions = (schrodinger_result["wavefunctions"])

    energy_grid_eV = (schrodinger_result["energy_grid_eV"])

    T_eV = (schrodinger_result["T_eV"])

    dx_m = (schrodinger_result["dx_m"])

    dy_m = (schrodinger_result["dy_m"])

    rows = []

    ground_energy = eigenvalues_eV[0]

    for state_index, total_energy_eV in enumerate(eigenvalues_eV):
        psi = wavefunctions[state_index]

        psi_flat = psi.ravel(order="C")

        potential_energy_eV = (np.sum(np.conjugate(psi)*energy_grid_eV* psi).real*dx_m*dy_m)

        kinetic_energy_eV = (np.vdot(psi_flat,T_eV @ psi_flat).real*dx_m*dy_m)

        rows.append({"state": state_index,

            "total_energy_eV":float(total_energy_eV),"total_energy_meV":float(total_energy_eV*1e3),

            "kinetic_energy_meV":float(kinetic_energy_eV*1e3), "potential_energy_meV":float(potential_energy_eV*1e3),

            "excitation_energy_meV":float((total_energy_eV-ground_energy)*1e3),

            "energy_check_error_meV":float((total_energy_eV-kinetic_energy_eV-potential_energy_eV)*1e3)})

    return pd.DataFrame(rows)

def calculate_wavefunction_radius(schrodinger_result,state_index=0,probability_fraction=0.90):
    """
    Calculate RMS and probability-enclosure radii for an orbital.
    """

    X = schrodinger_result["X"]
    Y = schrodinger_result["Y"]

    density = (schrodinger_result["probability_densities"][state_index])

    dx_m = schrodinger_result["dx_m"]
    dy_m = schrodinger_result["dy_m"]

    probability = (density*dx_m*dy_m)

    probability = (probability/np.sum(probability))

    x_mean = np.sum(X*probability)  #expectation values define the centre of the wavefunction.
    y_mean = np.sum(Y*probability)

    delta_x = X - x_mean
    delta_y = Y - y_mean

    variance_x = np.sum(delta_x**2*probability)
    variance_y = np.sum(delta_y**2*probability)

    #Std.deviations (spread along each direction) quantify the confinement along the x and y axes.
    sigma_x = np.sqrt(max(variance_x, 0.0))
    sigma_y = np.sqrt(max(variance_y, 0.0))

    #RMS radius is often used as a characteristic quantum dot size because it directly reflects the spatial spread of the electron.
    rms_radius = np.sqrt(variance_x + variance_y)

    radial_distance = np.sqrt(delta_x**2+delta_y**2)

    radial_flat = (radial_distance.ravel())

    probability_flat = (probability.ravel())

    order = np.argsort(radial_flat)

    cumulative_probability = np.cumsum(probability_flat[order])

    enclosure_index = np.searchsorted(cumulative_probability,probability_fraction)

    enclosure_index = min(enclosure_index,len(order) - 1)

    probability_radius = (radial_flat[order[enclosure_index]])

    return {"x_mean": float(x_mean),"y_mean": float(y_mean),

        "sigma_x_nm":float(sigma_x),"sigma_y_nm":float(sigma_y),"rms_radius_nm":float(rms_radius),

        "probability_radius_nm":float(probability_radius),"probability_fraction":float(probability_fraction)}

def find_linecut_barriers(coordinate,energy_eV,dot_coordinate=0.0,analysis_half_width=80.0,minimum_prominence=0.0):
    """
    Find the nearest left and right line-cut barriers.
    """

    coordinate = np.asarray(coordinate,dtype=float)

    energy_eV = np.asarray(energy_eV,dtype=float)

    valid = (np.isfinite(coordinate) & np.isfinite(energy_eV))

    coordinate = coordinate[valid]
    energy_eV = energy_eV[valid]

    order = np.argsort(coordinate)

    coordinate = coordinate[order]
    energy_eV = energy_eV[order]

    local_mask = (coordinate >= dot_coordinate - analysis_half_width) & (coordinate <= dot_coordinate + analysis_half_width)

    coordinate = coordinate[local_mask]
    energy_eV = energy_eV[local_mask]

    dot_index = int(np.argmin(np.abs(coordinate-dot_coordinate)))

    dot_energy_eV = float(energy_eV[dot_index])

    peaks, _ = find_peaks(energy_eV,prominence=minimum_prominence)

    left_peaks = peaks[peaks < dot_index]

    right_peaks = peaks[peaks > dot_index]
    
    if len(left_peaks) > 0:
        left_index = int(left_peaks[-1])
    elif dot_index > 0:
        left_index = int(np.argmax(energy_eV[:dot_index]))
    else:
        left_index = None

    if len(right_peaks) > 0:
        right_index = int(right_peaks[0])
    elif dot_index < len(energy_eV) - 1:
        right_index = (dot_index+1 + int(np.argmax(energy_eV[dot_index + 1:])))
    else:
        right_index = None

    if left_index is None:
        left_position = np.nan
        left_energy_eV = np.nan
        left_height_eV = np.nan
    else:
        left_position = float(coordinate[left_index])

        left_energy_eV = float(energy_eV[left_index])

        left_height_eV = (left_energy_eV-dot_energy_eV)

    if right_index is None:
        right_position = np.nan
        right_energy_eV = np.nan
        right_height_eV = np.nan
    else:
        right_position = float(coordinate[right_index])

        right_energy_eV = float(energy_eV[right_index])

        right_height_eV = (right_energy_eV-dot_energy_eV)

    return {
        "coordinate": coordinate,"energy_eV": energy_eV, "dot_index": dot_index,"dot_energy_eV":dot_energy_eV,

        "left_barrier_position":left_position,"right_barrier_position":right_position,

        "left_barrier_energy_eV":left_energy_eV,"right_barrier_energy_eV":right_energy_eV,

        "left_barrier_height_meV":float(left_height_eV * 1e3),"right_barrier_height_meV":float(right_height_eV * 1e3)}

def calculate_wkb_transmission(coordinate,energy_eV,electron_energy_eV=0.0,effective_mass_ratio=0.19,coordinate_to_metre=1e-9):
    """
    Calculate one-dimensional WKB transmission.
    """

    coordinate = np.asarray(coordinate,dtype=float)

    energy_eV = np.asarray(energy_eV,dtype=float)

    valid = (np.isfinite(coordinate) & np.isfinite(energy_eV))

    coordinate = coordinate[valid]
    energy_eV = energy_eV[valid]

    order = np.argsort(coordinate)

    coordinate = coordinate[order]
    energy_eV = energy_eV[order]

    forbidden = (energy_eV > electron_energy_eV)

    if np.count_nonzero(forbidden) < 2:
        return {"transmission": 1.0, "log10_transmission": 0.0,"barrier_width_nm": 0.0}

    s = coordinate[forbidden]
    U = energy_eV[forbidden]

    s_m = (s*coordinate_to_metre)

    delta_energy_J = (U - electron_energy_eV) * e

    effective_mass = (effective_mass_ratio * m_e)

    kappa = (np.sqrt(2.0*effective_mass*delta_energy_J)/hbar)

    action = np.trapezoid(kappa,s_m)

    exponent = 2.0 * action

    log10_transmission = (-exponent/np.log(10.0))

    if exponent > 700:
        transmission = 0.0
    else:
        transmission = np.exp(-exponent)

    return {"transmission":float(transmission),"log10_transmission":float(log10_transmission),"barrier_width_nm":float(s[-1] - s[0])}

def analyse_one_configuration(file_name,all_grids,dot_results,all_line_cuts, distribution_type, probability):
    """
    Run harmonic, Schrödinger, capacitance, charging-energy,barrier, and WKB analyses for one pump-dot configuration.
    """
    grid = all_grids[file_name]

    dot_row = dot_results.loc[dot_results["configuration"].astype(str) == file_name]

    if dot_row.empty:
        raise ValueError(f"No dot result found for {file_name}.")

    dot_row = dot_row.iloc[0]

    pump_x = float(dot_row["pump_x"])

    pump_y = float(dot_row["pump_y"])

    sensor_x = float(dot_row["sensor_x"])

    sensor_y = float(dot_row["sensor_y"])

    distri = distribution_type; prob = probability

    # Prefer energy relative to the global Fermi level
    if ("U_minus_EF_global_eV" in grid):
        energy_grid_eV = (grid["U_minus_EF_global_eV"])
    else:
        energy_grid_eV = (grid["U_eV"])

    results = {"configuration": file_name,

        "pump_x_nm": pump_x,"pump_y_nm": pump_y,

        "sensor_x_nm": sensor_x,"sensor_y_nm": sensor_y,

        "pump_dot_energy_meV":float(dot_row["pump_U_eV"] * 1e3),"sensor_dot_energy_meV":float(dot_row["sensor_U_eV"] * 1e3),

        "dot_separation_nm":float(np.sqrt((sensor_x - pump_x)**2 + (sensor_y - pump_y)**2))}

    # ========================================================
    # HARMONIC METHOD
    # ========================================================

    harmonic_fit = (fit_local_harmonic_potential(X=grid["X"],Y=grid["Y"],energy_grid_eV=energy_grid_eV,
            x_dot=pump_x,y_dot=pump_y,fit_radius=HARMONIC_FIT_RADIUS))

    harmonic_properties = (calculate_harmonic_properties(harmonic_fit=harmonic_fit, distribution=distri, probability_fraction=prob,

            mass_1_ratio=MASS_X_RATIO,mass_2_ratio=MASS_Y_RATIO, coordinate_to_metre=COORDINATE_TO_METRE))

    harmonic_capacitance = (calculate_disk_capacitance(radius=harmonic_properties["equivalent_radius_nm"],

            epsilon_r=EPSILON_R,coordinate_to_metre=COORDINATE_TO_METRE))

    results.update({"harmonic_fit_x0_nm":harmonic_fit["x0"],

        "harmonic_fit_y0_nm":harmonic_fit["y0"],

        "harmonic_U0_meV":harmonic_fit["U0_eV"] * 1e3,

        "harmonic_fit_rmse_meV":harmonic_fit["rmse_eV"] * 1e3,

        "harmonic_kxx_eV_nm2":harmonic_fit["kxx_eV_per_unit2"],

        "harmonic_kyy_eV_nm2":harmonic_fit["kyy_eV_per_unit2"],

        "harmonic_kxy_eV_nm2":harmonic_fit["kxy_eV_per_unit2"],

        "harmonic_spacing_1_meV":harmonic_properties["harmonic_spacing_1_meV"],

        "harmonic_spacing_2_meV":harmonic_properties["harmonic_spacing_2_meV"],

        "harmonic_sigma_1_nm":harmonic_properties["sigma_1_nm"],

        "harmonic_sigma_2_nm":harmonic_properties["sigma_2_nm"],

        "harmonic_radius_rms_nm":harmonic_properties["rms_radius_nm"],

        "harmonic_radius_probability_nm":harmonic_properties["equivalent_radius_nm"],

        "harmonic_capacitance_aF":harmonic_capacitance["capacitance_aF"],

        "harmonic_charging_energy_meV":harmonic_capacitance["charging_energy_e2_over_2C_meV"],

        "harmonic_e2_over_C_meV":harmonic_capacitance["charging_energy_e2_over_C_meV"]})

    # ========================================================
    # SCHRÖDINGER METHOD
    # ========================================================

    local_window = (extract_local_dot_window(X=grid["X"],Y=grid["Y"],energy_grid_eV=energy_grid_eV,

            x_dot=pump_x,y_dot=pump_y,window_x=SCHRODINGER_WINDOW_X,window_y=SCHRODINGER_WINDOW_Y))

    schrodinger_result = (solve_2d_schrodinger(local_window=local_window,

            number_of_states=NUMBER_OF_STATES,mass_x_ratio=MASS_X_RATIO,mass_y_ratio=MASS_Y_RATIO,

            coordinate_to_metre=COORDINATE_TO_METRE))

    orbital_energies = (calculate_schrodinger_energies(schrodinger_result))

    wavefunction_radius = (calculate_wavefunction_radius(schrodinger_result=schrodinger_result,state_index=0,probability_fraction=prob))

    schrodinger_capacitance = (calculate_disk_capacitance(radius=wavefunction_radius["probability_radius_nm"],epsilon_r=EPSILON_R,coordinate_to_metre=COORDINATE_TO_METRE))

    results.update({"sch_ground_energy_meV":orbital_energies.loc[0,"total_energy_meV"],

        "sch_ground_kinetic_meV":orbital_energies.loc[0,"kinetic_energy_meV"],

        "sch_ground_potential_meV":orbital_energies.loc[0,"potential_energy_meV"],

        "sch_first_excitation_meV":(orbital_energies.loc[1,"excitation_energy_meV"]
                if len(orbital_energies) > 1
                else np.nan),

        "sch_second_excitation_meV":(orbital_energies.loc[2,"excitation_energy_meV"]
                if len(orbital_energies) > 2
                else np.nan),

        "sch_sigma_x_nm":wavefunction_radius["sigma_x_nm"],

        "sch_sigma_y_nm":wavefunction_radius["sigma_y_nm"],

        "sch_rms_radius_nm":wavefunction_radius["rms_radius_nm"],

        "sch_probability_radius_nm":wavefunction_radius["probability_radius_nm"],

        "sch_capacitance_aF":schrodinger_capacitance["capacitance_aF"],

        "sch_charging_energy_meV":schrodinger_capacitance["charging_energy_e2_over_2C_meV"],

        "sch_e2_over_C_meV":schrodinger_capacitance["charging_energy_e2_over_C_meV"],

        "sch_energy_check_error_meV":orbital_energies.loc[0,"energy_check_error_meV"]})

    # Store several orbital energies
    for state_index in range(
        min(NUMBER_OF_STATES,len(orbital_energies))):
        results[
            f"orbital_{state_index}_energy_meV"] = orbital_energies.loc[state_index,"total_energy_meV"]

    # ========================================================
    # LINE-CUT BARRIERS AND WKB
    # ========================================================

    pump_cut = (all_line_cuts[file_name]["pump"])

    barrier_result = (find_linecut_barriers(coordinate=pump_cut["y_relative"],energy_eV=pump_cut["quantity"],dot_coordinate=0.0,analysis_half_width=BARRIER_ANALYSIS_HALF_WIDTH))

    results.update({"left_barrier_energy_relative_EF_meV":barrier_result["left_barrier_energy_eV"] * 1e3,

        "right_barrier_energy_relative_EF_meV":barrier_result["right_barrier_energy_eV"] * 1e3,

        "left_barrier_height_meV":barrier_result["left_barrier_height_meV"],

        "right_barrier_height_meV":barrier_result["right_barrier_height_meV"]})

    dot_index = (barrier_result["dot_index"])

    coordinate = (barrier_result["coordinate"])

    energy = (barrier_result["energy_eV"])

    left_wkb = calculate_wkb_transmission(coordinate=coordinate[:dot_index + 1],

        energy_eV=energy[:dot_index + 1],electron_energy_eV=0.0,effective_mass_ratio=WKB_MASS_RATIO,coordinate_to_metre=COORDINATE_TO_METRE)

    right_wkb = calculate_wkb_transmission(coordinate=coordinate[dot_index:],

        energy_eV=energy[dot_index:],electron_energy_eV=0.0,effective_mass_ratio=WKB_MASS_RATIO,coordinate_to_metre=COORDINATE_TO_METRE)

    results.update({"left_wkb_transmission":left_wkb["transmission"],

        "left_log10_wkb":left_wkb["log10_transmission"],"left_wkb_width_nm":left_wkb["barrier_width_nm"],

        "right_wkb_transmission":right_wkb["transmission"],"right_log10_wkb":right_wkb["log10_transmission"],

        "right_wkb_width_nm":right_wkb["barrier_width_nm"],"status": "success"})

    return results