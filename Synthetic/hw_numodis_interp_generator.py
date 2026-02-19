###########################
#
# Two beam image simulation from Howie-Whelan equations and distortion field. Code adapted from Nicola Peranio phD thesis
# Input:
# filename_vtr: vtr distortion field
# Xig,w: extinction distance and w error
# g: diffraction vector (Miller indices)
# Nx,Ny,Nz: grid dimensions of the distortion field
# phi1,phi,phi2: crystal orientation
# out: image file
#
############################


import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.integrate import quad
from scipy import interpolate
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from vtk import vtkStructuredPointsReader,vtkDataSetReader
from vtk.util import numpy_support
import time

# Euler rotation matrix

def rotation(phi1, phi, phi2):
    phi1 = phi1 * np.pi / 180
    phi = phi * np.pi / 180
    phi2 = phi2 * np.pi / 180
    R = np.array([[np.cos(phi1) * np.cos(phi2) - np.cos(phi) * np.sin(phi1) * np.sin(phi2),
                   -np.cos(phi) * np.cos(phi2) * np.sin(phi1) - np.cos(phi1) *
                   np.sin(phi2), np.sin(phi) * np.sin(phi1)], [np.cos(phi2) * np.sin(phi1)
                                                               + np.cos(phi) * np.cos(phi1) * np.sin(phi2), np.cos(phi) * np.cos(phi1)
                                                               * np.cos(phi2) - np.sin(phi1) * np.sin(phi2), -np.cos(phi1) * np.sin(phi)],
                  [np.sin(phi) * np.sin(phi2), np.cos(phi2) * np.sin(phi), np.cos(phi)]], float)
    return R


# Define

def Input(Xig,w,g,Nx,Ny,Nz,phi1,phi,phi2):
    global A, Grayscale,dx,dy,dz
    a = 2.86 # Lattice constants in ang

    #grid resolution (step size)(ang)
    dx,dy,dz=20000/Nx,20000/Ny,2000/Nz

    #g in the microscope frame normalized
    g_hkl = np.dot(rotation(phi1,phi,phi2),g)/a

    # Input value range Absorption coefficients A=N
    A = 0.07

    # Options
    Grayscale = 256 # Number of grayscales in the images
    return g_hkl

# Read vtr, compute the grid
def input_beta(filename_vtr,g,Nx,Ny,Nz):
    global beta,IX,IY,IZ,X,Y,Z,ix0,iy0,iz0,X_xy,Y_xy,dx,dy,dz,F,beta0

    reader = vtk.vtkXMLRectilinearGridReader()
    reader.SetFileName(filename_vtr)
    reader.Update()

    displacement_vtk_array = reader.GetOutput().GetPointData().GetArray(0)

    # Displacement field to array u lines = measure points, ex 32x32x32 Nrow=32768; columns ux, uy, uz. Shape (32768,3); u should contain only distortion along z
    u = vtk_to_numpy(displacement_vtk_array)

    Nxy = Nx * Ny
    Nxyz = Nx * Ny * Nz
    ix = np.arange(1, Nx + 1)
    iy = np.arange(1, Ny + 1)
    iz = np.arange(1, Nz + 1)
    IX, IY, IZ = np.meshgrid(ix, iy, iz, indexing='ij')
    X =  (IX - 1)*dx
    Y = (IY - 1)*dy
    Z = (IZ - 1)*dz
    Nz=int(Nz)
    X_xy = X[:, :, Nz - 1]
    Y_xy = Y[:, :, Nz - 1]
    ix0 = np.floor(Nx / 2  + 1).astype(int)
    iy0 = np.floor(Ny / 2  + 1).astype(int)
    iz0 = np.floor(Nz / 2  + 1).astype(int)

    #g.dR/dz (shape 32768,1)
    gR=np.dot(u,g.T)
    beta=np.reshape(gR,(Nx,Ny,Nz),order='F') #x,y,z,gR shape (32,32,32)
    #Replace points with high values i.e. in the dislocation cutoff by 'nan'
    beta[np.abs(beta)>=np.abs(beta).max()/4]=np.nan


# Compute transfrormation matrices from Pendellosung method (constant distortion in the slice)

def calculation_Kn(beta,Xig,w):
    # Transformation matrices for the numerical solution of the Howie-Whelan equations
    # amplitudes of the transmitted beam T and deflected beam S:
    # dT=(-N*T+(i-A)*S)*pi/Xig
    # dS=((i-A)*T+(-N+2i*(w+Xig*beta))*S)*pi/Xig
    # with the help of the pendulum solution methods
    global A, Kn_11, Kn_12, Kn_21, Kn_22,dz
    N = A

    dZ = np.pi / Xig*dz
    w_n = w + Xig * beta
    alpha1_n = -N + 1j * w_n + ((1j - A) ** 2 - w_n ** 2) ** 0.5
    alpha2_n = -N + 1j * w_n - ((1j - A) ** 2 - w_n ** 2) ** 0.5

    denominator = 1 / (alpha1_n - alpha2_n)
    exp_1 = denominator * np.exp(alpha1_n * dZ)
    exp_2 = denominator * np.exp(alpha2_n * dZ)
    M1n_11 = -(alpha2_n + N)
    M1n_12 = (1j - A)
    M1n_21 = (1j - A)
    M1n_22 = -(alpha2_n + N - 2 * 1j * w_n)
    M2n_11 = (alpha1_n + N)
    M2n_12 = -(1j - A)
    M2n_21 = -(1j - A)
    M2n_22 = (alpha1_n + N - 2 * 1j * w_n)
    Kn_11 = M1n_11 * exp_1 + M2n_11 * exp_2
    Kn_12 = M1n_12 * exp_1 + M2n_12 * exp_2
    Kn_21 = M1n_21 * exp_1 + M2n_21 * exp_2
    Kn_22 = M1n_22 * exp_1 + M2n_22 * exp_2
    return Kn_11, Kn_12, Kn_21, Kn_22



# Amplitude calculation from transformation matrices in every slices
def calculation_Amplitudes(Nz):
    global IT_max,ITxy,IT_min, IT
    T = 1 + (0+0*1j) * IX
    S = (0+0*1j) * IX


    for izh in range(1, Nz):
        T[:, :, izh] = (Kn_11[:, :, izh-1] * T[:, :, izh-1] + Kn_12[:, :, izh-1] * S[:, :, izh-1])
        S[:, :, izh] = (Kn_21[:, :, izh-1] * T[:, :, izh-1] + Kn_22[:, :, izh-1] * S[:, :, izh-1])

    # Intensities of the direct beam T and the deflected beam S
    IT = np.real(T * np.conj(T))
    IS = np.real(S * np.conj(S))

    # Read out data in the xy plane
    ITxy = IT[:, :, -1]
    ISxy = IS[:, :, -1]

    # Bicubic Interpolatation of the image in area with nan
    x=np.arange(0,ITxy.shape[0])
    y=np.arange(0,ITxy.shape[1])
    ITxy= np.ma.masked_invalid(ITxy)
    xx, yy = np.meshgrid(x, y)
    x1 = xx[~ITxy.mask]
    y1 = yy[~ITxy.mask]
    ITxy = ITxy[~ITxy.mask]
    ITxy = interpolate.griddata((x1, y1), ITxy.ravel(), (xx, yy), method='cubic')

    IT_max = np.max(ITxy)
    IT_min = np.min(ITxy)
    IT_contrast = (IT_max - IT_min) / (IT_max + IT_min) * 100
    IT_mean = 0.5 * (IT_max + IT_min)
    IS_max = np.max(ISxy)
    IS_min = np.min(ISxy)
    IS_contrast = (IS_max - IS_min) / (IS_max + IS_min) * 100
    IS_mean = 0.5 * (IS_max + IS_min)


# Generate image from intensity contours
def Output(out):

    # Generate contour levels
    if IT_max == 0: # No contrast scaling
        contour_No_IT = np.linspace(0, IT_max / Grayscale, Grayscale)
    else:
        contour_No_IT = Grayscale # User-defined gray levels


    plt.contourf(X_xy, Y_xy, ITxy, contour_No_IT, cmap='gray')
    #plt.imshow(ITxy.T,cmap='gray',origin='lower',vmin=0,vmax=1)

    plt.axis('off')
    plt.axis('image') # Equal aspect ratio
    plt.savefig(out, dpi = 100, transparent=True, pad_inches=0)

######################################################################
# Main : take all parameters, compute and save image, return if the simulation is empty or not

def start(filename_vtr,Xig,w,g,Nx,Ny,Nz,phi1,phi,phi2,out):

    # Input
    g_hkl=Input(Xig,w,g,Nx,Ny,Nz,phi1,phi,phi2)

    # Calculation of  beta=g*du/dz
    input_beta(filename_vtr,g_hkl,Nx,Ny,Nz)
    i_s =1
    #test if distortion is zero everywhere (empty simulation)
    if np.isnan(beta).all():
        print('_____________No dislocation here, skipping__________')
        i_s = 0
        return i_s
    global A

    # Calculation of the transformation matrices for the amplitudes
    calculation_Kn(beta,Xig,w)

    # Calculation of amplitudes and intensities
    calculation_Amplitudes(Nz)
    # Save image
    Output(out)
    return i_s


