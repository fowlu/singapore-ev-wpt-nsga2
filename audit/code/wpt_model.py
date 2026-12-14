import numpy as np
from scipy.special import ellipk, ellipe
from config import PRIMARY_RADIUS_M, SECONDARY_RADIUS_M, COIL_TURNS_PRIMARY, COIL_TURNS_SECONDARY, R1_OHM, R2_OHM, RL_OHM, INVERTER_EFFICIENCY, RECTIFIER_EFFICIENCY, VIN_RMS
MU0 = 4e-7*np.pi

def mutual_inductance(gap_m, dx_m=0.0, dy_m=0.0, theta_deg=0.0):
    """Fast analytical circular-loop approximation.

    For coaxial circles this is the standard elliptic-integral solution of the
    Neumann formulation. Lateral offset and tilt are represented by smooth
    correction factors for optimization speed. Use the original numerical
    Neumann integral separately for spot validation if required.
    """
    gap = np.asarray(gap_m, dtype=float)
    dx = np.asarray(dx_m, dtype=float)
    dy = np.asarray(dy_m, dtype=float)
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    z = np.sqrt(np.maximum(gap**2 + dx**2 + dy**2, 1e-12))
    a, b = PRIMARY_RADIUS_M, SECONDARY_RADIUS_M
    modulus = 2*np.sqrt(a*b)/np.sqrt((a+b)**2 + z**2)
    m = np.clip(modulus**2, 0.0, 1.0-1e-12)
    K, E = ellipk(m), ellipe(m)
    M0 = MU0*COIL_TURNS_PRIMARY*COIL_TURNS_SECONDARY*np.sqrt(a*b) * (((2-modulus**2)*K - 2*E)/modulus)
    rho = np.sqrt(dx**2 + dy**2)
    lateral = 1.0/(1.0 + (rho/(0.35*(a+b)))**2)
    tilt = np.cos(th)**2
    return M0*lateral*tilt

def ss_metrics(f_hz, L1_h, L2_h, C1_f, C2_f, gap_m, dx_m, dy_m, theta_deg, vin_rms=VIN_RMS, rl=RL_OHM):
    f_hz=np.asarray(f_hz,float); w=2*np.pi*f_hz
    M=mutual_inductance(gap_m,dx_m,dy_m,theta_deg)
    Z1=R1_OHM + 1j*(w*L1_h - 1/(w*C1_f))
    Z2=(R2_OHM+rl) + 1j*(w*L2_h - 1/(w*C2_f))
    det=Z1*Z2 + (w*M)**2
    I1=vin_rms*Z2/det
    I2=-1j*w*M*vin_rms/det
    Pin=np.real(vin_rms*np.conj(I1))
    Pload=np.abs(I2)**2*rl
    eta_link=np.divide(Pload,Pin,out=np.zeros_like(Pload,dtype=float),where=Pin>0)
    eta=np.clip(eta_link*INVERTER_EFFICIENCY*RECTIFIER_EFFICIENCY,0.0,1.0)
    # Aligned state with the same electrical parameters.
    Ma=mutual_inductance(gap_m,0,0,0)
    deta=Z1*Z2 + (w*Ma)**2
    Ia1=vin_rms*Z2/deta
    Ia2=-1j*w*Ma*vin_rms/deta
    Pina=np.real(vin_rms*np.conj(Ia1))
    Pla=np.abs(Ia2)**2*rl
    etaa=np.divide(Pla,Pina,out=np.zeros_like(Pla,dtype=float),where=Pina>0)
    etaa=np.clip(etaa*INVERTER_EFFICIENCY*RECTIFIER_EFFICIENCY,0.0,1.0)
    fr1=1/(2*np.pi*np.sqrt(L1_h*C1_f)); fr2=1/(2*np.pi*np.sqrt(L2_h*C2_f))
    delta=np.abs(fr1-fr2)/(0.5*(fr1+fr2))
    return dict(M=M,k=M/np.sqrt(L1_h*L2_h),eta_wpt=eta,eta_aligned=etaa,Pin_W=Pin,Pload_W=Pload,fr1=fr1,fr2=fr2,delta_r=delta)
