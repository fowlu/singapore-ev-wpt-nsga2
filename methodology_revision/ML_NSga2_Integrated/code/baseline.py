import numpy as np, pandas as pd
from config import *
from problem import IntegratedProblem

def main():
    d=pd.read_csv(PROCESSED/'demand_points.csv'); c=pd.read_csv(PROCESSED/'candidate_nodes.csv'); D=pd.read_csv(PROCESSED/'distance_matrix.csv',index_col=0).to_numpy(float)
    p=IntegratedProblem(d,c,D)
    # Nominal system, all 50 candidate nodes active: fixed/non-optimized geography.
    # WPT capacitors are derived from the resonance condition.
    f=85.0; L1=40.0; L2=70.0; gap=150.0; dx=0.0; dy=0.0; theta=0.0; vdd=3.3; freq_idx=2.0; cores=2.0
    x=np.concatenate([[f,L1,L2,gap,dx,dy,theta,vdd,freq_idx,cores],np.ones(50)])
    F,CV=p.evaluate(x.reshape(1,-1))
    out={
        'WPT_efficiency':1-F[0,0], 'WPT_output_power_W':np.nan, 'CPU_energy_Wh_day':F[0,1],
        'CPU_latency_s':F[0,2], 'active_nodes':F[0,3], 'CV':CV[0],
        'F1_1minus_efficiency':F[0,0], 'F2_energy':F[0,1], 'F3_latency':F[0,2], 'F4_active_nodes':F[0,3],
        'f_khz':f,'L1_uH':L1,'L2_uH':L2,'gap_mm':gap,'VDD':vdd,'cpu_freq_mhz':CPU_FREQ_OPTIONS_MHZ[int(freq_idx)],'cores':cores,
        'C1_nF':1/((2*np.pi*f*1000)**2*(L1*1e-6))*1e9,'C2_nF':1/((2*np.pi*f*1000)**2*(L2*1e-6))*1e9
    }
    # Recover direct WPT output for the nominal point.
    from wpt_model import ss_metrics
    w=ss_metrics(f*1000,L1*1e-6,L2*1e-6,out['C1_nF']*1e-9,out['C2_nF']*1e-9,gap*1e-3,0,0,0)
    out['WPT_output_power_W']=float(w['Pload_W']); out['aligned_efficiency']=float(w['eta_aligned']); out['resonance_detuning']=float(w['delta_r'])
    pd.DataFrame([out]).to_csv(RESULTS/'baseline.csv',index=False)
    print(pd.DataFrame([out]).T)

if __name__=='__main__': main()
